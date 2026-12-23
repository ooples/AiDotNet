using AiDotNet.ModelLoading;
using AiDotNet.Audio.Features;
using AiDotNet.Audio.Speaker;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.Interfaces;
using AiDotNet.TextToSpeech.Vocoders;

namespace AiDotNet.TextToSpeech.CodecBased;

/// <summary>Which CosyVoice network a training step trains (the recipes train <c>llm</c>, <c>flow</c> and
/// <c>hifigan</c> in turn).</summary>
public enum CosyVoiceTrainingStage
{
    /// <summary>The text-to-speech-token language model: next-token cross-entropy.</summary>
    LanguageModel,

    /// <summary>The speech-token-to-mel flow: conditional flow matching.</summary>
    Flow,

    /// <summary>HiFT against its discriminators (<c>HiFiGan</c>): per utterance a discriminator step, then a generator
    /// step. Needs <see cref="CosyVoiceFamilyOptions.IncludeDiscriminators"/>.</summary>
    Vocoder,
}

/// <summary>
/// What the CosyVoice models share (FunAudioLLM/CosyVoice, Apache-2.0): a language model speaking S3 tokens, a flow
/// sampling an 80-band mel from them by conditional flow matching with classifier-free guidance, HiFT turning the mel into
/// audio, and the frozen S3 tokenizer and CAM++ reading a prompt's tokens and x-vector; the front end
/// (<see cref="CosyVoiceTextFrontEnd"/>) and voices (zero-shot, cross-lingual, a speaker embedding); and training in three
/// stages. Each model supplies its text tokenizer and language model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class CosyVoiceBase<T> : TtsModelBase<T>, ICodecTts<T>, IVoiceCloner<T>
{
    // S3 and CAM++ read 16 kHz audio (load_wav(prompt_wav, 16000)).
    private const int PromptSampleRate = 16000;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _suppliedOptimizer;
    private readonly Dictionary<CosyVoiceTrainingStage, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>> _stageOptimizers = new();
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _discriminatorOptimizer;
    private readonly Random _trainingRandom;
    private readonly bool _useNativeMode;
    private bool _disposed;
    // Which side of the GAN a vocoder step updates; read by the parameter selection.
    private bool _discriminatorTurn;

    private readonly List<LayerBase<T>> _lmLayers = new();
    private readonly List<LayerBase<T>> _flowLayers = new();
    private readonly List<LayerBase<T>> _hiftLayers = new();
    private readonly List<LayerBase<T>> _speechTokenizerLayers = new();
    private readonly List<LayerBase<T>> _speakerEncoderLayers = new();
    private readonly List<LayerBase<T>> _discriminatorLayers = new();
    private bool _hasPaperLayers;
    private CosyVoiceFlow<T>? _flow;
    private HiftGenerator<T>? _hift;
    private S3Tokenizer<T>? _speechTokenizer;
    private CamPlusPlusEncoder<T>? _speakerEncoder;
    private CosyVoiceHiFTDiscriminators<T>? _discriminators;
    private CosyVoiceHiFTLosses<T>? _vocoderLosses;
    private KaldiFbank<T>? _fbank;
    private DifferentiableMel<T>? _mel;

    /// <summary>A native (trainable) model; the leaf calls <see cref="Initialize"/> once its own state is set.</summary>
    protected CosyVoiceBase(NeuralNetworkArchitecture<T> architecture, int samplingSeed,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
        : base(architecture)
    {
        _useNativeMode = true;
        _suppliedOptimizer = optimizer;
        _trainingRandom = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(samplingSeed);
    }

    /// <summary>An ONNX-backed model running <paramref name="modelPath"/>.</summary>
    protected CosyVoiceBase(NeuralNetworkArchitecture<T> architecture, int samplingSeed, string modelPath, OnnxModelOptions onnxOptions)
        : base(architecture)
    {
        _useNativeMode = false;
        _trainingRandom = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(samplingSeed);
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path required.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        OnnxModel = new OnnxModel<T>(modelPath, onnxOptions);
    }

    // ---------------------------------------------------------------- what each model supplies

    /// <summary>The model's options.</summary>
    protected abstract CosyVoiceFamilyOptions Settings { get; }

    /// <summary>The number of text ids the language model reads.</summary>
    protected abstract int TextVocabularySize { get; }

    /// <summary>The text token ids of <paramref name="text"/>, special tokens written in it allowed.</summary>
    public abstract int[] Tokenize(string text);

    /// <summary>The text of token ids.</summary>
    public abstract string Detokenize(IEnumerable<int> ids);

    /// <summary>The S3 tokenizer the release ships.</summary>
    private protected abstract S3TokenizerConfiguration SpeechTokenizerConfiguration { get; }

    /// <summary>The upper frequency of the flow's mel front end.</summary>
    protected virtual double MelMaximumFrequency => 8000;

    /// <summary>The flow's configuration (CosyVoice 1's or CosyVoice 2's causal flow).</summary>
    private protected abstract CosyVoiceFlowConfiguration FlowConfiguration { get; }

    /// <summary>Builds the language model's layers into <paramref name="layers"/>.</summary>
    protected abstract void BuildLanguageModel(List<LayerBase<T>> layers, Random initialization);

    /// <summary>Builds the release's speech-token-to-mel network.</summary>
    protected virtual void BuildFlow(List<LayerBase<T>> layers, Random initialization) =>
        _flow = new CosyVoiceFlow<T>(Engine, layers, FlowConfiguration, initialization);

    /// <summary>Builds the release's mel-to-waveform network.</summary>
    protected virtual void BuildVocoder(List<LayerBase<T>> layers, Random initialization)
    {
        var o = Settings;
        int stages = o.HiftUpsampleRates.Length;
        if (o.HiftUpsampleKernels.Length != stages || o.HiftSourceKernels.Length != stages)
            throw new ArgumentException("HiFT needs one upsampling kernel and one source kernel per upsampling rate.");
        var hift = new HiftConfiguration(InChannels: o.MelChannels, BaseChannels: o.HiftBaseChannels, Harmonics: o.HiftHarmonics,
            SampleRate: o.SampleRate, NsfAlpha: 0.1, NsfSigma: 0.003, VoicedThreshold: 10, UpsampleRates: (int[])o.HiftUpsampleRates.Clone(),
            UpsampleKernels: (int[])o.HiftUpsampleKernels.Clone(), FftSize: 16, HopSize: 4, ResblockKernels: new[] { 3, 7, 11 },
            ResblockDilations: new[] { new[] { 1, 3, 5 }, new[] { 1, 3, 5 }, new[] { 1, 3, 5 } },
            SourceKernels: (int[])o.HiftSourceKernels.Clone(), SourceDilations: Enumerable.Range(0, stages).Select(_ => new[] { 1, 3, 5 }).ToArray(),
            LeakySlope: 0.1, AudioLimit: 0.99, F0Channels: o.HiftBaseChannels)
        { OriginalSineGen = HiftUsesOriginalSineGen };
        if (hift.UpsampleScale != o.HopSize)
            throw new ArgumentException($"HiFT gives {hift.UpsampleScale} samples per mel frame; HopSize must be {hift.UpsampleScale}.");
        _hift = new HiftGenerator<T>(Engine, layers, hift, initialization);
    }

    /// <summary>Builds the release's frozen speech tokenizer. A tokenizer provided by an external runtime may override this.</summary>
    protected virtual void BuildSpeechTokenizer(List<LayerBase<T>> layers, Random initialization) =>
        _speechTokenizer = new S3Tokenizer<T>(Engine, layers, SpeechTokenizerConfiguration, initialization);

    /// <summary>Speech tokens for text after an optional prompt (the language model's <c>inference</c>).</summary>
    protected abstract int[] GenerateWithLanguageModel(IReadOnlyList<int> text, IReadOnlyList<int> promptText,
        IReadOnlyList<int> promptSpeech, Tensor<T>? xvector, Random random);

    /// <summary>The language model's training loss on one utterance.</summary>
    protected abstract Tensor<T> LanguageModelLoss(IReadOnlyList<int> text, IReadOnlyList<int> speech, Tensor<T> xvector,
        bool training, Random random);

    /// <summary>Loads the language model from <c>llm.pt</c>'s state.</summary>
    private protected abstract void LoadLanguageModel(TorchTensorSource source);

    /// <summary>Builds the networks and sets the base's audio settings; the leaf constructor calls it last.</summary>
    protected void Initialize()
    {
        var o = Settings;
        if (o.LearningRate <= 0 || double.IsNaN(o.LearningRate) || double.IsInfinity(o.LearningRate))
            throw new ArgumentOutOfRangeException(nameof(o.LearningRate), "Learning rate must be finite and positive.");
        if (o.WeightDecay < 0 || double.IsNaN(o.WeightDecay) || double.IsInfinity(o.WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(o.WeightDecay), "Weight decay must be finite and nonnegative.");
        if (o.WarmupSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(o.WarmupSteps), "Warmup steps cannot be negative.");
        if (o.NumCodebooks != 1)
            throw new ArgumentException("CosyVoice speaks one stream of S3 tokens; NumCodebooks must be 1.", nameof(o.NumCodebooks));
        // The model's tape clip runs before the optimizer's clip: both must use the released norm of 5.
        MaxGradNorm = NumOps.FromDouble(5.0);
        base.SampleRate = o.SampleRate;
        base.MelChannels = o.MelChannels;
        base.HopSize = o.HopSize;
        base.HiddenDim = o.LLMDim;
        InitializeLayers();
    }

    int ITtsModel<T>.SampleRate => Settings.SampleRate;
    /// <inheritdoc/>
    public int MaxTextLength => Settings.MaxTextLength;
    /// <inheritdoc/>
    public int NumCodebooks => Settings.NumCodebooks;
    /// <inheritdoc/>
    public int CodebookSize => Settings.CodebookSize;
    /// <inheritdoc/>
    public int CodecFrameRate => Settings.CodecFrameRate;

    /// <summary>The network a training step trains; the recipe trains the language model, the flow, then the vocoder.</summary>
    public CosyVoiceTrainingStage CurrentStage { get; set; } = CosyVoiceTrainingStage.LanguageModel;

    /// <inheritdoc />
    /// <remarks>The S3 tokens of the utterance and the speaker: its x-vector, or a recording CAM++ embeds.</remarks>
    protected override TtsSupervision RequiredSupervision => TtsSupervision.CodecTokens | TtsSupervision.ReferenceRecording;

    /// <inheritdoc />
    public override int CodecTokenCodebooks => 1;

    /// <inheritdoc />
    public override int CodecTokenVocabulary => Settings.CodebookSize;

    /// <summary>Whether the release's networks were built (not caller-supplied layers or an ONNX session).</summary>
    protected bool HasPaperLayers => _hasPaperLayers;

    /// <inheritdoc />
    public override LayerInputDomain GetInputDomain(int[]? inputShape) =>
        HasPaperLayers ? LayerInputDomain.Indices(TextVocabularySize) : base.GetInputDomain(inputShape);

    private protected CosyVoiceFlow<T> Flow => _flow ?? throw new InvalidOperationException("The flow exists in native mode only.");
    private protected HiftGenerator<T> Hift => _hift ?? throw new InvalidOperationException("The vocoder exists in native mode only.");
    private protected S3Tokenizer<T> SpeechTokenizer => _speechTokenizer ?? throw new InvalidOperationException("The speech tokenizer exists in native mode only.");
    private protected CamPlusPlusEncoder<T> SpeakerEncoder => _speakerEncoder ?? throw new InvalidOperationException("The speaker encoder exists in native mode only.");

    // The networks, for tests.
    internal CosyVoiceFlow<T>? FlowModel => _flow;
    internal HiftGenerator<T>? Vocoder => _hift;
    internal IReadOnlyList<LayerBase<T>> LanguageModelLayers => _lmLayers;
    internal IReadOnlyList<LayerBase<T>> FlowLayers => _flowLayers;
    internal IReadOnlyList<LayerBase<T>> FrozenLayers => _hiftLayers.Concat(_speechTokenizerLayers).Concat(_speakerEncoderLayers).ToList();
    internal IReadOnlyList<LayerBase<T>> VocoderLayers => _hiftLayers;
    internal IReadOnlyList<LayerBase<T>> DiscriminatorLayers => _discriminatorLayers;

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            AddUnsplitLayers(Architecture.Layers);
            return;
        }

        var o = Settings;
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(o.Seed ?? Architecture.RandomSeed ?? o.SamplingSeed);
        BuildLanguageModel(_lmLayers, random);
        BuildFlow(_flowLayers, random);
        BuildVocoder(_hiftLayers, random);

        // The frozen front end: the S3 tokenizer and the CAM++ x-vector extractor.
        BuildSpeechTokenizer(_speechTokenizerLayers, random);
        _speakerEncoder = new CamPlusPlusEncoder<T>(Engine, _speakerEncoderLayers, new CamPlusPlusConfiguration(
            EmbeddingSize: o.SpeakerEmbeddingDim, GrowthRate: o.SpeakerEncoderGrowthRate, InitialChannels: o.SpeakerEncoderChannels),
            random);
        _speakerEncoder.SetTrainingMode(false);

        if (o.IncludeDiscriminators)
        {
            if (o.VocoderSegmentLength <= 0 || o.VocoderSegmentLength % o.HopSize != 0)
                throw new ArgumentException($"VocoderSegmentLength must be a positive multiple of HopSize ({o.HopSize}).");
            int discDivisor = Math.Max(1, 512 / Math.Max(1, o.HiftBaseChannels));
            int[]? periodChannels = discDivisor > 1
                ? new[] { 32, 128, 512, 1024, 1024 }.Select(w => Math.Max(1, w / discDivisor)).ToArray()
                : null;
            int spectrogramChannels = Math.Max(4, 32 / discDivisor);
            _discriminators = new CosyVoiceHiFTDiscriminators<T>(Engine, periodChannels: periodChannels, spectrogramChannels: spectrogramChannels);
            _discriminatorLayers.AddRange(_discriminators.Layers);
            // The loss mel is the recipe's mel_spec_transform1: 80 bands to Nyquist at the model's FFT and hop.
            _vocoderLosses = new CosyVoiceHiFTLosses<T>(Engine, o.SampleRate, melFft: o.FftSize, melHop: o.HopSize, melWindow: o.FftSize);
        }

        _hasPaperLayers = true;
        AddUnsplitLayers(_lmLayers.Cast<ILayer<T>>().ToList());
        ComponentLayers.AddRange(_flowLayers);
        ComponentLayers.AddRange(_hiftLayers);
        ComponentLayers.AddRange(_speechTokenizerLayers);
        ComponentLayers.AddRange(_speakerEncoderLayers);
        ComponentLayers.AddRange(_discriminatorLayers);
    }

    /// <inheritdoc />
    /// <remarks>The frozen S3 tokenizer and CAM++ stay in evaluation mode.</remarks>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _speakerEncoder?.SetTrainingMode(false);
        foreach (var layer in _speakerEncoderLayers) layer.SetTrainingMode(false);
    }

    // ---------------------------------------------------------------- front end

    /// <summary>The sentences the model synthesizes <paramref name="text"/> as (<c>text_normalize(text, split=True)</c>
    /// without an external normalizer): see <see cref="CosyVoiceTextFrontEnd"/>.</summary>
    public IReadOnlyList<string> SplitText(string text) => CosyVoiceTextFrontEnd.Sentences(text, s => Tokenize(s).Length);

    /// <inheritdoc />
    /// <remarks>As <c>inference_zero_shot</c> and its siblings do: each sentence of <see cref="SplitText"/> is
    /// synthesized in <see cref="TtsModelBase{T}.Voice"/> and the waveforms are concatenated. Text of punctuation alone
    /// gives no audio.</remarks>
    public override Tensor<T> Synthesize(string text)
    {
        ThrowIfDisposed();
        if (text is null) throw new ArgumentNullException(nameof(text));
        if (text.Trim().Length == 0) throw new ArgumentException("There is no text to synthesize.", nameof(text));
        if (IsOnnxMode && OnnxModel is not null) return OnnxModel.Run(PreprocessText(text));
        var pieces = SplitText(text).Select(sentence => PostprocessAudio(Predict(PreprocessText(sentence)))).ToArray();
        return pieces.Length switch
        {
            0 => new Tensor<T>(new[] { 0 }),
            1 => pieces[0],
            _ => Engine.TensorConcatenate(pieces, 0),
        };
    }

    /// <inheritdoc />
    protected override Tensor<T> PreprocessText(string text)
    {
        var ids = Tokenize(text);
        if (ids.Length == 0) throw new ArgumentException("The text has no tokens.", nameof(text));
        return Ids(ids);
    }

    /// <summary>
    /// The S3 speech tokens of a recording <c>[samples]</c> at <paramref name="sampleRate"/> (<c>_extract_speech_token</c>):
    /// resampled to 16 kHz, Whisper's 128-band log-mel, the release's S3 tokenizer.
    /// </summary>
    public virtual int[] SpeechTokens(Tensor<T> recording, int sampleRate)
    {
        ThrowIfDisposed();
        var released = SpeechTokensFromReleasedFrontend(recording, sampleRate);
        if (released is not null) return released;
        using var _ = new NoGradScope<T>();
        var audio = ResampleAudio(recording, sampleRate, PromptSampleRate);
        return SpeechTokenizer.Tokenize(S3Tokenizer<T>.LogMel(audio));
    }

    /// <summary>
    /// The CAM++ x-vector <c>[SpeakerEmbeddingDim]</c> of a recording (<c>_extract_spk_embedding</c>): resampled to
    /// 16 kHz, 80-band Kaldi filterbank energies minus their utterance mean, CAM++ in evaluation mode.
    /// </summary>
    public Tensor<T> SpeakerEmbedding(Tensor<T> recording, int sampleRate)
    {
        ThrowIfDisposed();
        using var _ = new NoGradScope<T>();
        var audio = ResampleAudio(recording, sampleRate, PromptSampleRate);
        _fbank ??= new KaldiFbank<T>(Engine, PromptSampleRate, 80, WindowType.Povey);
        var features = _fbank.Forward(audio);
        features = Engine.TensorSubtract(features, Engine.TensorBroadcastTo(Engine.ReduceMean(features, new[] { 0 }, true), features.Shape.ToArray()));
        var embedding = ForwardSpeakerEncoder(Engine.Reshape(features, new[] { 1, features.Shape[0], features.Shape[1] }));
        return Engine.Reshape(embedding, new[] { Settings.SpeakerEmbeddingDim });
    }

    /// <summary>Runs the frozen speaker network over batched, centered Kaldi features.</summary>
    protected virtual Tensor<T> ForwardSpeakerEncoder(Tensor<T> features) =>
        ForwardReleasedSpeakerEncoder(features) ?? SpeakerEncoder.Forward(features);

    /// <summary>
    /// The flow's mel <c>[frames, MelChannels]</c> of a recording at the model's sample rate (<c>_extract_speech_feat</c>:
    /// Matcha's <c>mel_spectrogram</c> with the model's FFT, hop and window, 0–8 kHz, not centred).
    /// </summary>
    public Tensor<T> MelSpectrogram(Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        var o = Settings;
        _mel ??= new DifferentiableMel<T>(Engine, o.SampleRate, o.FftSize, o.HopSize, o.FftSize, o.MelChannels, 0, MelMaximumFrequency);
        return _mel.Forward(Engine.Reshape(audio, new[] { audio.Length }));
    }

    /// <summary>
    /// A voice for <see cref="TtsModelBase{T}.Voice"/> from a recording of the speaker <c>[samples]</c> at
    /// <paramref name="sampleRate"/>: its S3 tokens, its mel (resampled to the model's rate) and its CAM++ x-vector. With
    /// <paramref name="transcript"/> the voice is zero-shot (<c>frontend_zero_shot</c>): the language model continues the
    /// prompt's text and tokens. Without it, cross-lingual (<c>frontend_cross_lingual</c>): only the flow reads the prompt.
    /// A causal flow's prompt keeps <c>TokenMelRatio</c> mel frames per token, both trimmed to the shorter.
    /// </summary>
    public virtual TtsVoice<T> CreateVoice(Tensor<T> recording, int sampleRate, string? transcript = null)
    {
        ThrowIfDisposed();
        if (recording is null) throw new ArgumentNullException(nameof(recording));
        var tokens = SpeechTokens(recording, sampleRate);
        Tensor<T> mel;
        using (new NoGradScope<T>()) mel = MelSpectrogram(ResampleAudio(recording, sampleRate, Settings.SampleRate));
        var flow = FlowConfiguration;
        if (flow.Causal)
        {
            // frontend_zero_shot at 24 kHz: token_len = min(feat_len / ratio, token_len), the feat trimmed to match.
            int count = Math.Min(mel.Shape[0] / flow.TokenMelRatio, tokens.Length);
            tokens = tokens.Take(count).ToArray();
            mel = Engine.TensorSlice(mel, new[] { 0, 0 }, new[] { count * flow.TokenMelRatio, mel.Shape[1] });
        }
        return new TtsVoice<T>
        {
            Reference = mel,
            ReferenceCodecTokens = Ids(tokens),
            // inference_zero_shot normalizes the prompt's transcript unsplit.
            ReferenceTokens = transcript is null ? null : Ids(Tokenize(CosyVoiceTextFrontEnd.Normalize(transcript))),
            SpeakerEmbedding = SpeakerEmbedding(recording, sampleRate),
        };
    }

    /// <summary>A voice of a speaker embedding alone (<c>frontend_sft</c>: a speaker of <c>spk2info</c>).</summary>
    public TtsVoice<T> CreateVoice(Tensor<T> speakerEmbedding)
    {
        if (speakerEmbedding is null) throw new ArgumentNullException(nameof(speakerEmbedding));
        if (speakerEmbedding.Length != Settings.SpeakerEmbeddingDim)
            throw new ArgumentException($"A speaker embedding has {Settings.SpeakerEmbeddingDim} values.", nameof(speakerEmbedding));
        return new TtsVoice<T> { SpeakerEmbedding = speakerEmbedding };
    }

    /// <inheritdoc />
    public double MinReferenceDuration => Settings.MinReferenceDurationSec;

    /// <inheritdoc />
    public int SpeakerEmbeddingDim => Settings.SpeakerEmbeddingDim;

    /// <inheritdoc />
    /// <remarks>The recording is at the model's sample rate. Its transcript is the option <c>ReferenceText</c>; without one the
    /// voice is cross-lingual, as in <see cref="CreateVoice(Tensor{T}, int, string?)"/>.</remarks>
    public Tensor<T> SynthesizeWithVoice(string text, Tensor<T> referenceAudio)
        => SynthesizeWithVoice(text, Settings.ReferenceText, referenceAudio);

    /// <summary>Synthesizes <paramref name="text"/> in the voice of a recording at the model's sample rate, and leaves
    /// <see cref="TtsModelBase{T}.Voice"/> as it was.</summary>
    /// <param name="text">The text to synthesize.</param>
    /// <param name="referenceText">The recording's transcript, or an empty text to clone across languages.</param>
    /// <param name="referenceAudio">The recording of the speaker.</param>
    /// <returns>The waveform.</returns>
    public Tensor<T> SynthesizeWithVoice(string text, string referenceText, Tensor<T> referenceAudio)
    {
        RequireReference(referenceAudio);
        var previous = Voice;
        try
        {
            Voice = CreateVoice(referenceAudio, Settings.SampleRate, string.IsNullOrWhiteSpace(referenceText) ? null : referenceText);
            return Synthesize(text);
        }
        finally
        {
            Voice = previous;
        }
    }

    /// <inheritdoc />
    /// <remarks>The CAM++ x-vector of a recording at the model's sample rate.</remarks>
    public Tensor<T> ExtractSpeakerEmbedding(Tensor<T> referenceAudio)
    {
        RequireReference(referenceAudio);
        return SpeakerEmbedding(referenceAudio, Settings.SampleRate);
    }

    private void RequireReference(Tensor<T> recording)
        => VoiceCloning.ReferenceRecording.RequireDuration(recording, MinReferenceDuration, Settings.SampleRate, "CosyVoice");

    /// <summary>Flattens <paramref name="audio"/> and resamples it from <paramref name="from"/> Hz to <paramref name="to"/> Hz (band-limited).</summary>
    protected Tensor<T> ResampleAudio(Tensor<T> audio, int from, int to)
    {
        var flat = Engine.Reshape(audio, new[] { audio.Length });
        return from == to ? flat : AudioHelper<T>.ResampleBandLimited(Engine, flat, from, to);
    }

    /// <summary>Ids as a tensor <c>[count]</c>.</summary>
    protected Tensor<T> Ids(IReadOnlyList<int> ids) => TtsIdTensors.From<T>(ids);

    /// <summary>The ids a tensor holds.</summary>
    protected int[] IdsOf(Tensor<T> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        return Engine.TensorRound(tensor).Cast<int>().ToArray();
    }

    // ---------------------------------------------------------------- synthesis

    /// <summary>
    /// Generates speech tokens for text ids under <see cref="TtsModelBase{T}.Voice"/> (<c>llm.inference</c>): prompted by
    /// the voice's transcript and tokens in zero-shot, by its x-vector alone otherwise.
    /// </summary>
    public int[] GenerateSpeechTokens(IReadOnlyList<int> text, Random random)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        var voice = Voice;
        // Zero-shot only when the voice carries both the transcript and its speech tokens.
        int[] promptText = Array.Empty<int>(), promptSpeech = Array.Empty<int>();
        if (voice is { ReferenceTokens: { } transcript, ReferenceCodecTokens: { } prompt })
        {
            promptText = IdsOf(transcript);
            promptSpeech = IdsOf(prompt);
        }
        return GenerateWithLanguageModel(text, promptText, promptSpeech, voice?.SpeakerEmbedding, random);
    }

    /// <summary>
    /// The mel <c>[1, MelChannels, frames]</c> of speech tokens (the flow's <c>inference</c>): the voice's prompt tokens
    /// and these encoded together, the prompt's mel as the condition, Euler sampling from Gaussian noise, and the prompt's
    /// frames removed.
    /// </summary>
    public virtual Tensor<T> TokensToMel(IReadOnlyList<int> tokens, Random random)
    {
        if (tokens is null) throw new ArgumentNullException(nameof(tokens));
        if (tokens.Count == 0) throw new ArgumentException("There are no speech tokens to decode.", nameof(tokens));
        var flow = Flow;
        var voice = Voice;
        var promptTokens = voice?.ReferenceCodecTokens is { } codes ? IdsOf(codes) : Array.Empty<int>();
        var promptMel = promptTokens.Length > 0
            ? voice?.Reference ?? throw new InvalidOperationException("A voice with prompt tokens needs the prompt's mel (Reference) for the flow.")
            : null;
        int frames = (promptMel?.Shape[0] ?? 0) + flow.MelFrames(tokens.Count);
        // The flow's Gaussian start (ConditionalCFM: randn_like(mu); CausalConditionalCFM: a fixed draw, which a seeded
        // generator stands in for).
        var noise = SeededNoiseTensors.StandardNormal<T>(new[] { 1, Settings.MelChannels, frames }, random);
        var xvector = voice?.SpeakerEmbedding ?? new Tensor<T>(new[] { Settings.SpeakerEmbeddingDim });
        return flow.Inference(tokens, promptTokens, promptMel, xvector, noise);
    }

    /// <summary>The waveform <c>[samples]</c> of a mel <c>[1, MelChannels, frames]</c> (<c>HiFTGenerator.inference</c>).</summary>
    public virtual Tensor<T> MelToAudio(Tensor<T> mel, Random random)
    {
        if (mel is null) throw new ArgumentNullException(nameof(mel));
        var audio = VocoderForward(mel, random);
        return Engine.Reshape(audio, new[] { audio.Length });
    }

    /// <summary>The vocoder's differentiable inference path. Overridden by releases with another HiFT variant.</summary>
    protected virtual Tensor<T> VocoderForward(Tensor<T> mel, Random random) => Hift.Forward(mel, random);

    /// <summary>The vocoder's F0 predictor. Overridden by releases with another HiFT variant.</summary>
    protected virtual Tensor<T> VocoderPredictF0(Tensor<T> mel) => Hift.PredictF0(mel);

    /// <summary>The vocoder's neural source. Overridden by releases with another HiFT variant.</summary>
    protected virtual Tensor<T> VocoderSource(Tensor<T> f0, Random random) => Hift.Source(f0, random);

    /// <summary>The vocoder decoder. Overridden by releases with another HiFT variant.</summary>
    protected virtual Tensor<T> VocoderDecode(Tensor<T> mel, Tensor<T> source) => Hift.Decode(mel, source);

    /// <inheritdoc />
    /// <remarks><paramref name="input"/> is text token ids (<see cref="PreprocessText"/>); the waveform <c>[samples]</c>
    /// comes from the language model's tokens, the flow's mel and HiFT, each sampled from a generator seeded by
    /// <see cref="CosyVoiceFamilyOptions.SamplingSeed"/>.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        if (!HasPaperLayers) return base.PredictCore(input);
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Settings.SamplingSeed);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new NoGradScope<T>();
            var text = IdsOf(input);
            if (text.Length == 0) throw new ArgumentException("There is no text to synthesize.", nameof(input));
            if (text.Any(id => id < 0 || id >= TextVocabularySize))
                throw new ArgumentOutOfRangeException(nameof(input), $"Text ids lie in [0, {TextVocabularySize}).");
            var tokens = GenerateSpeechTokens(text, random);
            if (tokens.Length == 0) return new Tensor<T>(new[] { 0 });
            return MelToAudio(TokensToMel(tokens, random), random);
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessAudio(Tensor<T> output) => output;

    /// <summary>Encodes audio at the model's sample rate into S3 speech tokens <c>[frames]</c>.</summary>
    public Tensor<T> EncodeToTokens(Tensor<T> audio)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(audio);
        return Ids(SpeechTokens(audio, Settings.SampleRate));
    }

    /// <summary>Decodes S3 speech tokens into audio through the flow and HiFT, in <see cref="TtsModelBase{T}.Voice"/>.</summary>
    public Tensor<T> DecodeFromTokens(Tensor<T> tokens)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(tokens);
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Settings.SamplingSeed);
        using var _ = new NoGradScope<T>();
        return MelToAudio(TokensToMel(IdsOf(tokens), random), random);
    }

    // ---------------------------------------------------------------- training

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        ThrowIfTokenMelTrainingUnsupported();
        return false;
    }

    /// <inheritdoc />
    // Train refuses token/mel pairs when the model needs more supervision than they carry.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> expectedOutput)
        => RequiredSupervision != TtsSupervision.None;

    /// <inheritdoc />
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        ThrowIfDisposed();
        if (IsOnnxMode) throw new NotSupportedException("Training is not supported in ONNX mode.");
        if (CurrentStage == CosyVoiceTrainingStage.Vocoder) return TrainVocoder(sample);
        var objective = BuildObjective(sample, _trainingRandom, training: true);
        return TrainWithCustomObjective(sample.Tokens, sample.Tokens, (_, _) => objective(), StageOptimizer());
    }

    /// <summary>Runs a language-model-only objective through the normal optimizer and parameter publication path.</summary>
    protected T TrainLanguageModelObjective(Tensor<T> tokens, Func<Tensor<T>> objective)
    {
        ThrowIfDisposed();
        if (IsOnnxMode || !HasPaperLayers) throw new NotSupportedException("This objective needs the native language model.");
        var previous = CurrentStage;
        CurrentStage = CosyVoiceTrainingStage.LanguageModel;
        try { return TrainWithCustomObjective(tokens, tokens, (_, _) => objective(), StageOptimizer()); }
        finally { CurrentStage = previous; }
    }

    /// <summary>
    /// One GAN step on an utterance (<c>HiFiGan.forward_discriminator</c>, then <c>forward_generator</c>): the recording
    /// cropped or padded to <see cref="CosyVoiceFamilyOptions.VocoderSegmentLength"/>, its mel, and its F0 (Harvest, as
    /// <c>compute_f0</c> extracts it). The discriminators learn from HiFT's output computed without gradients; HiFT then
    /// learns from the adversarial, feature-matching, mel, TPR and F0 losses.
    /// </summary>
    /// <returns>The generator's loss.</returns>
    private T TrainVocoder(TtsTrainingSample<T> sample)
    {
        var discriminators = _discriminators ?? throw new InvalidOperationException(
            "Training the vocoder needs HiFT's discriminators; build the model with IncludeDiscriminators = true.");
        var losses = _vocoderLosses ?? throw new InvalidOperationException("The vocoder losses are built with the discriminators.");
        var (real, mel, pitch) = VocoderTargets(sample, _trainingRandom);
        var random = _trainingRandom;

        _discriminatorTurn = true;
        try
        {
            TrainWithCustomObjective(sample.Tokens, sample.Tokens, (_, _) =>
            {
                Tensor<T> generated;
                using (new NoGradScope<T>())
                {
                    var audio = VocoderForward(mel, random);
                    generated = Engine.Reshape(audio, new[] { audio.Length });
                }
                return losses.Discriminator(discriminators.Forward(real), discriminators.Forward(generated));
            }, VocoderOptimizer("discriminator"));
        }
        finally
        {
            _discriminatorTurn = false;
        }

        var generator = GeneratorObjective(real, mel, pitch, random);
        return TrainWithCustomObjective(sample.Tokens, sample.Tokens, (_, _) => generator(), VocoderOptimizer("vocoder"));
    }

    // forward_generator's loss: HiFT's output from the mel and its own F0's excitation, against the recording.
    private Func<Tensor<T>> GeneratorObjective(Tensor<T> real, Tensor<T> mel, Tensor<T> pitch, Random random)
    {
        var discriminators = _discriminators ?? throw new InvalidOperationException(
            "Training the vocoder needs HiFT's discriminators; build the model with IncludeDiscriminators = true.");
        var losses = _vocoderLosses ?? throw new InvalidOperationException("The vocoder losses are built with the discriminators.");
        return () =>
        {
            var f0 = VocoderPredictF0(mel);
            var audio = VocoderDecode(mel, VocoderSource(f0, random));
            var generated = Engine.Reshape(audio, new[] { audio.Length });
            return losses.Generator(real, generated, discriminators.Forward(real), discriminators.Forward(generated), f0, pitch).Total;
        };
    }

    /// <summary>
    /// A vocoder step's targets (the recipe's <c>truncate</c>, <c>compute_fbank</c>, <c>compute_f0</c>): the recording
    /// <c>[segment]</c>, its mel <c>[1, MelChannels, frames]</c> and its F0 <c>[frames]</c> — Harvest (DIO when Harvest
    /// finds fewer than five voiced frames) refined by StoneMask at the mel's frame period, linearly resampled to the
    /// mel's frames — or <see cref="TtsTrainingSample{T}.Pitch"/> when given.
    /// </summary>
    internal (Tensor<T> Audio, Tensor<T> Mel, Tensor<T> Pitch) VocoderTargets(TtsTrainingSample<T> sample, Random random)
    {
        var o = Settings;
        var recording = sample.Audio ?? throw new ArgumentException("The vocoder trains on the recording; set Audio.", nameof(sample));
        int segment = o.VocoderSegmentLength, length = recording.Length;
        int start = length > segment ? random.Next(length - segment + 1) : 0;
        int taken = Math.Min(segment, length);
        // The segment, zero-padded past the end of a short recording.
        var audio = Engine.TensorSlice(Engine.Reshape(recording, new[] { length }), new[] { start }, new[] { taken });
        if (taken < segment) audio = Engine.PadNd(audio, new[] { 0, segment - taken }, AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);

        Tensor<T> features;
        using (new NoGradScope<T>()) features = MelSpectrogram(audio);
        int frames = features.Shape[0];
        var mel = Engine.Reshape(Engine.TensorTranspose(features), new[] { 1, o.MelChannels, frames });

        Tensor<T> pitch;
        if (sample.Pitch is { } given)
        {
            if (given.Length != frames) throw new ArgumentException($"Pitch needs one value per mel frame ({frames}).", nameof(sample));
            pitch = Engine.Reshape(given, new[] { frames });
        }
        else
        {
            pitch = Resize(Engine, HarvestF0(audio), frames);
        }
        return (audio, mel, pitch);
    }

    // compute_f0: pw.harvest at the mel's frame period, pw.dio if harvest finds fewer than five voiced frames, then
    // pw.stonemask.
    private Tensor<T> HarvestF0(Tensor<T> audio)
    {
        var o = Settings;
        double period = o.HopSize * 1000.0 / o.SampleRate;
        var detector = new AiDotNet.Audio.Pitch.WorldPitchDetector<T>(o.SampleRate);
        var (f0, positions) = detector.Harvest(audio, period);
        if (Engine.TensorCountNonzero(f0) < 5)
            (f0, positions) = new AiDotNet.Audio.Pitch.WorldPitchDetector<T>(o.SampleRate, refineWithStoneMask: false).EstimateF0(audio, period);
        return detector.StoneMask(audio, f0, positions);
    }

    // F.interpolate(mode='linear', align_corners=False) of a contour to `size` points: source = max(0, (i + 0.5) L / size
    // − 0.5), read as (1 − w) v[⌊source⌋] + w v[⌊source⌋ + 1] with both indices clamped to the contour.
    internal static Tensor<T> Resize(IEngine engine, Tensor<T> values, int size)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int length = values.Length;
        var flat = engine.Reshape(values, new[] { length });
        Tensor<int> low;
        Tensor<int> high;
        Tensor<T> weight;
        Tensor<T> keep;
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        {
            // Source positions in double (index arithmetic), as the reference computes them in float.
            var source = engine.TensorMax(engine.TensorAddScalar(engine.TensorMultiplyScalar(engine.TensorAddScalar(
                engine.TensorArange<double>(0, size, 1), 0.5), (double)length / size), -0.5), 0.0);
            low = engine.TensorMin(engine.TensorFloor(source).Cast<int>(), length - 1);
            high = engine.TensorMin(engine.TensorAddScalar(low, 1), length - 1);
            weight = engine.TensorSubtract(source, low.Cast<double>()).Cast<T>();
            keep = engine.TensorAddScalar(engine.TensorNegate(weight), ops.One);
        }
        var a = engine.TensorIndexSelect(flat, low, 0);
        var b = engine.TensorIndexSelect(flat, high, 0);
        return engine.TensorAdd(engine.TensorMultiply(keep, a), engine.TensorMultiply(weight, b));
    }

    /// <summary>Creates the optimizer declared for one native component; inference-only releases can supply a configured training rule.</summary>
    /// <param name="component">The language model, flow, vocoder or discriminator component.</param>
    /// <param name="warmupSteps">The number of warmup updates.</param>
    protected virtual IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateComponentOptimizer(string component, int warmupSteps)
    {
        bool languageOrFlow = component is "language model" or "flow";
        var recipe = PaperOptimizerFactory.Find(this, component);
        AiDotNet.LearningRateSchedulers.ILearningRateScheduler? schedule = null;
        if (languageOrFlow && recipe?.Schedule == AiDotNet.LearningRateSchedulers.LearningRateSchedulerType.NoamHoldAnnealing
            && recipe.HoldFraction == 0 && recipe.DecayRate == 0.5)
        {
            // cosyvoice/utils/scheduler.py WarmupLR: lr * sqrt(w) * min(t^-0.5, t*w^-1.5).
            // Its update count is independent of the generic optimizer's MaxIterations default.
            int warmup = Math.Max(1, warmupSteps);
            schedule = new AiDotNet.LearningRateSchedulers.NoamSchedule(1, warmup, Settings.LearningRate * Math.Sqrt(warmup));
        }
        else if (languageOrFlow && warmupSteps > 0 && recipe?.Schedule == AiDotNet.LearningRateSchedulers.LearningRateSchedulerType.Constant)
        {
            // An explicitly requested warmup on the constant-rate v2/v3 recipe, with t=step+1.
            schedule = new AiDotNet.LearningRateSchedulers.LinearWarmupScheduler(Settings.LearningRate,
                warmupSteps - 1, warmupInitLr: Settings.LearningRate / warmupSteps,
                decayMode: AiDotNet.LearningRateSchedulers.LinearWarmupScheduler.DecayMode.Constant);
        }
        return PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, component, warmupSteps,
            learningRateOverride: languageOrFlow ? Settings.LearningRate : null,
            weightDecayOverride: Settings.WeightDecay, learningRateSchedulerOverride: schedule);
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? VocoderOptimizer(string component)
    {
        if (_suppliedOptimizer is not null) return _suppliedOptimizer;
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> Create() => CreateComponentOptimizer(component, 0)
            ?? throw new InvalidOperationException($"{GetType().Name} declares an optimizer for the {component}.");
        if (component == "discriminator") return _discriminatorOptimizer ??= Create();
        if (!_stageOptimizers.TryGetValue(CosyVoiceTrainingStage.Vocoder, out var optimizer))
            _stageOptimizers[CosyVoiceTrainingStage.Vocoder] = optimizer = Create();
        return optimizer;
    }

    /// <inheritdoc />
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        ThrowIfDisposed();
        var objective = BuildObjective(sample, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Settings.SamplingSeed), training: false);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new NoGradScope<T>();
            return objective()[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// The stage's objective on one utterance: the language model's loss; the flow's conditional flow matching on the
    /// utterance's mel with a random prompt prefix and condition dropout; or HiFT's generator loss. Speech tokens come
    /// from <see cref="TtsTrainingSample{T}.CodecTokens"/> or the recording, the x-vector from
    /// <see cref="TtsTrainingSample{T}.SpeakerReference"/> or the recording, the mel from
    /// <see cref="TtsTrainingSample{T}.Mel"/> (<c>[frames, MelChannels]</c>) or the recording. A causal flow's tokens and
    /// mel are trimmed to the shorter at <c>TokenMelRatio</c> frames per token.
    /// </summary>
    internal Func<Tensor<T>> BuildObjective(TtsTrainingSample<T> sample, Random random, bool training)
    {
        Guard.NotNull(sample);
        if (!HasPaperLayers)
            throw new NotSupportedException("The objective needs the release's layers; this model was built from caller-supplied layers.");
        var o = Settings;
        if (CurrentStage == CosyVoiceTrainingStage.Vocoder)
        {
            var (real, logMel, pitch) = VocoderTargets(sample, random);
            return GeneratorObjective(real, logMel, pitch, random);
        }
        var text = IdsOf(sample.Tokens);
        if (text.Any(id => id < 0 || id >= TextVocabularySize))
            throw new ArgumentOutOfRangeException(nameof(sample), $"Text ids lie in [0, {TextVocabularySize}).");
        var speech = SpeechTokensOf(sample);
        var xvector = XVectorOf(sample);

        if (CurrentStage == CosyVoiceTrainingStage.LanguageModel)
            return () => LanguageModelLoss(text, speech, xvector, training, random);

        Tensor<T> mel;
        if (sample.Mel is { } given)
        {
            if (given.Rank != 2 || given.Shape[1] != o.MelChannels)
                throw new ArgumentException($"Expected a mel [frames, {o.MelChannels}].", nameof(sample));
            mel = given;
        }
        else
        {
            var recording = sample.Audio ?? throw new ArgumentException("The flow trains on the utterance's mel; set Mel or Audio.", nameof(sample));
            using (new NoGradScope<T>()) mel = MelSpectrogram(recording);
        }
        var flowConfiguration = FlowConfiguration;
        if (flowConfiguration.Causal)
        {
            int count = Math.Min(mel.Shape[0] / flowConfiguration.TokenMelRatio, speech.Length);
            if (count == 0) throw new ArgumentException("The utterance is too short for one speech token.", nameof(sample));
            speech = speech.Take(count).ToArray();
            mel = Engine.TensorSlice(mel, new[] { 0, 0 }, new[] { count * flowConfiguration.TokenMelRatio, o.MelChannels });
        }
        var target = Engine.Reshape(Engine.TensorTranspose(mel), new[] { 1, o.MelChannels, mel.Shape[0] });
        return () => FlowTrainingLoss(speech, target, xvector, training, random);
    }

    /// <summary>The speech-token-to-mel network's paper objective.</summary>
    protected virtual Tensor<T> FlowTrainingLoss(IReadOnlyList<int> speech, Tensor<T> target, Tensor<T> xvector,
        bool training, Random random) => Flow.TrainingLoss(speech, target, xvector, training, random);

    // The utterance's x-vector: SpeakerReference when it is one ([SpeakerEmbeddingDim]), else CAM++'s of the recording
    // SpeakerReference or Audio holds, at the model's sample rate, as the recipe's data preparation extracts it.
    private Tensor<T> XVectorOf(TtsTrainingSample<T> sample)
    {
        if (sample.SpeakerReference is { Rank: 1 } reference && reference.Length == Settings.SpeakerEmbeddingDim)
            return reference;
        var recording = sample.SpeakerReference ?? sample.Audio
            ?? throw new ArgumentException("Training needs the speaker's x-vector; set SpeakerReference (an x-vector or a recording) or Audio.", nameof(sample));
        return SpeakerEmbedding(recording, Settings.SampleRate);
    }

    private int[] SpeechTokensOf(TtsTrainingSample<T> sample)
    {
        if (sample.CodecTokens is { } tokens)
        {
            var ids = IdsOf(tokens);
            if (ids.Any(id => id < 0 || id >= Settings.CodebookSize))
                throw new ArgumentOutOfRangeException(nameof(sample), $"S3 tokens lie in [0, {Settings.CodebookSize}).");
            return ids;
        }
        var audio = sample.Audio ?? throw new ArgumentException("Training needs S3 speech tokens, or the recording.", nameof(sample));
        return SpeechTokens(audio, Settings.SampleRate);
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? StageOptimizer()
    {
        if (_suppliedOptimizer is not null) return _suppliedOptimizer;
        if (!_stageOptimizers.TryGetValue(CurrentStage, out var optimizer))
        {
            optimizer = CreateComponentOptimizer(
                    CurrentStage == CosyVoiceTrainingStage.LanguageModel ? "language model" : "flow", Settings.WarmupSteps)
                ?? throw new InvalidOperationException($"{GetType().Name} declares an optimizer for each stage.");
            _stageOptimizers[CurrentStage] = optimizer;
        }
        return optimizer;
    }

    /// <inheritdoc />
    /// <remarks>A stage updates its own network only (the vocoder stage HiFT, or its discriminators on their turn); the S3
    /// tokenizer and CAM++ stay as loaded.</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (!HasPaperLayers) return parameters;
        var layers = CurrentStage switch
        {
            CosyVoiceTrainingStage.LanguageModel => _lmLayers,
            CosyVoiceTrainingStage.Flow => _flowLayers,
            _ => _discriminatorTurn ? _discriminatorLayers : _hiftLayers,
        };
        var selected = new HashSet<Tensor<T>>(Training.TapeTrainingStep<T>.CollectParameters(layers.Cast<ILayer<T>>().ToList(), -1),
            Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(selected.Contains).ToList();
    }

    // ---------------------------------------------------------------- pretrained weights

    /// <summary>
    /// Loads original <c>llm.pt</c>, <c>flow.pt</c>, and <c>hift.pt</c> state dictionaries or their converted safetensors
    /// counterparts. The model-specific hooks load <paramref name="speechTokenizerFile"/> and the frozen CAM++
    /// encoder, using native converted parameters or the original ONNX graph according to the release.
    /// </summary>
    protected void LoadReleasedWeights(string modelDirectory, string speechTokenizerFile)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(modelDirectory)) throw new ArgumentException("The model directory is required.", nameof(modelDirectory));
        LoadCheckpoint(ComponentCheckpoint(modelDirectory, "llm"), LoadLanguageModel);
        LoadCheckpoint(ComponentCheckpoint(modelDirectory, "flow"), LoadFlowWeights);
        LoadCheckpoint(ComponentCheckpoint(modelDirectory, "hift"), LoadVocoderWeights);
        LoadSpeechTokenizerWeights(modelDirectory, speechTokenizerFile);
        LoadSpeakerEncoderCheckpoint(modelDirectory);
        InvalidateWeightCachesAfterSuccessfulWeightUpdate();
    }

    /// <summary>Whether HiFT's source uses the original <c>SineGen</c> at every rate (false: CosyVoice's choice, SineGen2 away
    /// from 22.05 kHz).</summary>
    private protected virtual bool HiftUsesOriginalSineGen => false;

    /// <summary>Loads the speech-token-to-mel state.</summary>
    private protected virtual void LoadFlowWeights(TorchTensorSource source) => Flow.LoadTorchWeights(source, "");

    /// <summary>Loads the mel-to-waveform state.</summary>
    private protected virtual void LoadVocoderWeights(TorchTensorSource source) => Hift.LoadTorchWeights(source);

    /// <summary>Loads or opens the frozen speech tokenizer.</summary>
    protected virtual void LoadSpeechTokenizerWeights(string modelDirectory, string speechTokenizerFile)
    {
        if (!TryLoadReleasedSpeechTokenizer(modelDirectory, speechTokenizerFile))
            LoadCheckpoint(Path.Combine(modelDirectory, speechTokenizerFile), source => SpeechTokenizer.LoadTorchWeights(source));
    }

    /// <summary>Loads the frozen speaker encoder.</summary>
    private protected virtual void LoadSpeakerEncoderWeights(TorchTensorSource source) => SpeakerEncoder.LoadTorchWeights(source);

    /// <summary>Loads the frozen speaker component; releases may provide its original ONNX graph.</summary>
    protected virtual void LoadSpeakerEncoderCheckpoint(string modelDirectory)
    {
        if (!TryLoadReleasedSpeakerEncoder(modelDirectory))
            LoadCheckpoint(Path.Combine(modelDirectory, "campplus.safetensors"), LoadSpeakerEncoderWeights);
    }

    private static string ComponentCheckpoint(string directory, string stem)
    {
        string converted = Path.Combine(directory, stem + ".safetensors");
        string original = Path.Combine(directory, stem + ".pt");
        return File.Exists(converted) || !File.Exists(original) ? converted : original;
    }

    /// <summary>
    /// Opens one original PyTorch state dictionary or converted safetensors file and loads from it with
    /// <paramref name="load"/>, each tensor's axes checked; the file is closed afterwards.
    /// </summary>
    private static void LoadCheckpoint(string path, Action<TorchTensorSource> load)
    {
        using var file = TorchCheckpointFile.Open(path, strictAxes: true);
        load(file);
    }

    // ---------------------------------------------------------------- housekeeping

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <summary>Whether this instance runs the native networks (not an ONNX session).</summary>
    protected bool IsNative => _useNativeMode;

    /// <summary>Throws once the model is disposed.</summary>
    protected void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? GetType().Name);
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        if (disposing) DisposeReleasedFrontends();
        base.Dispose(disposing);
    }
}
