using System.Collections.Generic;
// AiDotNet.Attributes is REQUIRED for [TensorLayout] to bind to the right type: two other Tensors
// namespaces declare a TensorLayout, and without this using the attribute silently resolves to one
// of those and the contract is never seen.
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Validation;

namespace AiDotNet.TextToSpeech;

/// <summary>
/// Base class for text-to-speech neural networks that can operate in both ONNX inference and native training modes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This class extends <see cref="NeuralNetworkBase{T}"/> to provide TTS-specific functionality
/// while maintaining full integration with the AiDotNet neural network infrastructure.
/// </para>
/// <para>
/// <b>For Beginners:</b> Text-to-speech models convert written text into spoken audio. This base class provides:
///
/// - Support for pre-trained ONNX models (fast inference with existing models)
/// - Full training capability from scratch (like other neural networks)
/// - Audio preprocessing utilities (mel-spectrogram computation, normalization)
/// - Text encoding utilities (phoneme/token conversion)
///
/// You can use this class in two ways:
/// 1. Load a pre-trained ONNX model for quick inference
/// 2. Build and train a new model from scratch
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "The encoded text or conditioning the layer stack consumes.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output,
    Note = "One frame per input position: the input's second axis is carried through as TIME and the "
         + "width is appended. Models whose Predict ends somewhere else state their own width through "
         + "OutputFeatureWidth, or decline by leaving it at 0.")]
public abstract partial class TtsModelBase<T> : NeuralNetworkBase<T>, IShapeContract,
    ISampleObjectiveModel<T, TtsTrainingSample<T>>
{
    /// <summary>
    /// The width of this model's <c>Predict</c> output, or 0 for "not stated".
    /// </summary>
    /// <remarks>
    /// <para>
    /// The shape here is the LAYER STACK'S, not the duration-predicted synthesis path that
    /// <c>TextToMel</c> drives: every <c>PredictCore</c> in this family is a plain fold over
    /// <c>Layers</c> - Tacotron2, FastSpeech2 and GlowTTS are all literally
    /// <c>foreach (var l in Layers) c = l.Forward(c)</c>.
    /// </para>
    /// <para>
    /// DEFAULTS TO 0 - "not stated" - rather than to <see cref="MelChannels"/>, and that was measured
    /// rather than chosen. Defaulting to MelChannels gave 18 agreed and 80 DISAGREED: the family
    /// splits into acoustic models that really do end at a mel width, and codec models that end at a
    /// token vocabulary (192, 626, 4096, 8192, 12288, 65536). A default right for 18 and wrong for 80
    /// is worse than no default, because the 80 then carry a confident false claim instead of an
    /// honest silence - and the sweep would report the family as broken rather than as unfinished.
    /// </para>
    /// <para>
    /// VIRTUAL AND DEFAULTED, not abstract: adding an abstract member to a public base breaks every
    /// external subclass, and a 0 lets a model that ends somewhere else opt out honestly instead of
    /// carrying a wrong width. The vocoders do exactly that - <c>VocoderBase</c> overrides
    /// <c>OutputAxesFor</c> outright, because a waveform is not a mel frame.
    /// </para>
    /// </remarks>
    protected virtual int OutputFeatureWidth => 0;

    /// <summary>
    /// The TTS family's output law: <c>[Batch, Time, OutputFeatureWidth]</c>, where Time is the
    /// input's second axis carried through.
    /// </summary>
    /// <remarks>
    /// MEASURED, and the first version of this was wrong in exactly the way a rank assumption usually
    /// is. It declared <c>[Batch, Width]</c> - rank 2 in, rank 2 out - and the sweep returned 86
    /// DISAGREEMENTS, every one of the form "in [1,64] contract says [1,80] but Predict returned
    /// [1,64,80]". The width was right; the RANK was not. These models emit one frame per input
    /// position, so the input axis survives as TIME and the width is appended to it. Nothing about
    /// "rank 2 in" implies "rank 2 out", and assuming so is what made the audio family's six
    /// rank-mismatched models look like width errors too.
    /// </remarks>
    public virtual IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        int width = OutputFeatureWidth;
        if (inputRank != 2 || width <= 0) return null;
        return
        [
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Features)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(width)),
        ];
    }

    /// <summary>
    /// Gets the audio sample rate in Hz.
    /// </summary>
    public int SampleRate { get; protected set; } = 22050;

    /// <summary>
    /// Gets the number of mel-spectrogram frequency channels.
    /// </summary>
    public int MelChannels { get; protected set; } = 80;

    /// <summary>
    /// Gets the hop size in audio samples for mel-spectrogram computation.
    /// </summary>
    public int HopSize { get; protected set; } = 256;

    /// <summary>
    /// Gets the model's hidden dimension.
    /// </summary>
    public int HiddenDim { get; protected set; } = 256;

    /// <inheritdoc/>
    protected override string? TrainingUnavailableReason =>
        IsOnnxMode ? OnnxTrainingUnavailableReason : base.TrainingUnavailableReason;

    /// <summary>
    /// Gets whether this model is running in ONNX inference mode.
    /// </summary>
    public bool IsOnnxMode =>
        OnnxEncoder is not null || OnnxDecoder is not null || OnnxModel is not null;

    /// <summary>
    /// Gets or sets the ONNX encoder model (for two-stage architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxEncoder { get; set; }

    /// <summary>
    /// Gets or sets the ONNX decoder model (for two-stage architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxDecoder { get; set; }

    /// <summary>
    /// Gets or sets the ONNX model (for single-model architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxModel { get; set; }

    /// <summary>
    /// Initializes a new instance of the TtsModelBase class.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="lossFunction">The loss function to use. If null, a default MSE loss is used.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for gradient clipping.</param>
    protected TtsModelBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        double maxGradNorm = 1.0
    )
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm) { }

    /// <summary>
    /// Gets whether this network supports training.
    /// </summary>
    public override bool SupportsTraining => !IsOnnxMode;

    [AiDotNet.Attributes.Scratch]
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _vocoderBaseOptimizer;

    /// <summary>
    /// Vocoder generators (those implementing <see cref="AiDotNet.TextToSpeech.Interfaces.IVocoder{T}"/>)
    /// train with AMSGrad rather than plain Adam. Their MRF / dilated-conv loss
    /// surfaces are bumpy enough that plain Adam's effective step can grow as the
    /// second-moment estimate shrinks near convergence, letting long training
    /// drift back up off the minimum. AMSGrad (Reddi et al. 2018; equivalent to
    /// <c>torch.optim.Adam(amsgrad=True)</c>) keeps a non-decreasing second-moment
    /// denominator, which bounds that drift. It is a strict convergence-stability
    /// improvement and does not affect inference. Non-vocoder TTS models (acoustic
    /// / end-to-end) keep the default base optimizer.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
    {
        if (
            this is AiDotNet.TextToSpeech.Interfaces.IVocoder<T>
            || this is AiDotNet.TextToSpeech.Interfaces.IEndToEndTts<T>
        )
        {
            return _vocoderBaseOptimizer ??= new AiDotNet.Optimizers.AdamOptimizer<
                T,
                Tensor<T>,
                Tensor<T>
            >(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { UseAMSGrad = true });
        }
        return base.GetOrCreateBaseOptimizer();
    }

    /// <summary>
    /// Trainable sub-networks a model runs outside its sequential <see cref="NeuralNetworkBase{T}.Layers"/> stack:
    /// a duration predictor reading the raw text (AlignTTS), an alignment network used only in training, and the like.
    /// </summary>
    /// <remarks>Layers added here take part in parameter counting, training, serialization and cloning exactly as
    /// stack layers do; a model declares them rather than wiring each of those surfaces itself.</remarks>
    protected readonly List<LayerBase<T>> ComponentLayers = new();

    /// <summary>Surfaces <see cref="ComponentLayers"/> to the parameter walk.</summary>
    protected override IEnumerable<LayerBase<T>?> GetExtraTrainableLayers()
    {
        foreach (var layer in base.GetExtraTrainableLayers())
            yield return layer;
        foreach (var layer in ComponentLayers)
            yield return layer;
    }

    private int _encoderLayerCount;

    /// <summary>
    /// The number of leading <see cref="NeuralNetworkBase{T}.Layers"/> that form the text encoder.
    /// </summary>
    /// <remarks>
    /// Synthesis runs the encoder, then the model's own step (variance adaptor, length regulator, alignment), then
    /// the decoder. The split is recorded by <see cref="AddEncoderDecoderLayers"/> from the layers actually built.
    /// Thirteen acoustic models used to recompute it from a per-block layer count; the factory had since changed to
    /// one layer per block, so the computed boundary (25 for a 10-layer FastSpeech 2) ran past the end of the stack
    /// and every call to <c>Synthesize</c> threw.
    /// </remarks>
    protected int EncoderLayerCount => _encoderLayerCount;

    /// <summary>
    /// Adds an encoder and a decoder to the layer stack and records where the encoder ends.
    /// </summary>
    protected void AddEncoderDecoderLayers(IEnumerable<ILayer<T>> encoderLayers, IEnumerable<ILayer<T>> decoderLayers)
    {
        Guard.NotNull(encoderLayers);
        Guard.NotNull(decoderLayers);
        Layers.AddRange(encoderLayers);
        _encoderLayerCount = Layers.Count;
        Layers.AddRange(decoderLayers);
    }

    /// <summary>
    /// Adds caller-supplied layers, which carry no declared encoder/decoder split.
    /// </summary>
    /// <remarks>The first half is taken as the encoder, as before; supply the split through
    /// <see cref="AddEncoderDecoderLayers"/> wherever it is known.</remarks>
    protected void AddUnsplitLayers(IEnumerable<ILayer<T>> layers)
    {
        Guard.NotNull(layers);
        Layers.AddRange(layers);
        _encoderLayerCount = Layers.Count / 2;
    }

    /// <summary>Runs the encoder layers (<c>Layers[0 .. EncoderLayerCount)</c>).</summary>
    protected Tensor<T> RunEncoder(Tensor<T> input)
    {
        var x = input;
        for (int i = 0; i < _encoderLayerCount; i++)
            x = Layers[i].Forward(x);
        return x;
    }

    /// <summary>Runs the decoder layers (<c>Layers[EncoderLayerCount ..]</c>).</summary>
    protected Tensor<T> RunDecoder(Tensor<T> hidden)
    {
        var x = hidden;
        for (int i = _encoderLayerCount; i < Layers.Count; i++)
            x = Layers[i].Forward(x);
        return x;
    }

    /// <summary>Runs <c>Layers[start .. end)</c> in order.</summary>
    protected Tensor<T> RunLayers(Tensor<T> input, int start, int end)
    {
        if (start < 0 || end > Layers.Count || start > end)
            throw new ArgumentOutOfRangeException(nameof(start), $"Layer range [{start}, {end}) is outside 0..{Layers.Count}.");
        var x = input;
        for (int i = start; i < end; i++)
            x = Layers[i].Forward(x);
        return x;
    }

    /// <summary>
    /// Converts text to the token ids the model reads, with the symbols and the cleaning of its official implementation.
    /// </summary>
    /// <remarks>
    /// <para>Text longer than the model's maximum text length is truncated. A symbol the model's table lacks is left out, or
    /// read as the table's unknown symbol, and reported once through <see cref="System.Diagnostics.Trace"/>.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException">This model cannot read text as it is configured; give it token ids.</exception>
    protected virtual Tensor<T> PreprocessText(string text)
    {
        Guard.NotNull(text);
        if (text.Length == 0 || MaxTextTokens <= 0)
            throw new ArgumentException("Text must contain at least one character.", nameof(text));
        var ids = ReadText(text) ?? throw new NotSupportedException($"{GetType().Name.Split('`')[0]} has no text front end in this configuration, "
            + "so it cannot turn text into the token ids it was trained on. Give the token ids to Predict.");
        if (ids.Count == 0)
            throw new ArgumentException("The text has no symbol that the model's symbol table contains.", nameof(text));
        return TtsIdTensors.From<T>(ids);
    }

    /// <summary>The token ids of <paramref name="text"/>, or null when the model has no text front end.</summary>
    private protected virtual List<int>? ReadText(string text) => null;

    /// <summary>Longest text, in tokens, the model reads.</summary>
    protected virtual int MaxTextTokens =>
        this is AiDotNet.TextToSpeech.Interfaces.ITtsModel<T> tts && tts.MaxTextLength > 0 ? tts.MaxTextLength : int.MaxValue;

    /// <summary>
    /// Synthesizes speech (or the model's acoustic output) from text: tokenize, run the network, postprocess.
    /// </summary>
    /// <remarks>
    /// The network forward is <see cref="NeuralNetworkBase{T}.Predict"/>, the same graph training updates, so what a
    /// user hears is what was trained. ONNX models run their loaded graph instead.
    /// </remarks>
    /// <summary>The tokens <see cref="Synthesize"/> feeds the model for <paramref name="text"/> (phoneme or character
    /// ids, as this model's front end reads text).</summary>
    public Tensor<T> TextToTokens(string text) => PreprocessText(text);

    /// <summary>Synthesizes <paramref name="text"/>: tokenizes it, runs the model (ONNX or native) and post-processes the output into audio.</summary>
    public virtual Tensor<T> Synthesize(string text)
    {
        var tokens = PreprocessText(text);
        var output = IsOnnxMode && OnnxModel is not null ? OnnxModel.Run(tokens) : Predict(tokens);
        return PostprocessAudio(output);
    }

    /// <summary>
    /// Supervision this model's paper trains on that a token/mel pair does not carry and that cannot be derived from
    /// the recording. A plain token/mel <c>Train</c> call refuses to train such a model.
    /// </summary>
    protected virtual TtsSupervision RequiredSupervision => TtsSupervision.None;

    /// <summary>
    /// Supervision outside the recording that this model trains on; anything other than
    /// <see cref="TtsSupervision.None"/> means training goes through <see cref="Train(TtsTrainingSample{T})"/>.
    /// </summary>
    public TtsSupervision TrainingSupervision => RequiredSupervision;

    /// <summary>
    /// Whether the model trains and is measured through its sample-level objective
    /// (<see cref="Train(TtsTrainingSample{T})"/>, <see cref="EvaluateTrainingObjective"/>): always when it needs
    /// supervision a token/mel pair lacks, and for a model whose synthesized length follows its own predictions, so
    /// that its prediction cannot be compared frame by frame with a target (StyleTTS).
    /// </summary>
    public virtual bool TrainsOnSampleObjective => RequiredSupervision != TtsSupervision.None;

    /// <summary>Trains on one utterance with the supervision its paper uses.</summary>
    /// <returns>The training loss of the step.</returns>
    public T Train(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        if ((RequiredSupervision & TtsSupervision.Durations) != 0 && sample.Durations is null)
            throw new ArgumentException(
                $"{GetType().Name} trains on per-token durations from a forced alignment; set {nameof(sample.Durations)}.",
                nameof(sample));
        if ((RequiredSupervision & TtsSupervision.SpeakerId) != 0 && sample.SpeakerId is null)
            throw new ArgumentException(
                $"{GetType().Name} trains a speaker table; set {nameof(sample.SpeakerId)}.", nameof(sample));
        if ((RequiredSupervision & TtsSupervision.Recording) != 0 && sample.Audio is null && sample.LinearSpectrogram is null)
            throw new ArgumentException(
                $"{GetType().Name} trains on the recording's linear spectrogram; set {nameof(sample.Audio)} or {nameof(sample.LinearSpectrogram)}.",
                nameof(sample));
        if ((RequiredSupervision & TtsSupervision.SpeakerReference) != 0 && sample.SpeakerReference is null)
            throw new ArgumentException(
                $"{GetType().Name} trains on a reference recording of the speaker; set {nameof(sample.SpeakerReference)}.",
                nameof(sample));
        if ((RequiredSupervision & TtsSupervision.LanguageId) != 0 && sample.LanguageId is null)
            throw new ArgumentException(
                $"{GetType().Name} trains a language table; set {nameof(sample.LanguageId)}.", nameof(sample));
        if ((RequiredSupervision & TtsSupervision.CodecTokens) != 0 && sample.CodecTokens is null && sample.Audio is null)
            throw new ArgumentException(
                $"{GetType().Name} trains on the recording's codec tokens; set {nameof(sample.CodecTokens)} or {nameof(sample.Audio)}.",
                nameof(sample));
        if ((RequiredSupervision & TtsSupervision.PromptCodecTokens) != 0 && sample.PromptCodecTokens is null)
            throw new ArgumentException(
                $"{GetType().Name} trains with the codec tokens of another utterance of the same speaker as a prompt; set " +
                $"{nameof(sample.PromptCodecTokens)}.", nameof(sample));
        if ((RequiredSupervision & TtsSupervision.Description) != 0 && sample.Description is null)
            throw new ArgumentException(
                $"{GetType().Name} trains on a description of how each recording sounds; set {nameof(sample.Description)}.",
                nameof(sample));
        if ((RequiredSupervision & TtsSupervision.Text) != 0 && string.IsNullOrWhiteSpace(sample.Text))
            throw new ArgumentException($"{GetType().Name} trains on the utterance's text; set the sample's {nameof(sample.Text)}.", nameof(sample));
        if ((RequiredSupervision & TtsSupervision.ReferenceRecording) != 0 && sample.SpeakerReference is null && sample.Audio is null)
            throw new ArgumentException(
                $"{GetType().Name} reads the speaker from a recording; set {nameof(sample.SpeakerReference)} or {nameof(sample.Audio)}.",
                nameof(sample));
        if (sample.Audio is not null && sample.Mel is null && !_toldOfOlderMel && Options is IMelHistory { TrainedOnOlderMel: true })
        {
            _toldOfOlderMel = true;
            System.Diagnostics.Trace.TraceWarning(
                $"This {GetType().Name} was loaded from a file of release 0.236 or older, which trained on another mel spectrogram than the "
                + "official code. Recordings are now read as the official code reads them, so further training moves the model to that mel. "
                + "Train it again from the start, load official weights, or supply the mel yourself.");
        }
        return TrainOnSample(sample);
    }

    [AiDotNet.Attributes.Scratch]
    private bool _toldOfOlderMel;

    /// <summary>Codebooks per frame of the codec tokens this model trains on (0 for a model that does not).</summary>
    public virtual int CodecTokenCodebooks => 0;

    /// <summary>Codes per codebook of those codec tokens (0 for a model that does not train on them).</summary>
    public virtual int CodecTokenVocabulary => 0;

    /// <summary>
    /// The voice synthesis and prediction use, for models whose paper defines inference relative to a speaker or a
    /// reference recording (see <see cref="SynthesisVoiceRequirement"/>).
    /// </summary>
    public TtsVoice<T>? Voice { get; set; }

    /// <summary>
    /// What <see cref="Voice"/> must carry for this model to synthesize: <see cref="TtsSupervision.SpeakerId"/>,
    /// <see cref="TtsSupervision.SpeakerReference"/>, or <see cref="TtsSupervision.None"/> for a model that
    /// synthesizes from text alone.
    /// </summary>
    protected virtual TtsSupervision RequiredVoice => TtsSupervision.None;

    /// <summary>What a voice must carry for this model to synthesize; <see cref="TtsSupervision.None"/> when text
    /// alone determines the output.</summary>
    public TtsSupervision SynthesisVoiceRequirement => RequiredVoice;

    /// <summary>
    /// Returns <see cref="Voice"/>, or throws naming what is missing when the model's paper needs a voice to
    /// synthesize and none (or an incomplete one) is set.
    /// </summary>
    protected TtsVoice<T> RequireVoice()
    {
        var voice = Voice ?? throw new InvalidOperationException(
            $"{GetType().Name} synthesizes in a given voice ({RequiredVoice}); set {nameof(Voice)} first.");
        if ((RequiredVoice & TtsSupervision.SpeakerReference) != 0 && voice.Reference is null)
            throw new InvalidOperationException(
                $"{GetType().Name} reads a reference recording of the speaker; set {nameof(TtsVoice<T>.Reference)} on {nameof(Voice)}.");
        if ((RequiredVoice & TtsSupervision.ReferenceRecording) != 0 && voice.ReferenceAudio is null)
            throw new InvalidOperationException(
                $"{GetType().Name} reads a recording of the speaker; set {nameof(TtsVoice<T>.ReferenceAudio)} on {nameof(Voice)}.");
        if ((RequiredVoice & TtsSupervision.LanguageId) != 0 && voice.LanguageId is null)
            throw new InvalidOperationException(
                $"{GetType().Name} speaks one of several languages; set {nameof(TtsVoice<T>.LanguageId)} on {nameof(Voice)}.");
        if ((RequiredVoice & TtsSupervision.Description) != 0 && voice.Description is null)
            throw new InvalidOperationException(
                $"{GetType().Name} synthesizes the voice a description gives; set {nameof(TtsVoice<T>.Description)} on {nameof(Voice)}.");
        return voice;
    }

    /// <summary>
    /// Evaluates the training objective on <paramref name="sample"/> without updating the model, for models whose
    /// training goes through <see cref="Train(TtsTrainingSample{T})"/>.
    /// </summary>
    public virtual T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        // The objective TrainOnSample's token/mel step takes, on the same derived spectrogram.
        return this is ITrainingObjectiveProvider<T> objective
            ? objective.EvaluateTrainingObjective(sample.Tokens, DeriveAcousticTargets(sample).Mel)
            : throw new NotSupportedException($"{GetType().Name} does not define a sample-level training objective.");
    }

    /// <summary>Trains on several utterances, one step each.</summary>
    public void Train(IEnumerable<TtsTrainingSample<T>> samples)
    {
        Guard.NotNull(samples);
        foreach (var sample in samples) Train(sample);
    }

    /// <summary>
    /// One training step on <paramref name="sample"/>. The default trains the token/mel pair through the ordinary
    /// <c>Train</c>, deriving the mel from the recording when it is absent; models with richer objectives override it.
    /// </summary>
    protected virtual T TrainOnSample(TtsTrainingSample<T> sample)
    {
        var targets = DeriveAcousticTargets(sample);
        Train(sample.Tokens, targets.Mel);
        return LastLoss ?? NumOps.Zero;
    }

    /// <summary>
    /// Throws when this model needs supervision that a token/mel pair cannot provide. Models call it at the top of
    /// their token/mel <c>Train</c>.
    /// </summary>
    protected void ThrowIfTokenMelTrainingUnsupported()
    {
        if (RequiredSupervision != TtsSupervision.None)
            throw new NotSupportedException(
                $"{GetType().Name} trains on {RequiredSupervision} that a token/mel pair does not carry; " +
                "use Train(TtsTrainingSample), or give AiModelBuilder.BuildAsync a list of such samples.");
    }

    [AiDotNet.Attributes.Scratch]
    private TacotronSpectrogram? _cachedTargetSpectrogram;

    [AiDotNet.Attributes.Scratch]
    private AiDotNet.Audio.Pitch.WorldPitchDetector<T>? _cachedPitchDetector;

    [AiDotNet.Attributes.Scratch]
    private int _cachedPitchSampleRate;

    [AiDotNet.Attributes.Scratch]
    private (int SampleRate, int FftSize, int HopSize, int WindowSize, int MelChannels, double MinFreq, double MaxFreq, AiDotNet.TextToSpeech.Vocoders.DifferentiableMel<T> Mel)? _cachedHiFiGanMel;

    private TacotronSpectrogram GetOrCreateTargetSpectrogram()
    {
        int sr = SampleRate, fft = TargetFftSize, hop = HopSize, win = TargetWindowSize, mels = MelChannels;
        var cached = _cachedTargetSpectrogram;
        if (cached is not null && cached.SampleRate == sr && cached.FftSize == fft && cached.HopLength == hop
            && cached.WindowLength == win && cached.MelChannels == mels)
            return cached;
        // Tacotron 2's 8 kHz mel ceiling assumes 22.05 kHz audio; at lower rates the bands stop at Nyquist.
        cached = new TacotronSpectrogram(sr, fft, hop, win, mels, maxFrequency: Math.Min(8000.0, sr / 2.0));
        _cachedTargetSpectrogram = cached;
        return cached;
    }

    private AiDotNet.Audio.Pitch.WorldPitchDetector<T> GetOrCreatePitchDetector()
    {
        int sr = SampleRate;
        if (_cachedPitchDetector is not null && _cachedPitchSampleRate == sr)
            return _cachedPitchDetector;
        _cachedPitchSampleRate = sr;
        return _cachedPitchDetector = new AiDotNet.Audio.Pitch.WorldPitchDetector<T>(sr);
    }

    /// <summary>
    /// Completes an utterance's acoustic targets from its recording, as the papers derive them: the Tacotron 2 mel
    /// spectrogram, WORLD F0 at the mel frame period, and the STFT frame energy. Supplied values are kept. Pitch and
    /// energy are aligned to the mel frame count.
    /// </summary>
    protected AcousticTargets<T> DeriveAcousticTargets(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        var spectrogram = GetOrCreateTargetSpectrogram();
        Tensor<T>? audio = sample.Audio is null ? null : Engine.Reshape(sample.Audio, new[] { sample.Audio.Length });
        Tensor<T>? magnitude = audio is null ? null : spectrogram.Magnitude(PreEmphasize(audio));

        Tensor<T> mel;
        if (sample.Mel is not null)
        {
            mel = sample.Mel;
        }
        else
        {
            if (audio is null || magnitude is null)
                throw new ArgumentException("Supply the recording or its mel spectrogram.", nameof(sample));
            mel = TargetMel(audio, magnitude, spectrogram);
        }
        int frames = mel.Shape[0];

        Tensor<T>? pitch = sample.Pitch;
        if (pitch is null && audio is not null)
            pitch = GetOrCreatePitchDetector().EstimateF0(audio, spectrogram.FramePeriodMs).F0;
        Tensor<T>? energy = sample.Energy;
        if (energy is null && magnitude is not null)
            energy = spectrogram.Energy(magnitude);

        Tensor<T>? linear = sample.LinearSpectrogram;
        if (linear is null && magnitude is not null)
            linear = Engine.TensorLog(Engine.TensorMax(magnitude, NumOps.FromDouble(spectrogram.ClipValue)));

        return new AcousticTargets<T>(mel, frames,
            pitch is null ? null : AlignToFrames(pitch, frames),
            energy is null ? null : AlignToFrames(energy, frames),
            linear);
    }

    /// <summary>The log-mel target <c>[frames, MelChannels]</c> of a recording: Tacotron 2's here. A model whose reference
    /// code computes another one, or is spoken by a vocoder that reads another one, computes that.</summary>
    private protected virtual Tensor<T> TargetMel(Tensor<T> audio, Tensor<T> magnitude, TacotronSpectrogram spectrogram)
        => spectrogram.LogMelOfMagnitude(magnitude);

    /// <summary>Frames <c>[count, columns]</c> of silence for the end of a log spectrogram: the logarithm of its floor. Zeros
    /// would be frames of magnitude 1, louder than speech.</summary>
    private protected Tensor<T> SilentFrames(int count, int columns, double floor = 1e-5)
        => Engine.TensorAddScalar(new Tensor<T>(new[] { count, columns }), NumOps.FromDouble(Math.Log(floor)));

    /// <summary>HiFi-GAN's log mel <c>[frames, MelChannels]</c> (its <c>mel_spectrogram</c>, which BigVGAN and Matcha-TTS
    /// share): (FFT − hop) / 2 reflected samples on each side, <c>√(power + 1e-9)</c>, librosa's filters.</summary>
    private protected Tensor<T> HiFiGanMel(Tensor<T> audio, double minFrequency, double maxFrequency)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int sr = SampleRate, fft = TargetFftSize, hop = HopSize, win = TargetWindowSize, mels = MelChannels;
        double clampedMax = Math.Min(maxFrequency, sr / 2.0);
        AiDotNet.TextToSpeech.Vocoders.DifferentiableMel<T> mel;
        if (_cachedHiFiGanMel is { } c && c.SampleRate == sr && c.FftSize == fft && c.HopSize == hop
            && c.WindowSize == win && c.MelChannels == mels && c.MinFreq == minFrequency && c.MaxFreq == clampedMax)
        {
            mel = c.Mel;
        }
        else
        {
            mel = new AiDotNet.TextToSpeech.Vocoders.DifferentiableMel<T>(Engine, sr, fft, hop, win, mels, minFrequency, clampedMax);
            _cachedHiFiGanMel = (sr, fft, hop, win, mels, minFrequency, clampedMax, mel);
        }
        return mel.Forward(audio);
    }

    /// <summary>The frames <see cref="TargetMel"/> gives a recording of <paramref name="samples"/> samples; a centered
    /// spectrogram here. A model with another mel counts its own.</summary>
    internal virtual int TargetFrames(int samples)
        => AiDotNet.Audio.Features.EngineStft<double>.FrameCount(samples, TargetFftSize, HopSize);

    /// <summary>The frames of <see cref="HiFiGanMel"/>, which pads by half of what the window exceeds the hop.</summary>
    private protected int HiFiGanFrames(int samples)
    {
        int inside = samples + 2 * ((TargetFftSize - HopSize) / 2) - TargetFftSize;
        return inside < 0 ? 0 : 1 + inside / HopSize;
    }

    /// <summary>Analysis window length, in samples, of the spectrograms the targets are computed with.</summary>
    protected virtual int TargetWindowSize => TargetFftSize;

    /// <summary>Pre-emphasis coefficient applied to the recording before its spectrograms (Tacotron: 0.97); 0 for none.
    /// Pitch is estimated from the recording as recorded.</summary>
    protected virtual double PreEmphasis => 0.0;

    /// <summary>Bins of the linear spectrogram target, <c>fftSize / 2 + 1</c>.</summary>
    public int LinearSpectrogramBins => TargetFftSize / 2 + 1;

    // y[0] = x[0], y[n] = x[n] − k x[n − 1].
    private Tensor<T> PreEmphasize(Tensor<T> audio)
    {
        double k = PreEmphasis;
        int length = audio.Length;
        if (k == 0.0 || length < 2)
            return audio;
        var current = Engine.TensorSlice(audio, new[] { 1 }, new[] { length - 1 });
        var previous = Engine.TensorSlice(audio, new[] { 0 }, new[] { length - 1 });
        var emphasized = Engine.TensorSubtract(current, Engine.TensorMultiplyScalar(previous, NumOps.FromDouble(k)));
        return Engine.TensorConcatenate(new[] { Engine.TensorSlice(audio, new[] { 0 }, new[] { 1 }), emphasized }, 0);
    }

    /// <summary>FFT and window size used to derive targets from a recording (Tacotron 2: 1024).</summary>
    protected virtual int TargetFftSize =>
        Options is TtsModelOptions ttsOptions && ttsOptions.FftSize > 0 ? ttsOptions.FftSize : 1024;

    private Tensor<T> AlignToFrames(Tensor<T> values, int frames)
    {
        int count = values.Length;
        var flat = Engine.Reshape(values, new[] { count });
        if (count == frames) return flat;
        if (count == 0) throw new ArgumentException("Per-frame pitch or energy targets are empty.", nameof(values));
        // The pitch tracker and the STFT can disagree by a frame at the end; repeat or drop the last value.
        Tensor<int> rows;
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
            rows = Engine.TensorMin(Engine.TensorArange<int>(0, frames, 1), count - 1);
        return Engine.TensorIndexSelect(flat, rows, 0);
    }


    /// <summary>
    /// Postprocesses model output into the final audio format.
    /// </summary>
    /// <param name="modelOutput">Raw output from the model.</param>
    /// <returns>Postprocessed audio tensor.</returns>
    protected abstract Tensor<T> PostprocessAudio(Tensor<T> modelOutput);

    /// <summary>
    /// Normalizes a mel-spectrogram tensor.
    /// </summary>
    /// <param name="mel">Mel-spectrogram tensor.</param>
    /// <param name="minLevel">Minimum amplitude level in dB (default: -100).</param>
    /// <param name="refLevel">Reference amplitude level in dB (default: 20).</param>
    /// <returns>Normalized mel-spectrogram tensor.</returns>
    protected Tensor<T> NormalizeMel(
        Tensor<T> mel,
        double minLevel = -100.0,
        double refLevel = 20.0
    )
    {
        double range = refLevel - minLevel;
        if (Math.Abs(range) < 1e-10)
            range = 1.0;

        var shifted = Engine.TensorAddScalar(mel, NumOps.FromDouble(-minLevel));
        var normalized = Engine.TensorDivideScalar(shifted, NumOps.FromDouble(range));
        return Engine.TensorClamp(normalized, NumOps.Zero, NumOps.One);
    }

    /// <summary>
    /// Applies GELU activation function element-wise.
    /// </summary>
    /// <param name="x">Input value.</param>
    /// <returns>GELU-activated value.</returns>
    protected static double Gelu(double x)
    {
        return x * 0.5 * (1.0 + Math.Tanh(Math.Sqrt(2.0 / Math.PI) * (x + 0.044715 * x * x * x)));
    }

    /// <summary>
    /// Applies softmax to convert logits to probabilities.
    /// </summary>
    /// <param name="logits">Raw scores.</param>
    /// <returns>Probabilities that sum to 1.</returns>
    protected Tensor<T> Softmax(Tensor<T> logits)
    {
        // One distribution over every element (the max-shifted exponentials sum to at least 1).
        var flat = Engine.Reshape(logits, new[] { logits.Length });
        return Engine.Reshape(Engine.TensorSoftmax(flat, axis: 0), logits._shape);
    }

    /// <summary>Token or symbol ids as a <c>[count]</c> tensor of T.</summary>
    protected static Tensor<T> IdTensor(IReadOnlyList<int> ids)
        => TtsIdTensors.From<T>(ids);

    /// <summary>Each element rounded half to even (as <see cref="Math.Round(double)"/>), as ints: ids carried in T.</summary>
    protected int[] RoundedIds(Tensor<T> tensor)
    {
        Guard.NotNull(tensor);
        if (tensor.LazySource is null)
        {
            using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
            {
                return Engine.TensorRound(tensor).Cast<int>().ToArray();
            }
        }

        return Engine.TensorRound(tensor).Cast<int>().ToArray();
    }

    /// <summary>
    /// Detaches <paramref name="tensor"/> from backpropagation via <see cref="IEngine.StopGradient{T}"/> without
    /// materializing traced graph values onto the host.
    /// </summary>
    protected Tensor<T> DetachTensor(Tensor<T> tensor)
    {
        Guard.NotNull(tensor);
        return Engine.StopGradient(tensor);
    }

    /// <summary>
    /// Trains one custom-objective generator step while retaining an intermediate generator output tensor across both
    /// compiled-plan replay and eager fallback so an alternating discriminator step can consume the detached output.
    /// </summary>
    private protected (T Loss, Tensor<T>? CapturedOutput) TrainWithCapturedOutput(
        Tensor<T> input,
        Tensor<T> expected,
        string retainKey,
        Func<Tensor<T>, Tensor<T>, Action<Tensor<T>>, Tensor<T>> objective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
    {
        Tensor<T>? eagerCaptured = null;
        using var capture = AiDotNet.Tensors.Engines.Autodiff.RetainedOutputCapture<T>.Begin();
        var loss = TrainWithCustomObjective(
            input,
            expected,
            (stepInput, stepExpected) => objective(stepInput, stepExpected, generated =>
            {
                eagerCaptured = generated;
                if (AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>())
                {
                    AiDotNet.Tensors.Engines.Autodiff.GradientRecording.RetainOutput(
                        retainKey,
                        Engine.TensorAddScalar(Engine.StopGradient(generated), NumOps.Zero));
                }
            }),
            optimizer);
        capture.Complete();
        var captured = capture.Get(retainKey);
        return (loss, captured);
    }

    /// <summary>
    /// <c>x / max(‖x‖₂, eps)</c> over the whole tensor (<c>torch.nn.functional.normalize</c>). The norm is taken after
    /// scaling by the peak magnitude, so its sum of squares cannot overflow a narrow T.
    /// </summary>
    protected Tensor<T> NormalizeL2(Tensor<T> tensor, double eps)
    {
        Guard.NotNull(tensor);
        if (tensor.Length == 0) return tensor;
        var allAxes = Enumerable.Range(0, tensor.Rank).ToArray();
        var abs = Engine.TensorAbs(tensor);
        var peak = Engine.ReduceMax(abs, allAxes, keepDims: true);
        var safePeak = Engine.TensorMax(peak, NumOps.FromDouble(1e-30));
        var scaled = Engine.TensorDivide(tensor, safePeak);
        var scaledNorm = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(scaled), allAxes, keepDims: true));
        var scaledEps = Engine.TensorDivide(
            new Tensor<T>(new[] { NumOps.FromDouble(eps) }, safePeak._shape),
            safePeak);
        var scaledDenom = Engine.TensorMax(scaledNorm, scaledEps);
        return Engine.TensorDivide(scaled, scaledDenom);
    }

    /// <summary>
    /// The index of the first largest element of a tensor read flat (a scan that keeps the earlier index on ties).
    /// The ties are broken explicitly: each maximal element is keyed by <c>n − index</c>, so the arg-max is unique.
    /// </summary>
    protected int FirstArgMax(Tensor<T> values) => FirstArgMax(Engine, values);

    /// <summary>
    /// <see cref="FirstArgMax(Tensor{T})"/> on <paramref name="engine"/>. The maximal elements are found with one engine
    /// comparison and the first of them is picked by an int scan: an index carried in T is inexact past 2,048 in Half and
    /// overflows past 65,504.
    /// </summary>
    internal static int FirstArgMax(AiDotNet.Tensors.Engines.IEngine engine, Tensor<T> values)
    {
        Guard.NotNull(engine);
        Guard.NotNull(values);
        int n = values.Length;
        if (n == 0) throw new ArgumentException("There is no element to choose.", nameof(values));
        var flat = engine.Reshape(values, new[] { n });
        int first = Array.IndexOf(engine.TensorEquals(flat, engine.TensorMaxValue(flat)).Cast<int>().ToArray(), 1);
        return first >= 0 ? first : 0;
    }

    /// <summary>
    /// Integral values carried in T (already rounded or truncated) as ints, with a checked conversion's contract: an
    /// <see cref="OverflowException"/> carrying <paramref name="message"/> for NaN or a value outside Int32. The extremes
    /// are compared as doubles, since a narrow T cannot hold ±2³¹ (Half rounds them to ±∞, which a comparison in T then
    /// lets through).
    /// </summary>
    internal static int[] CheckedInt32(AiDotNet.Tensors.Engines.IEngine engine, Tensor<T> integral, string message)
    {
        Guard.NotNull(engine);
        Guard.NotNull(integral);
        if (integral.Length == 0) return Array.Empty<int>();
        var ops = MathHelper.GetNumericOperations<T>();
        // x == x fails exactly at NaN.
        bool hasNaN = Array.IndexOf(engine.TensorEquals(integral, integral).Cast<int>().ToArray(), 0) >= 0;
        if (hasNaN
            || ops.ToDouble(engine.TensorMaxValue(integral)) >= 2147483648.0
            || ops.ToDouble(engine.TensorMinValue(integral)) < -2147483648.0)
            throw new OverflowException(message);
        return integral.Cast<int>().ToArray();
    }

    /// <summary>Level-major codec codes <c>[levels, frames]</c> (the first <paramref name="levels"/> levels) as a
    /// frame-major tensor <c>[frames, levels]</c> of T.</summary>
    protected static Tensor<T> FrameMajorCodes(int[,] codes, int levels)
    {
        Guard.NotNull(codes);
        int frames = codes.GetLength(1);
        var flat = new int[frames * levels];
        for (int f = 0; f < frames; f++)
            for (int q = 0; q < levels; q++) flat[f * levels + q] = codes[q, f];
        return TtsIdTensors.From<T>(flat, new[] { frames, levels });
    }

    /// <summary>Frame-major codec tokens <c>[frames, levels]</c> carried in T, rounded half to even, as level-major
    /// codes <c>[levels, frames]</c>.</summary>
    protected int[,] LevelMajorCodes(Tensor<T> tokens)
    {
        Guard.NotNull(tokens);
        int frames = tokens.Shape[0], levels = tokens.Shape[1];
        var flat = RoundedIds(tokens);
        var codes = new int[levels, frames];
        for (int f = 0; f < frames; f++)
            for (int q = 0; q < levels; q++) codes[q, f] = flat[f * levels + q];
        return codes;
    }

    /// <summary>The frame mask <c>[1, 1, 1, padded]</c>: 1 on the first <paramref name="frames"/> frames, 0 on the padding.</summary>
    protected Tensor<T> PaddedFrameMask(int frames, int padded)
    {
        var valid = Tensor<T>.CreateDefault(new[] { 1, 1, 1, frames }, NumOps.One);
        return frames == padded ? valid
            : Engine.TensorConcatenate(new[] { valid, new Tensor<T>(new[] { 1, 1, 1, padded - frames }) }, 3);
    }

    /// <summary>Inference durations <c>(int)(⌈exp(log d̂)⌉ · lengthScale)</c> (truncated toward zero), as Grad-TTS and
    /// its descendants compute them.</summary>
    protected int[] CeilScaledDurations(Tensor<T> logDurations, double lengthScale)
    {
        Guard.NotNull(logDurations);
        return Engine.TensorTrunc(Engine.TensorMultiplyScalar(Engine.TensorCeiling(Engine.TensorExp(logDurations)),
            NumOps.FromDouble(lengthScale))).Cast<int>().ToArray();
    }

    /// <summary>
    /// The log-duration target <c>log(eps + d)</c> <c>[durations.Length]</c>. A zero duration's target is
    /// <c>log(eps)</c> itself, which adding a narrow T's rounded eps (0 in Half for 1e-8) would turn into −∞.
    /// </summary>
    protected Tensor<T> LogDurationTarget(int[] durations, double eps)
    {
        Guard.NotNull(durations);
        var counts = IdTensor(durations);
        return Engine.TensorWhere(Engine.TensorEquals(counts, NumOps.Zero),
            Tensor<T>.CreateDefault(new[] { durations.Length }, NumOps.FromDouble(Math.Log(eps))),
            Engine.TensorLog(Engine.TensorAddScalar(counts, NumOps.FromDouble(eps))));
    }

    /// <summary>An int matrix <c>[rows, columns]</c> as a tensor of T with the same layout.</summary>
    protected static Tensor<T> IntMatrixTensor(int[,] values)
    {
        Guard.NotNull(values);
        return TtsIdTensors.FromGrid<T>(values);
    }

    /// <summary>A <c>[rows, columns]</c> tensor of ids carried in T, rounded half to even, as an int matrix.</summary>
    protected int[,] RoundedIdMatrix(Tensor<T> tensor)
    {
        Guard.NotNull(tensor);
        int rows = tensor.Shape[0], columns = tensor.Shape[1];
        var flat = RoundedIds(tensor);
        var values = new int[rows, columns];
        Buffer.BlockCopy(flat, 0, values, 0, flat.Length * sizeof(int));
        return values;
    }

    /// <summary>Row <paramref name="index"/> of a <c>[batch, n]</c> tensor, as a <c>[n]</c> tensor.</summary>
    protected Tensor<T> BatchRow(Tensor<T> batch, int index)
    {
        Guard.NotNull(batch);
        int n = batch.Shape[1];
        return Engine.Reshape(Engine.TensorSlice(batch, new[] { index, 0 }, new[] { 1, n }), new[] { n });
    }

    /// <summary>
    /// Per-utterance outputs <c>[frames_b, ≥ columns]</c> as one <c>[batch, longest, columns]</c> tensor: the first
    /// <paramref name="columns"/> channels of each, zero-padded after its last frame.
    /// </summary>
    protected Tensor<T> PadAndStack(IReadOnlyList<Tensor<T>> outputs, int columns)
    {
        Guard.NotNull(outputs);
        int longest = outputs.Max(o => o.Shape[0]);
        var padded = new Tensor<T>[outputs.Count];
        for (int b = 0; b < padded.Length; b++)
        {
            int length = outputs[b].Shape[0];
            var rows = Engine.TensorSlice(outputs[b], new[] { 0, 0 }, new[] { length, columns });
            padded[b] = length < longest
                ? Engine.TensorConcatenate(new[] { rows, new Tensor<T>(new[] { longest - length, columns }) }, 0)
                : rows;
        }
        return Engine.TensorStack(padded, 0);
    }

    /// <summary>A <c>[flags.Count, columns]</c> tensor that is 1 on the rows whose flag is set and 0 elsewhere.</summary>
    protected Tensor<T> RowMask(IReadOnlyList<bool> flags, int columns)
    {
        Guard.NotNull(flags);
        var set = new int[flags.Count];
        for (int i = 0; i < set.Length; i++) set[i] = flags[i] ? 1 : 0;
        return Engine.TensorTile(TtsIdTensors.From<T>(set, new[] { set.Length, 1 }), new[] { 1, columns });
    }

    /// <summary>
    /// The hard monotonic alignment <c>[durations.Length, sum(durations)]</c> that expands phoneme i over its
    /// durations[i] frames: row i is 1 on those frames and 0 elsewhere.
    /// </summary>
    protected Tensor<T> DurationAlignment(int[] durations) => DurationAlignment(Engine, durations);

    /// <summary>The alignment of <see cref="DurationAlignment(int[])"/> on <paramref name="engine"/>.</summary>
    internal static Tensor<T> DurationAlignment(AiDotNet.Tensors.Engines.IEngine engine, int[] durations)
    {
        Guard.NotNull(engine);
        Guard.NotNull(durations);
        int total = durations.Sum();
        var owner = new int[total];
        int frame = 0;
        for (int i = 0; i < durations.Length; i++)
            for (int f = 0; f < durations[i]; f++) owner[frame++] = i;
        if (total == 0 || durations.Length == 0)
            return new Tensor<T>(new[] { durations.Length, total });
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        {
            var frameToPhoneme = engine.TensorOneHot<T>(new Tensor<int>(owner, new[] { total }), durations.Length);
            return engine.TensorTranspose(frameToPhoneme);
        }
    }

    /// <summary>
    /// The phoneme-average weights <c>[durations.Length, frames]</c>: row p is 1 / d_p on phoneme p's frames of
    /// <see cref="DurationAlignment(int[])"/> and 0 on the frames past <c>sum(durations)</c>, so their product with a
    /// <c>[frames, C]</c> sequence is each phoneme's mean frame. A phoneme with no frames keeps its zero row (no 0 · ∞).
    /// </summary>
    internal static Tensor<T> DurationAverage(AiDotNet.Tensors.Engines.IEngine engine, int[] durations, int frames)
    {
        Guard.NotNull(engine);
        Guard.NotNull(durations);
        int total = durations.Sum();
        if (total > frames)
            throw new ArgumentOutOfRangeException(nameof(durations), $"The durations cover {total} frames but there are {frames}.");
        var ops = MathHelper.GetNumericOperations<T>();
        var alignment = DurationAlignment(engine, durations);                                           // [L, total]
        if (total < frames)
            alignment = engine.TensorConcatenate(new[] { alignment, new Tensor<T>(new[] { durations.Length, frames - total }) }, 1);
        var counts = TtsIdTensors.From<T>(durations, new[] { durations.Length, 1 });
        var inverse = engine.TensorWhere(engine.TensorEquals(counts, ops.Zero), counts, engine.TensorReciprocal(counts));
        return engine.TensorMultiply(alignment, engine.TensorTile(inverse, new[] { 1, frames }));
    }

    /// <summary>The most pairwise differences one block of <see cref="AlignmentScores"/> holds at a time.</summary>
    private const int AlignmentBlockEntries = 1 << 20;

    /// <summary>
    /// The durations of the monotonic alignment (<see cref="MonotonicDurations(Tensor{T})"/>) of token means
    /// <c>[tokens, ≥ C]</c> against frames <c>[frames, C]</c>, scored by <see cref="AlignmentScores"/>. The scores and the
    /// search both stay in double, so a narrow T neither overflows a distance nor rounds a poor score to −∞.
    /// </summary>
    protected int[] AlignmentDurations(Tensor<T> means, Tensor<T> frames) =>
        TtsModelBase<double>.MonotonicDurations(Engine, AlignmentScores(Engine, means, frames));

    /// <summary>
    /// The Glow-TTS search scores <c>−½ ‖y_j − μ_i‖²</c> <c>[tokens, frames]</c> of token means <c>[tokens, ≥ C]</c>
    /// against frames <c>[frames, C]</c> (the first C channels of the means), in double and off the gradient tape.
    /// </summary>
    /// <remarks>
    /// The squared distances are summed and scaled by −½ in double: in Half, 80 channels of 30 against a zero mean sum to
    /// 72,000, past Half's 65,504, although the score −36,000 is representable. The means are compared with the frames a
    /// block of tokens at a time: tiling every token against every frame at once holds tokens × frames × C values
    /// (640 MB of float for [500, 2000, 80]); a block holds at most <see cref="AlignmentBlockEntries"/> of them, or one
    /// token's frames × C.
    /// </remarks>
    internal static Tensor<double> AlignmentScores(AiDotNet.Tensors.Engines.IEngine engine, Tensor<T> means, Tensor<T> frames)
    {
        Guard.NotNull(engine);
        Guard.NotNull(means);
        Guard.NotNull(frames);
        int tokens = means.Shape[0], count = frames.Shape[0], channels = frames.Shape[1];
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>())
        {
            var mu = engine.TensorSlice(means, new[] { 0, 0 }, new[] { tokens, channels }).Cast<double>();
            var y = engine.Reshape(frames.Cast<double>(), new[] { 1, count, channels });
            int blockTokens = Math.Max(1, AlignmentBlockEntries / Math.Max(1, count * channels));
            var blocks = new List<Tensor<double>>();
            for (int start = 0; start < tokens; start += blockTokens)
            {
                int rows = Math.Min(blockTokens, tokens - start);
                // [rows, frames, C] pairwise differences, squared and summed over the channels.
                var blockMeans = engine.Reshape(engine.TensorSlice(mu, new[] { start, 0 }, new[] { rows, channels }), new[] { rows, 1, channels });
                var difference = engine.TensorSubtract(engine.TensorTile(y, new[] { rows, 1, 1 }), engine.TensorTile(blockMeans, new[] { 1, count, 1 }));
                var squared = engine.ReduceSum(engine.TensorSquare(difference), new[] { 2 }, keepDims: false);
                blocks.Add(engine.TensorMultiplyScalar(squared, -0.5));
            }
            return blocks.Count == 1 ? blocks[0] : engine.TensorConcatenate(blocks.ToArray(), 0);
        }
    }

    /// <summary>
    /// Monotonic alignment search (Glow-TTS, Kim et al. 2020, Alg. 1): the durations of the monotonic, surjective
    /// alignment of <c>[tokens, frames]</c> scores with the highest total. Q[i, j] = s[i, j] + max(Q[i, j−1], Q[i−1, j−1])
    /// one frame at a time with engine ops, a tie staying on the same token; then the path is traced back from the last
    /// token at the last frame.
    /// </summary>
    protected int[] MonotonicDurations(Tensor<T> scores) => MonotonicDurations(Engine, scores);

    /// <summary>
    /// The alignment of <see cref="MonotonicDurations(Tensor{T})"/> as a <c>[tokens, frames]</c> path: 1 where a frame
    /// is assigned to a token, 0 elsewhere. A token's duration is its row sum, and <c>pathᵀ · hidden</c> expands
    /// <c>[tokens, channels]</c> to <c>[frames, channels]</c> as <see cref="LengthRegulator.Expand{T}"/> does.
    /// </summary>
    /// <remarks>
    /// The search reads the scores on the host, and the durations it returns would otherwise fix the graph's shape, so
    /// a compiled training plan could not capture it. Here the path's shape depends only on the scores' shape. Under a
    /// trace it is recorded as one node that reruns the search on every replay with that step's scores (as VITS's
    /// alignment does), so the plan stays replayable. No gradient flows through the search.
    /// </remarks>
    protected Tensor<T> MonotonicAlignmentPath(Tensor<T> scores) => MonotonicAlignmentPath(Engine, scores);

    internal static Tensor<T> MonotonicAlignmentPath(AiDotNet.Tensors.Engines.IEngine engine, Tensor<T> scores)
    {
        Guard.NotNull(engine);
        Guard.NotNull(scores);
        if (scores.Rank != 2) throw new ArgumentException("Expected [tokens, frames] scores.", nameof(scores));
        int tokens = scores.Shape[0], frames = scores.Shape[1];
        var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Current;
        if (scope is null)
        {
            var path = new Tensor<T>(new[] { tokens, frames });
            FillAlignmentPath(engine, scores, path);
            return path;
        }
        var inputs = new[] { scores };
        return scope.RecordVariadic(
            AiDotNet.Tensors.Engines.Compilation.LazyNodeType.Custom, "TtsMonotonicAlignmentPath",
            inputs, new[] { tokens, frames },
            (replayEngine, output) =>
            {
                var value = new Tensor<T>(output._shape);
                FillAlignmentPath(replayEngine, inputs[0], value);
                AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(replayEngine, value, output);
            },
            static (_, _, _, _, _, _) => { }, Array.Empty<object>());
    }

    private static void FillAlignmentPath(AiDotNet.Tensors.Engines.IEngine engine, Tensor<T> scores, Tensor<T> path)
    {
        int frames = scores.Shape[1];
        var durations = MonotonicDurations(engine, scores);
        var values = path.AsWritableSpan();
        values.Clear();
        T one = MathHelper.GetNumericOperations<T>().One;
        int frame = 0;
        for (int token = 0; token < durations.Length; token++)
        {
            values.Slice(token * frames + frame, durations[token]).Fill(one);
            frame += durations[token];
        }
    }

    /// <summary>The search of <see cref="MonotonicDurations(Tensor{T})"/> on <paramref name="engine"/>.</summary>
    /// <remarks>
    /// Off the gradient tape: the result is a host <c>int[]</c>. A T other than double is searched in double. The
    /// per-frame renormalization below bounds the totals after each frame, but not the addition that forms them: in Half,
    /// a frontier of [−60,000, 0] plus a frame score of −60,000 is −∞ on token 0 before the renormalization, and the
    /// trace-back then takes a worse path.
    /// </remarks>
    internal static int[] MonotonicDurations(AiDotNet.Tensors.Engines.IEngine engine, Tensor<T> scores)
    {
        Guard.NotNull(engine);
        Guard.NotNull(scores);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        if (typeof(T) != typeof(double))
            return TtsModelBase<double>.MonotonicDurations(engine, scores.Cast<double>());
        var ops = MathHelper.GetNumericOperations<T>();
        if (scores.Rank != 2) throw new ArgumentException("Expected [tokens, frames] scores.", nameof(scores));
        int tokens = scores.Shape[0], frames = scores.Shape[1];
        if (tokens == 0 || frames < tokens)
            throw new ArgumentException($"A monotonic alignment of {tokens} tokens needs at least that many frames; got {frames}.", nameof(scores));

        // The band of cells reachable from (0, 0) that can still reach (tokens − 1, frames − 1), frame-major.
        var bandBits = new int[frames * tokens];
        for (int frame = 0; frame < frames; frame++)
            for (int token = Math.Max(0, tokens - frames + frame); token <= Math.Min(tokens - 1, frame); token++)
                bandBits[frame * tokens + token] = 1;
        var band = TtsIdTensors.From<T>(bandBits, new[] { frames, tokens });
        var byFrame = engine.TensorTranspose(scores);                                                   // [frames, tokens]
        // x − x is NaN exactly where x is NaN or infinite; only the band's scores are read.
        var nonFinite = engine.TensorWhere(band, engine.TensorSubtract(byFrame, byFrame), Tensor<T>.CreateDefault(new[] { frames, tokens }, ops.Zero));
        if (ops.IsNaN(engine.TensorSum(nonFinite)))
            throw new ArgumentException("Alignment scores must be finite.", nameof(scores));

        T negativeInfinity = ops.FromDouble(double.NegativeInfinity);
        var unreachable = Tensor<T>.CreateDefault(new[] { tokens }, negativeInfinity);
        var firstPredecessor = Tensor<T>.CreateDefault(new[] { 1 }, negativeInfinity);
        var start = engine.TensorWhere(engine.TensorEquals(engine.TensorArange<T>(0, tokens), ops.Zero),
            Tensor<T>.CreateDefault(new[] { tokens }, ops.Zero), unreachable);                     // [0, −∞, …]
        var previous = unreachable;
        var moves = new Tensor<T>[frames];
        for (int frame = 0; frame < frames; frame++)
        {
            var step = tokens == 1
                ? firstPredecessor
                : engine.TensorConcatenate(new[] { firstPredecessor, engine.TensorSlice(previous, new[] { 0 }, new[] { tokens - 1 }) }, 0);
            var advance = engine.TensorGreaterThan(step, previous);
            var best = frame == 0 ? start : engine.TensorWhere(advance, step, previous);
            var inBand = engine.Reshape(engine.TensorSlice(band, new[] { frame, 0 }, new[] { 1, tokens }), new[] { tokens });
            var score = engine.Reshape(engine.TensorSlice(byFrame, new[] { frame, 0 }, new[] { 1, tokens }), new[] { tokens });
            previous = engine.TensorWhere(inBand, engine.TensorAdd(score, best), unreachable);
            // Every path passes one cell per frame, so subtracting the frame's best total from each of its cells keeps
            // every comparison and keeps the running totals bounded: summed over the frames they overflow a narrow T
            // (Half's 65,504) and turn every comparison into −∞ against −∞. The band is never empty, so the best is finite.
            previous = engine.TensorSubtractScalar(previous, engine.TensorMaxValue(previous));
            moves[frame] = engine.TensorMultiply(advance, inBand);
        }

        var advances = engine.TensorStack(moves, 0).Cast<int>().ToArray();                              // [frames, tokens]
        var durations = new int[tokens];
        int activeToken = tokens - 1;
        for (int frame = frames - 1; frame >= 0; frame--)
        {
            durations[activeToken]++;
            if (advances[frame * tokens + activeToken] != 0) activeToken--;
        }
        if (activeToken != 0 || durations.Any(d => d <= 0))
            throw new InvalidOperationException("Monotonic alignment failed to cover every token.");
        return durations;
    }

    /// <summary>
    /// L2-normalizes a tensor.
    /// </summary>
    /// <param name="tensor">Tensor to normalize.</param>
    /// <returns>Unit-normalized tensor.</returns>
    protected Tensor<T> L2Normalize(Tensor<T> tensor)
    {
        if (tensor.Length == 0)
            return tensor;
        // Scale by the largest magnitude first so the sum of squares cannot overflow a narrow T:
        // x / ||x|| = (x / m) / ||x / m||.
        var allAxes = Enumerable.Range(0, tensor.Rank).ToArray();
        var abs = Engine.TensorAbs(tensor);
        var peak = Engine.ReduceMax(abs, allAxes, keepDims: true);
        var safePeak = Engine.TensorMax(peak, NumOps.FromDouble(1e-30));
        var scaled = Engine.TensorDivide(tensor, safePeak);
        var scaledNorm = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(scaled), allAxes, keepDims: true));
        var scaledThreshold = Engine.TensorDivide(
            new Tensor<T>(new[] { NumOps.FromDouble(1e-8) }, safePeak._shape),
            safePeak);
        var safeScaledNorm = Engine.TensorBroadcastTo(Engine.TensorMax(scaledNorm, scaledThreshold), tensor._shape);
        var aboveThreshold = Engine.TensorBroadcastTo(Engine.TensorGreaterThan(scaledNorm, scaledThreshold), tensor._shape);
        var normalized = Engine.TensorDivide(scaled, safeScaledNorm);
        return Engine.TensorWhere(aboveThreshold, normalized, tensor);
    }

    /// <summary>
    /// Gets the default loss function for this model.
    /// </summary>
    public override ILossFunction<T> DefaultLossFunction => LossFunction;

    /// <summary>
    /// Disposes of resources used by this model.
    /// </summary>
    /// <param name="disposing">True if disposing managed resources.</param>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxEncoder?.Dispose();
            OnnxDecoder?.Dispose();
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }
}

/// <summary>Options that remember that their model comes from a file of a release that trained on another mel spectrogram.</summary>
internal interface IMelHistory : AiDotNet.Models.IPendingOptionsMigration
{
    /// <summary>Whether the loaded weights belong to the older mel spectrogram.</summary>
    bool TrainedOnOlderMel { get; }
}

internal static class MelHistory
{
    /// <summary>What a file names when its weights still belong to the older mel spectrogram, so that saving it again keeps the notice.</summary>
    internal const string OlderNote = "TrainedOnOlderMel";
}
