using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.SpeechRecognition;

/// <summary>
/// Wav2Vec2 self-supervised speech recognition model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Wav2Vec2 is a self-supervised learning model for speech recognition developed by Meta AI.
/// It learns representations from raw audio through contrastive learning, then can be
/// fine-tuned for speech recognition tasks.
/// </para>
/// <para><b>For Beginners:</b> Wav2Vec2 works differently from traditional speech recognition:
///
/// 1. It processes raw audio directly (no mel spectrograms needed)
/// 2. It learns speech patterns from unlabeled audio data
/// 3. It can be fine-tuned with small amounts of labeled data
///
/// Architecture:
/// - Convolutional feature encoder: Processes raw audio into features
/// - Transformer encoder: Captures long-range dependencies in speech
/// - CTC head: Aligns speech to text (Connectionist Temporal Classification)
///
/// Two ways to use this class:
/// 1. ONNX Mode: Load pretrained Wav2Vec2 models for fast inference
/// 2. Native Mode: Train your own speech recognition model from scratch
///
/// ONNX Mode Example:
/// <code>
/// var wav2vec2 = new Wav2Vec2Model&lt;float&gt;(
///     architecture,
///     modelPath: "path/to/wav2vec2.onnx");
/// var result = wav2vec2.Transcribe(audioTensor);
/// // Result is available in the returned value
/// </code>
///
/// Training Mode Example:
/// <code>
/// var wav2vec2 = new Wav2Vec2Model&lt;float&gt;(architecture);
/// for (int epoch = 0; epoch &lt; 100; epoch++)
/// {
///     foreach (var (audio, tokens) in trainingData)
///     {
///         wav2vec2.Train(audio, tokens);
///     }
/// }
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.SpeechRecognition)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", "https://arxiv.org/abs/2006.11477", Year = 2020, Authors = "Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, Michael Auli")]
[TaskVariantOf(typeof(AiDotNet.Audio.Foundations.Wav2Vec2<>), "The pre-trained network fine-tuned for speech recognition: a CTC head on the encoder, trained on transcripts.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-8,
                Schedule = LearningRateSchedulerType.TriStage, WarmupFraction = 0.1, HoldFraction = 0.4, MinLearningRate = 5e-6,
                Phase = TrainingPhase.FineTuning, MaxGradientNorm = 0,
                Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning): Adam (0.9, 0.98), eps 1e-8, lr 1e-4, "
                       + "tri-stage phases 0.1/0.4/0.5 down to 0.05 of the peak; Baevski et al. 2020, Sec. 4.3 describes the same schedule.")]
public partial class Wav2Vec2Model<T> : AudioNeuralNetworkBase<T>, ISpeechRecognizer<T>
{
    private readonly Wav2Vec2ModelOptions _options;

    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX models (false).
    /// </summary>
    private bool _useNativeMode;

    #endregion

    #region Native Mode Fields

    // The shared wav2vec 2.0 network and the CTC head (transformers Wav2Vec2ForCTC: dropout, then lm_head).
    private Audio.Foundations.Wav2Vec2Network<T>? _network;

    /// <inheritdoc />
    /// <remarks>True when the encoder's LayerDrop is positive: a skipped layer is not stepped that step.</remarks>
    private protected override bool TrainingForwardSkipsLayersPerStep => _network is not null && _network.Configuration.LayerDrop > 0;
    private DenseLayer<T>? _ctcHead;
    private readonly Random _random;

    #endregion

    #region Shared Fields

    /// <summary>
    /// Optimizer for training (unused in ONNX mode).
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    /// <summary>
    /// Loss function for training.
    /// </summary>
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Vocabulary size for CTC output (non-readonly for deserialization support).
    /// </summary>
    private int _vocabSize;

    /// <summary>
    /// Vocabulary mapping for CTC decoding (non-readonly for deserialization support).
    /// </summary>
    private string[] _vocabulary;

    /// <summary>
    /// Disposed flag.
    /// </summary>
    private bool _disposed;

    #endregion

    #region ISpeechRecognizer Properties

    /// <summary>
    /// Gets the list of languages supported by this model.
    /// </summary>
    public IReadOnlyList<string> SupportedLanguages { get; }

    /// <summary>
    /// Gets whether this model supports real-time streaming transcription.
    /// </summary>
    public bool SupportsStreaming => false;

    /// <summary>
    /// Gets whether this model can identify timestamps for each word.
    /// </summary>
    public bool SupportsWordTimestamps => true;

    #endregion

    #region Public Properties

    /// <summary>
    /// Gets whether the model is ready for inference.
    /// </summary>
    public bool IsReady => _useNativeMode || OnnxModel?.IsLoaded == true;

    /// <summary>
    /// Gets the target language for transcription.
    /// </summary>
    public string? Language => _options.Language;

    /// <summary>
    /// Gets the maximum audio length in seconds.
    /// </summary>
    public int MaxAudioLengthSeconds => _options.MaxAudioLengthSeconds;

    /// <inheritdoc />
    /// <remarks>fairseq's fine-tuning does not clip gradients (<c>clip_norm</c> 0). An optimizer given to the constructor
    /// can still clip.</remarks>
    public override double MaxGradNormValue => 0.0;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Wav2Vec2 network using a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="modelPath">Path to the ONNX model file.</param>
    /// <param name="language">Target language code (e.g., "en", "es"). Default is "en".</param>
    /// <param name="sampleRate">Audio sample rate in Hz. Wav2Vec2 expects 16000.</param>
    /// <param name="maxAudioLengthSeconds">Maximum audio length to process. Default is 30 seconds.</param>
    /// <param name="vocabulary">CTC vocabulary for decoding. If null, uses default English alphabet.</param>
    /// <param name="onnxOptions">ONNX runtime options.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor when you have a pretrained Wav2Vec2 ONNX model.
    ///
    /// You can get ONNX models from:
    /// - HuggingFace: facebook/wav2vec2-base-960h, etc.
    /// - Convert from PyTorch using ONNX export tools
    ///
    /// Example:
    /// <code>
    /// var wav2vec2 = new Wav2Vec2Model&lt;float&gt;(
    ///     architecture,
    ///     modelPath: "wav2vec2-base.onnx",
    ///     language: "en");
    /// </code>
    /// </para>
    /// </remarks>
    public Wav2Vec2Model(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        Wav2Vec2ModelOptions? options = null,
        string[]? vocabulary = null,
        OnnxModelOptions? onnxOptions = null)
        : base(architecture: architecture)
    {
        _options = options ?? new Wav2Vec2ModelOptions();
        _options.Validate();
        Options = _options;
        if (architecture is null)
            throw new ArgumentNullException(nameof(architecture));
        if (modelPath is null)
            throw new ArgumentNullException(nameof(modelPath));

        _useNativeMode = false;
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);

        // Set audio properties
        SampleRate = _options.SampleRate;
        NumMels = 0; // Wav2Vec2 doesn't use mel spectrograms

        // Initialize vocabulary
        _vocabulary = vocabulary ?? GetDefaultVocabulary();
        _vocabSize = _vocabulary.Length;

        // Load ONNX model
        var onnxOpts = onnxOptions ?? new OnnxModelOptions();
        OnnxModel = new OnnxModel<T>(modelPath, onnxOpts);

        // Initialize supported languages
        SupportedLanguages = new[] { _options.Language ?? "en" };

        // Wav2Vec2 + CTC is the standard ASR training stack (Baevski et al.
        // 2020 §3.2): CTC handles the variable-length output-vs-input
        // alignment that plain cross-entropy cannot. CE-with-logits would
        // be silently wrong here — it forces a fixed-length 1:1 alignment
        // and the loss is computed per-frame, which is not the ASR
        // objective. PR #1404 review (CodeRabbit).
        _lossFunction = new CTCLoss<T>(numClasses: _vocabSize, blankIndex: 0);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a Wav2Vec2 network for training from scratch using native layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="language">Target language code (e.g., "en", "es"). Default is "en".</param>
    /// <param name="sampleRate">Audio sample rate in Hz. Default is 16000.</param>
    /// <param name="maxAudioLengthSeconds">Maximum audio length to process. Default is 30 seconds.</param>
    /// <param name="hiddenDim">Hidden dimension for transformer. Default is 768.</param>
    /// <param name="numTransformerLayers">Number of transformer layers. Default is 12.</param>
    /// <param name="numHeads">Number of attention heads. Default is 12.</param>
    /// <param name="ffDim">Feed-forward dimension. Default is 3072.</param>
    /// <param name="vocabulary">CTC vocabulary for decoding. If null, uses default English alphabet.</param>
    /// <param name="optimizer">Optimizer for training. If null, uses Adam with default settings.</param>
    /// <param name="lossFunction">Loss function for training. If null, uses CTC loss.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to train a speech recognition model from scratch.
    ///
    /// Training Wav2Vec2 typically involves:
    /// 1. Pre-training on unlabeled audio (self-supervised)
    /// 2. Fine-tuning on labeled transcription data
    ///
    /// Example:
    /// <code>
    /// var wav2vec2 = new Wav2Vec2Model&lt;float&gt;(
    ///     architecture,
    ///     new Wav2Vec2ModelOptions { Language = "en", HiddenDim = 768, NumTransformerLayers = 12 });
    ///
    /// // Training loop
    /// for (int epoch = 0; epoch &lt; numEpochs; epoch++)
    /// {
    ///     foreach (var (audio, tokens) in trainingData)
    ///     {
    ///         wav2vec2.Train(audio, tokens);
    ///     }
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public Wav2Vec2Model(
        NeuralNetworkArchitecture<T> architecture,
        Wav2Vec2ModelOptions? options = null,
        string[]? vocabulary = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture)
    {
        _options = options ?? new Wav2Vec2ModelOptions();
        _options.Validate();
        Options = _options;
        if (architecture is null)
            throw new ArgumentNullException(nameof(architecture));

        _useNativeMode = true;
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);

        // Set audio properties
        SampleRate = _options.SampleRate;
        NumMels = 0; // Wav2Vec2 doesn't use mel spectrograms

        // Initialize vocabulary
        _vocabulary = vocabulary ?? GetDefaultVocabulary();
        _vocabSize = _vocabulary.Length;

        // Initialize supported languages
        SupportedLanguages = new[] { _options.Language ?? "en" };

        // Initialize training components — CTC for ASR (see ONNX ctor for
        // rationale). Wav2Vec2's variable-length frame-vs-character alignment
        // can't be expressed by plain cross-entropy.
        _optimizer = optimizer ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, phase: TrainingPhase.FineTuning,
            learningRateOverride: _options.LearningRate,
            // The recipe's floor is a share of the peak, so it follows the option.
            learningRateSchedulerOverride: TriStageScheduler.FromFractions(_options.LearningRate,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>().MaxIterations, 0.1, 0.4, 0.05 * _options.LearningRate));
        _lossFunction = lossFunction ?? new CTCLoss<T>(numClasses: _vocabSize, blankIndex: 0);

        InitializeNativeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes layers for ONNX inference mode.
    /// </summary>
    protected override void InitializeLayers()
    {
        // ONNX mode - layers are handled by ONNX runtime
    }

    /// <summary>
    /// Initializes native mode layers for training from scratch.
    /// </summary>
    private void InitializeNativeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
            throw new ArgumentException("Wav2Vec2Model builds the wav2vec 2.0 network; custom layers in the architecture are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new Audio.Foundations.Wav2Vec2Network<T>(Engine, layers, _options.ToConfiguration());
        _ctcHead = new DenseLayer<T>(_vocabSize, (IActivationFunction<T>)new ActivationFunctions.IdentityActivation<T>());
        layers.Add(_ctcHead);
        var seed = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        _network.InitializeLikeReference(seed);
        // Wav2Vec2ForCTC's lm_head: N(0, 0.02) weights, zero biases.
        var head = new double[_vocabSize * _options.HiddenDim];
        for (int i = 0; i < head.Length; i++)
            head[i] = 0.02 * Math.Sqrt(-2.0 * Math.Log(1.0 - seed.NextDouble())) * Math.Cos(2.0 * Math.PI * seed.NextDouble());
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, _ctcHead, _options.HiddenDim, _vocabSize, head, new double[_vocabSize]);
        Layers.Clear();
        Layers.AddRange(layers);
    }

    /// <summary>Loads a transformers <c>Wav2Vec2ForCTC</c> state dict (<c>wav2vec2.*</c> and <c>lm_head.*</c>).</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read));

    /// <summary>Loads a transformers <c>Wav2Vec2ForCTC</c> state dict straight from <paramref name="source"/>.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        if (_network is null || _ctcHead is null) throw new InvalidOperationException("Weights load into the native network.");
        _network.LoadTorchWeights(source.WithPrefix("wav2vec2."));
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, _ctcHead, _options.HiddenDim, _vocabSize, source, "lm_head.weight", "lm_head.bias");
    }

    // The released checkpoints' symbols in the order of their CTC head (facebook/wav2vec2-base-960h's vocab.json): the
    // blank first, "|" between words, then the letters by frequency.
    private static string[] GetDefaultVocabulary() => new[]
    {
        "<pad>", "<s>", "</s>", "<unk>", "|", "E", "T", "A", "O", "N", "I", "H", "S", "R", "D", "L",
        "U", "M", "W", "C", "F", "G", "Y", "P", "B", "V", "K", "'", "X", "J", "Q", "Z",
    };

    #endregion

    #region ISpeechRecognizer Implementation

    /// <summary>
    /// Transcribes audio to text.
    /// </summary>
    /// <remarks>
    /// Greedy CTC decoding, as transformers' <c>Wav2Vec2CTCTokenizer</c> does it. A recording longer than
    /// <see cref="Wav2Vec2ModelOptions.MaxAudioLengthSeconds"/> is read in windows of that length that overlap by a sixth
    /// at each side, whose outer sixths are dropped, as transformers' speech recognition pipeline does. The confidence is
    /// the geometric mean of the chosen symbols' probabilities over the frames, and with timestamps every word is a
    /// segment.
    /// </remarks>
    public TranscriptionResult<T> Transcribe(Tensor<T> audio, string? language = null, bool? includeTimestamps = null)
    {
        ThrowIfDisposed();
        var logits = WindowedLogits(Resample(Engine.Reshape(audio, new[] { audio.Length })));
        var (text, confidence, words) = Decode(logits);
        return new TranscriptionResult<T>
        {
            Text = text,
            Language = language ?? _options.Language ?? "en",
            Confidence = NumOps.FromDouble(confidence),
            DurationSeconds = (double)audio.Length / SampleRate,
            Segments = ResolveReturnTimestamps(includeTimestamps) ? words : Array.Empty<TranscriptionSegment<T>>()
        };
    }

    /// <summary>
    /// Transcribes audio to text asynchronously.
    /// </summary>
    public Task<TranscriptionResult<T>> TranscribeAsync(
        Tensor<T> audio,
        string? language = null,
        bool? includeTimestamps = null,
        CancellationToken cancellationToken = default)
    {
        return Task.Run(() => Transcribe(audio, language, includeTimestamps), cancellationToken);
    }

    /// <summary>
    /// Detects the language spoken in the audio.
    /// </summary>
    public string DetectLanguage(Tensor<T> audio)
    {
        // Wav2Vec2 is typically monolingual, return the configured language
        return _options.Language ?? "en";
    }

    /// <summary>
    /// Gets language detection probabilities for the audio.
    /// </summary>
    public IReadOnlyDictionary<string, T> DetectLanguageProbabilities(Tensor<T> audio)
    {
        // Wav2Vec2 is typically monolingual
        var result = new Dictionary<string, T>
        {
            [_options.Language ?? "en"] = NumOps.FromDouble(1.0)
        };
        return result;
    }

    /// <summary>
    /// Starts a streaming transcription session.
    /// </summary>
    public IStreamingTranscriptionSession<T> StartStreamingSession(string? language = null)
    {
        throw new NotSupportedException("Wav2Vec2Model does not support streaming transcription.");
    }

    #endregion

    #region AudioNeuralNetworkBase Implementation

    /// <summary>
    /// Preprocesses raw audio for model input.
    /// </summary>
    /// <remarks>
    /// The network reads the waveform at 16 kHz. As in fairseq, the layer-norm (LV60) form reads every utterance at zero
    /// mean and unit variance; the BASE form reads it as it is, since its first group norm removes both.
    /// </remarks>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        var waveform = rawAudio.Rank == 1 ? rawAudio
            : rawAudio.Shape[0] == 1 ? Engine.Reshape(rawAudio, new[] { rawAudio.Length })
            : Engine.Reshape(rawAudio, new[] { rawAudio.Shape[0], rawAudio.Length / rawAudio.Shape[0] });
        return Normalize(Resample(waveform));
    }

    private const int NetworkSampleRate = 16000;

    // librosa's soxr_hq resampling to the network's 16 kHz, row by row.
    private Tensor<T> Resample(Tensor<T> waveform)
    {
        if (SampleRate == NetworkSampleRate) return waveform;
        int rows = waveform.Rank == 1 ? 1 : waveform.Shape[0], length = waveform.Length / rows;
        var resampled = Enumerable.Range(0, rows).Select(r => Resampling.SoxrResampler.LibrosaResample(
            ExtractHostAudioSamples(waveform, r * length, length), SampleRate, NetworkSampleRate)).ToArray();
        return new Tensor<double>(resampled.SelectMany(row => row).ToArray(),
            waveform.Rank == 1 ? new[] { resampled[0].Length } : new[] { rows, resampled[0].Length }).Cast<T>();
    }

    // Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm: (x - mean) / sqrt(variance + 1e-7) per utterance.
    private Tensor<T> Normalize(Tensor<T> waveform)
    {
        if (!_options.StableLayerNorm) return waveform;
        int axis = waveform.Rank - 1;
        var centered = Engine.TensorSubtract(waveform, Engine.ReduceMean(waveform, new[] { axis }, keepDims: true));
        var variance = Engine.ReduceMean(Engine.TensorMultiply(centered, centered), new[] { axis }, keepDims: true);
        return Engine.TensorDivide(centered, Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(1e-7))));
    }

    // One frame's step in samples: the product of the feature encoder's strides.
    private int FrameStep => _network?.Configuration.ConvStrides.Aggregate(1, (product, stride) => product * stride) ?? 320;

    // The logits [frames, vocabulary] of one 16 kHz recording, window by window (transformers' chunk_iter and
    // rescale_stride, with a stride of a sixth of the window at each side).
    internal Tensor<T> WindowedLogits(Tensor<T> waveform)
    {
        int step = FrameStep, length = waveform.Length;
        int window = (int)Math.Round((double)_options.MaxAudioLengthSeconds * NetworkSampleRate / step) * step;
        if (length <= window) return Frames(waveform);
        int stride = (int)Math.Round(_options.MaxAudioLengthSeconds / 6.0 * NetworkSampleRate / step) * step;
        var kept = new List<Tensor<T>>();
        for (int start = 0; ; start += window - (2 * stride))
        {
            bool last = start + window >= length;
            int samples = Math.Min(window, length - start), left = start == 0 ? 0 : stride, right = last ? 0 : stride;
            if (samples > left)
            {
                var logits = Frames(Engine.TensorSlice(waveform, new[] { start }, new[] { samples }));
                int frames = (int)Math.Round((double)samples / step);
                int from = (int)Math.Round((double)left / samples * frames);
                int to = Math.Min(logits.Shape[0], frames - (int)Math.Round((double)right / samples * frames));
                if (to > from) kept.Add(Engine.TensorSlice(logits, new[] { from, 0 }, new[] { to - from, logits.Shape[1] }));
            }

            if (last) break;
        }

        return kept.Count == 1 ? kept[0] : Engine.TensorConcatenate(kept.ToArray(), 0);
    }

    private Tensor<T> Frames(Tensor<T> waveform)
    {
        var prepared = Normalize(waveform);
        var logits = _useNativeMode ? RunModel(prepared) : RunOnnxInference(Engine.Reshape(prepared, new[] { 1, prepared.Length }));
        return logits.Rank == 2 ? logits : Engine.Reshape(logits, new[] { logits.Length / logits.Shape[^1], logits.Shape[^1] });
    }

    /// <summary>
    /// Postprocesses model output.
    /// </summary>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        return modelOutput;
    }

    /// <summary>
    /// Makes a prediction using the model.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var preprocessed = PreprocessAudio(input);

        if (!_useNativeMode)
        {
            return RunOnnxInference(preprocessed.Rank == 1 ? Engine.Reshape(preprocessed, new[] { 1, preprocessed.Length }) : preprocessed);
        }
        else
        {
            return RunModel(preprocessed);
        }
    }

    /// <summary>
    /// Runs the native wav2vec 2.0 forward on a 1-D waveform: Conv1D feature encoder ->
    /// transpose -> feature projection -> transformer -> CTC head. Used by BOTH inference
    /// (<see cref="PredictCore"/> / <see cref="Transcribe"/>) and training
    /// (<see cref="ForwardForTraining"/>) so the two agree, and every op records the autodiff tape.
    /// </summary>
    /// <remarks>
    /// A plain linear layer-walk cannot express this network: the conv encoder emits [B, C, T']
    /// (channels-major) but the transformer attends over frames [B, T', C], so a transpose is
    /// required between them — done here with <c>Engine.TensorPermute</c> (the same pattern SileroVad
    /// uses). The conv encoder also preserves the temporal sequence, which the earlier DenseLayer
    /// stack destroyed (collapsing every input to one vector -> input-independent output).
    /// </remarks>
    // Minimum waveform length fed to the Conv1D encoder. The 7 paper strides downsample by 320x, so a
    // clip shorter than this collapses to zero frames ("Invalid output dimensions (1x0)"). Short inputs
    // (e.g. minimal-input invariants) are zero-padded up to this length before the encoder.
    // CTC logits: [frames, vocab] for a waveform [samples], [batch, frames, vocab] for [batch, samples]. A waveform
    // shorter than the feature encoder's receptive field is zero-padded to it.
    private Tensor<T> RunModel(Tensor<T> waveform, bool training = false)
    {
        if (_network is null || _ctcHead is null) throw new InvalidOperationException("The native network is not initialized.");
        int field = ReceptiveField();
        if (waveform.Shape[^1] < field)
        {
            // Right-pad every row with zeros up to the receptive field.
            int length = waveform.Shape[^1];
            var zeros = new Tensor<T>(waveform.Rank == 1 ? new[] { field - length } : new[] { waveform.Shape[0], field - length });
            waveform = Engine.TensorConcatenate(new[] { waveform, zeros }, waveform.Rank - 1);
        }
        var output = _network.Forward(waveform, training, _random, freezeFeatureEncoder: training && _options.FreezeFeatureEncoder);
        var hidden = output.Hidden;
        if (training && _options.FinalDropout > 0)
        {
            // A per-step draw, so a compiled training plan redraws it on every replay.
            hidden = Engine.TensorMultiply(hidden, AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(hidden._shape, _random, _options.FinalDropout));
        }
        int batch = hidden.Shape[0], frames = hidden.Shape[1];
        var logits = Engine.Reshape(_ctcHead.Forward(Engine.Reshape(hidden, new[] { batch * frames, hidden.Shape[2] })), new[] { batch, frames, _vocabSize });
        return waveform.Rank == 1 ? Engine.Reshape(logits, new[] { frames, _vocabSize }) : logits;
    }

    // The fewest samples that give one frame.
    private int ReceptiveField()
    {
        int field = 1;
        var c = _network!.Configuration;
        for (int i = c.ConvKernels.Length - 1; i >= 0; i--) field = (field - 1) * c.ConvStrides[i] + c.ConvKernels[i];
        return field;
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
        => RunModel(PreprocessAudio(input), training: true);

    /// <inheritdoc />
    /// <remarks>
    /// The CTC objective (Graves et al. 2006) of transformers' Wav2Vec2ForCTC: log-softmax over the vocabulary, then the
    /// CTC loss of each utterance's label ids (blank 0) over all of its frames, averaged over the batch (fairseq's
    /// <c>sentence_avg</c>). Negative ids are padding, as in transformers, so transcripts of different lengths share a
    /// batch, and an utterance with more labels than frames scores zero (<c>zero_infinity</c>). It applies when
    /// the target holds label ids, one row per utterance (<c>[batch, labels]</c> for <c>[batch, samples]</c>, or
    /// <c>[labels]</c> for one waveform); a per-frame target (<c>[..., frames, vocabulary]</c>) keeps the standard step
    /// with the model's loss function. The CTC loss was declared but never reached: the base Train scored the logits
    /// against the labels with mean squared error.
    /// </remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode || _network is null || target.Rank != input.Rank || target.Rank > 2) return false;
        int rows = target.Rank == 1 ? 1 : target.Shape[0];
        if (input.Rank == 2 && input.Shape[0] != rows)
            throw new ArgumentException($"The CTC targets have {rows} rows for {input.Shape[0]} waveforms.", nameof(target));
        int perRow = target.Length / rows;
        // Label ids are rounded in bulk, so a float code such as 1.9999999 reads as label 2.
        int[] ids = Engine.TensorRound(target).Cast<int>().ToArray();
        foreach (int label in ids)
            if (label == 0 || label >= _vocabSize)
                throw new ArgumentException($"CTC label {label} is the blank or outside the {_vocabSize}-symbol vocabulary.", nameof(target));
        var labels = Enumerable.Range(0, rows).Select(r => ids.Skip(r * perRow).Take(perRow).Where(id => id > 0).ToArray()).ToArray();
        TrainWithCustomLoss(input, logits =>
        {
            if (logits.Rank == 2) logits = Engine.Reshape(logits, new[] { 1, logits.Shape[0], logits.Shape[1] });
            int frames = logits.Shape[1];
            var timeMajor = Engine.TensorPermute(Engine.TensorLogSoftmax(logits, axis: -1), new[] { 1, 0, 2 });
            // An utterance without an alignment is scored on an empty transcript and then weighted zero.
            var scored = labels.Select(row => CTCLoss<T>.HasAlignment(row, row.Length, frames) ? row : Array.Empty<int>()).ToArray();
            var all = scored.SelectMany(row => row).ToArray();
            var perUtterance = Engine.TensorCTCLoss(timeMajor, new Tensor<int>(all, new[] { all.Length }),
                Enumerable.Repeat(frames, rows).ToArray(), scored.Select(row => row.Length).ToArray(), 0);
            if (scored.Where((row, r) => row.Length != labels[r].Length).Any())
                perUtterance = Engine.TensorMultiply(perUtterance, new Tensor<double>(
                    scored.Select((row, r) => row.Length == labels[r].Length ? 1.0 : 0.0).ToArray(), new[] { rows }).Cast<T>());
            return Engine.ReduceMean(perUtterance, new[] { 0 }, keepDims: false);
        }, _optimizer);
        return true;
    }

    /// <inheritdoc />
    /// <remarks>With <see cref="Wav2Vec2ModelOptions.FreezeFeatureEncoder"/> the convolutional feature encoder's
    /// parameters are frozen: fine-tuning does not train them (and the forward computes no gradient for them).</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (!_options.FreezeFeatureEncoder) return parameters;
        var frozenLayers = Layers.Where((layer, index) => ResolveLayerParameterRole(index,
            AiDotNet.Models.Parameters.ParameterSlotRole.Trainable) == AiDotNet.Models.Parameters.ParameterSlotRole.Frozen).ToList();
        var frozen = new HashSet<Tensor<T>>(AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(frozenLayers, -1),
            AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(parameter => !frozen.Contains(parameter)).ToList();
    }


    /// <inheritdoc/>
    protected override AiDotNet.Models.Parameters.ParameterSlotRole ResolveLayerParameterRole(int layerIndex, AiDotNet.Models.Parameters.ParameterSlotRole declared)
    {
        if (declared != AiDotNet.Models.Parameters.ParameterSlotRole.Trainable || !_options.FreezeFeatureEncoder || _network is null)
            return declared;
        var layer = Layers[layerIndex];
        return _network.ConvLayers.Any(c => ReferenceEquals(c.Conv, layer) || ReferenceEquals(c.Norm, layer))
            ? AiDotNet.Models.Parameters.ParameterSlotRole.Frozen
            : declared;
    }

    /// <inheritdoc />
    /// <remarks>The forward is not a fold of <c>Layers</c>; the activations are those the recognizer computes.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _useNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "Wav2Vec2",
            Description = "Wav2Vec2 self-supervised speech recognition model",
            FeatureCount = SampleRate * _options.MaxAudioLengthSeconds,
            Complexity = 3
        };
        metadata.AdditionalInfo["InputFormat"] = $"Raw audio ({SampleRate}Hz, {_options.MaxAudioLengthSeconds}s windows)";
        metadata.AdditionalInfo["OutputFormat"] = "Transcription";
        metadata.AdditionalInfo["Mode"] = _useNativeMode ? "Native" : "ONNX";
        metadata.AdditionalInfo["HiddenDim"] = _options.HiddenDim.ToString();
        metadata.AdditionalInfo["TransformerLayers"] = _options.NumTransformerLayers.ToString();
        return metadata;
    }

    /// <summary>
    /// Serializes network-specific data.
    /// </summary>


    /// <summary>
    /// Deserializes network-specific data.
    /// </summary>


    #endregion

    #region Private Methods

    /// <summary>
    /// The text, its confidence and its words. As in <c>Wav2Vec2CTCTokenizer</c>: runs of one symbol count once, blanks
    /// are dropped, "|" separates words, and special symbols such as <c>&lt;s&gt;</c> are not text. A word spans its first
    /// symbol's first frame to its last symbol's last frame.
    /// </summary>
    internal (string Text, double Confidence, IReadOnlyList<TranscriptionSegment<T>> Words) Decode(Tensor<T> logits)
    {
        int[] path = SpeechRecognitionEngineOps.FrameArgMax(logits);
        int width = logits.Shape[^1];
        double[] logProbabilities = Engine.TensorLogSoftmax(logits, axis: -1).Cast<double>().ToArray();
        double Confidence(int from, int to) => Math.Exp(Enumerable.Range(from, to - from).Average(f => logProbabilities[(f * width) + path[f]]));

        double secondsPerFrame = FrameStep / (double)NetworkSampleRate;
        var words = new List<TranscriptionSegment<T>>();
        var text = new System.Text.StringBuilder();
        var word = new System.Text.StringBuilder();
        int first = 0, end = 0;
        void EndWord()
        {
            if (word.Length == 0) return;
            words.Add(new TranscriptionSegment<T>
            {
                Text = word.ToString(),
                StartTime = first * secondsPerFrame,
                EndTime = end * secondsPerFrame,
                Confidence = NumOps.FromDouble(Confidence(first, end))
            });
            word.Clear();
        }

        for (int f = 0; f < path.Length;)
        {
            int start = f, token = path[f];
            while (f < path.Length && path[f] == token) f++;
            string symbol = _vocabulary[token];
            if (token == 0 || (symbol.Length > 1 && symbol[0] == '<' && symbol[^1] == '>')) continue;
            if (symbol is "|" or " ")
            {
                EndWord();
                text.Append(' ');
                continue;
            }

            if (word.Length == 0) first = start;
            word.Append(symbol);
            text.Append(symbol);
            end = f;
        }

        EndWord();
        return (text.ToString().Trim(), Confidence(0, path.Length), words);
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName);
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes the model and releases resources.
    /// </summary>
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;

        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}
