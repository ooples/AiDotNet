using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Algorithms;

namespace AiDotNet.Audio.Whisper;

/// <summary>
/// Whisper automatic speech recognition model for transcribing audio to text.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Whisper is a state-of-the-art speech recognition model by OpenAI that can:
/// <list type="bullet">
/// <item>Transcribe speech in 99+ languages</item>
/// <item>Translate non-English speech to English</item>
/// <item>Detect the spoken language automatically</item>
/// <item>Handle noisy audio and accents well</item>
/// </list>
/// </para>
/// <para><b>For Beginners:</b> Whisper converts spoken audio into text. It works by:
/// 1. Converting audio to a mel spectrogram (visual representation of sound)
/// 2. Processing through an encoder neural network
/// 3. Generating text tokens through a decoder neural network
///
/// Two ways to use this class:
/// 1. ONNX Mode: Load pretrained models for fast inference
/// 2. Native Mode: Train your own speech recognition model from scratch
///
/// ONNX Mode Example:
/// <code>
/// var whisper = new WhisperModel&lt;float&gt;(
///     architecture,
///     encoderPath: "path/to/encoder.onnx",
///     decoderPath: "path/to/decoder.onnx");
/// var result = whisper.Transcribe(audioTensor);
/// // Result is available in the returned value
/// </code>
///
/// Training Mode Example:
/// <code>
/// var whisper = new WhisperModel&lt;float&gt;(architecture);
/// for (int epoch = 0; epoch &lt; 100; epoch++)
/// {
///     foreach (var (audio, tokens) in trainingData)
///     {
///         whisper.Train(audio, tokens);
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
[ModelTask(ModelTask.Translation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Robust Speech Recognition via Large-Scale Weak Supervision", "https://arxiv.org/abs/2212.04356", Year = 2022, Authors = "Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, Ilya Sutskever")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-6, WeightDecay = 0.1,
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupSteps = 2048,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                MaxGradientNorm = 1.0, ReferenceBatchSize = 256,
                LearningRate = 1.5e-3, Variant = nameof(WhisperModelSize.Tiny),
                Source = "Radford et al. 2022, Table 17 (Appendix F): AdamW, beta1 0.9, beta2 0.98, eps 1e-6, weight decay 0.1, 2048 warmup updates, linear decay, max grad norm 1.0, batch size 256. Table 19: Tiny max learning rate 1.5e-3.")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-6, WeightDecay = 0.1,
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupSteps = 2048,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                MaxGradientNorm = 1.0, ReferenceBatchSize = 256,
                LearningRate = 1e-3, Variant = nameof(WhisperModelSize.Base),
                Source = "Radford et al. 2022, Table 17 (Appendix F): AdamW, beta1 0.9, beta2 0.98, eps 1e-6, weight decay 0.1, 2048 warmup updates, linear decay, max grad norm 1.0, batch size 256. Table 19: Base max learning rate 1e-3.")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-6, WeightDecay = 0.1,
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupSteps = 2048,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                MaxGradientNorm = 1.0, ReferenceBatchSize = 256,
                LearningRate = 5e-4, Variant = nameof(WhisperModelSize.Small),
                Source = "Radford et al. 2022, Table 17 (Appendix F): AdamW, beta1 0.9, beta2 0.98, eps 1e-6, weight decay 0.1, 2048 warmup updates, linear decay, max grad norm 1.0, batch size 256. Table 19: Small max learning rate 5e-4.")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-6, WeightDecay = 0.1,
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupSteps = 2048,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                MaxGradientNorm = 1.0, ReferenceBatchSize = 256,
                LearningRate = 2.5e-4, Variant = nameof(WhisperModelSize.Medium),
                Source = "Radford et al. 2022, Table 17 (Appendix F): AdamW, beta1 0.9, beta2 0.98, eps 1e-6, weight decay 0.1, 2048 warmup updates, linear decay, max grad norm 1.0, batch size 256. Table 19: Medium max learning rate 2.5e-4.")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-6, WeightDecay = 0.1,
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupSteps = 2048,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                MaxGradientNorm = 1.0, ReferenceBatchSize = 256,
                LearningRate = 1.75e-4, Variant = nameof(WhisperModelSize.Large),
                Source = "Radford et al. 2022, Table 17 (Appendix F): AdamW, beta1 0.9, beta2 0.98, eps 1e-6, weight decay 0.1, 2048 warmup updates, linear decay, max grad norm 1.0, batch size 256. Table 19: Large max learning rate 1.75e-4.")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-6, WeightDecay = 0.1,
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupSteps = 2048,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                MaxGradientNorm = 1.0, ReferenceBatchSize = 256,
                LearningRate = 2.0e-4, Variant = nameof(WhisperModelSize.LargeV2),
                Source = "Radford et al. 2022, Table 17 (Appendix F): AdamW, beta1 0.9, beta2 0.98, eps 1e-6, weight decay 0.1, 2048 warmup updates, linear decay, max grad norm 1.0, batch size 256. Table 19: LargeV2 max learning rate 2.0e-4.")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-6, WeightDecay = 0.1,
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupSteps = 2048,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                MaxGradientNorm = 1.0, ReferenceBatchSize = 256,
                Source = "Radford et al. 2022, Table 17 (Appendix F): AdamW, beta1 0.9, beta2 0.98, eps 1e-6, weight decay 0.1, 2048 warmup updates, linear decay, max grad norm 1.0, batch size 256. No learning rate is declared here because Table 19 states one per size and has no row for LargeV3, which post-dates the paper.")]
public partial class WhisperModel<T> : AudioNeuralNetworkBase<T>, ISpeechRecognizer<T>, IPaperOptimizerVariant, ITrainingObjectiveProvider<T>
{
    private readonly WhisperOptions _options;

    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX models (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    #region ONNX Mode Fields

    /// <summary>
    /// Path to the encoder ONNX model file.
    /// </summary>
    private readonly string? _encoderPath;

    /// <summary>
    /// Path to the decoder ONNX model file.
    /// </summary>
    private readonly string? _decoderPath;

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
    /// Model size variant.
    /// </summary>
    private readonly WhisperModelSize _modelSize;

    /// <summary>
    /// Target language for transcription (null for auto-detect).
    /// </summary>
    private readonly string? _language;

    /// <summary>
    /// Whether to translate to English.
    /// </summary>
    private readonly bool _translate;

    /// <summary>
    /// Maximum audio length in seconds.
    /// </summary>
    private readonly int _maxAudioLengthSeconds;

    /// <summary>
    /// Number of mel filterbank channels.
    /// </summary>
    private readonly int _numMels;

    /// <summary>
    /// Maximum number of tokens to generate.
    /// </summary>
    private readonly int _maxTokens;

    /// <summary>
    /// Index of the first decoder layer in <see cref="Layers"/>.
    /// </summary>
    /// <remarks>
    /// Named for what it is -- an INDEX, not a count. It was called <c>_encoderLayerCount</c>, and the
    /// two happen to coincide only because the encoder occupies a contiguous prefix. A later reader
    /// comparing it against <c>_numEncoderLayers</c> (a genuine count, and a different number) has an
    /// off-by-many waiting for them.
    /// </remarks>
    private int _decoderStartIndex;

    /// <summary>
    /// Beam size for beam search decoding.
    /// </summary>
    private readonly int _beamSize;

    /// <summary>The published transcription loop over this model's network, exported graphs or supplied layers.</summary>
    private WhisperRecognizer<T>? _recognizer;

    // The layers the native network runs, in the order of Layers; null for supplied layers or an ONNX graph.
    [AiDotNet.Attributes.Scratch]
    private IReadOnlyList<LayerBase<T>>? _networkLayers;

    private readonly Func<WhisperDimensions, WhisperDimensions>? _resize;

    internal WhisperRecognizer<T> Recognizer => _recognizer ?? throw new InvalidOperationException("The model is not initialized.");

    /// <summary>
    /// Temperature for sampling (0 = greedy).
    /// </summary>
    private readonly double _temperature;

    /// <summary>
    /// Model dimension (hidden size).
    /// </summary>
    private readonly int _modelDim;

    /// <summary>
    /// Number of encoder layers.
    /// </summary>
    private readonly int _numEncoderLayers;

    /// <summary>
    /// Number of decoder layers.
    /// </summary>
    private readonly int _numDecoderLayers;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private readonly int _numHeads;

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
    public bool SupportsWordTimestamps => _recognizer?.SupportsWordTimestamps == true;

    #endregion

    #region Public Properties

    /// <summary>
    /// Gets the model size variant.
    /// </summary>
    public WhisperModelSize ModelSize => _modelSize;

    /// <summary>The size this instance was built at, keying the paper recipe for it.</summary>
    /// <remarks>
    /// Whisper states one learning rate per size (Radford et al. 2022, Table 19), so a single
    /// recipe for the class would be wrong for five of the six sizes. Read during construction,
    /// which is safe here because the size is assigned before the optimizer is built.
    /// </remarks>
    public string PaperOptimizerVariant => _modelSize.ToString();

    /// <summary>
    /// Gets whether the model is ready for inference.
    /// </summary>
    public bool IsReady => _useNativeMode || (OnnxEncoder?.IsLoaded == true && OnnxDecoder?.IsLoaded == true);

    /// <summary>
    /// Gets the target language for transcription.
    /// </summary>
    public string? Language => _language;

    /// <summary>
    /// Gets whether translation to English is enabled.
    /// </summary>
    public bool Translate => _translate;

    /// <summary>
    /// Gets the duration of one encoder window in seconds. Transcription processes the entire
    /// recording, including later windows. Hosts that require an input limit should check the
    /// recording duration before submitting it.
    /// </summary>
    public int MaxAudioLengthSeconds => _maxAudioLengthSeconds;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Whisper network using pretrained ONNX models.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="encoderPath">Path to an ONNX encoder with input [1, frames, mels] or [1, mels, frames].
    /// When both feature axes are dynamic, the original frame-major layout is used. To select mel-major
    /// in that case, export the encoder with a fixed mel dimension.</param>
    /// <param name="decoderPath">Path to the decoder ONNX model.</param>
    /// <param name="options">The checkpoint, the audio it is given and how text is decoded.</param>
    /// <param name="onnxOptions">ONNX runtime options.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor when you have downloaded Whisper ONNX models.
    ///
    /// The encoder processes audio features and the decoder generates text tokens.
    /// Both are needed for transcription.
    ///
    /// You can get ONNX models from:
    /// - HuggingFace: openai/whisper-base, openai/whisper-small, etc.
    /// - Convert from PyTorch using ONNX export tools
    ///
    /// Example:
    /// <code>
    /// var whisper = new WhisperModel&lt;float&gt;(
    ///     architecture,
    ///     encoderPath: "whisper-base-encoder.onnx",
    ///     decoderPath: "whisper-base-decoder.onnx",
    ///     new WhisperOptions { ModelSize = WhisperModelSize.Base, Language = "en" });
    /// </code>
    /// </para>
    /// </remarks>
    public WhisperModel(
        NeuralNetworkArchitecture<T> architecture,
        string encoderPath,
        string decoderPath,
        WhisperOptions? options = null,
        OnnxModelOptions? onnxOptions = null)
        : base(architecture: architecture, new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new WhisperOptions();
        _options.Validate();
        Options = _options;
        if (encoderPath is null)
            throw new ArgumentNullException(nameof(encoderPath));
        if (decoderPath is null)
            throw new ArgumentNullException(nameof(decoderPath));

        _useNativeMode = false;
        _encoderPath = encoderPath;
        _decoderPath = decoderPath;
        _modelSize = _options.ModelSize;
        _language = _options.Language;
        _translate = _options.Translate;
        _maxAudioLengthSeconds = _options.MaxAudioLengthSeconds;
        _numMels = _options.NumMels;
        _maxTokens = _options.MaxTokens;
        _beamSize = _options.BeamSize;
        _temperature = _options.Temperature;

        // Get model dimensions based on size
        (_modelDim, _numEncoderLayers, _numDecoderLayers, _numHeads) = GetModelParameters(_options.ModelSize);

        // Set audio properties from base class
        SampleRate = _options.SampleRate;
        NumMels = _options.NumMels;

        // Load ONNX models with proper cleanup on failure
        // Falls back to the declared option rather than a fresh default, which is what made
        // WhisperOptions.OnnxOptions impossible to apply.
        var onnxOpts = onnxOptions ?? _options.OnnxOptions;
        OnnxModel<T>? encoder = null;

        try
        {
            encoder = new OnnxModel<T>(encoderPath, onnxOpts);
            var decoder = new OnnxModel<T>(decoderPath, onnxOpts);

            // Assign to properties only after both succeed
            OnnxEncoder = encoder;
            OnnxDecoder = decoder;
        }
        catch
        {
            // Clean up encoder if decoder creation failed
            encoder?.Dispose();
            throw;
        }

        // Initialize supported languages
        SupportedLanguages = GetSupportedLanguages(_modelSize);

        // Default loss function (cross-entropy is standard for sequence-to-sequence ASR)
        _lossFunction = LossFunction;

        InitializeLayers();
    }

    /// <summary>
    /// Creates a Whisper network for training from scratch using native layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">The checkpoint, the audio it is given and how text is decoded.</param>
    /// <param name="optimizer">Optimizer for training. If null, uses the paper's AdamW recipe for the checkpoint.</param>
    /// <param name="lossFunction">Loss function for training. If null, uses cross-entropy.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor when you want to train a speech recognition
    /// model from scratch with your own data.
    ///
    /// Training Whisper requires:
    /// 1. Large amounts of paired audio-transcript data
    /// 2. Significant compute resources (GPUs recommended)
    /// 3. Many training epochs
    ///
    /// This is useful for:
    /// - Domain-specific vocabulary (medical, legal, technical)
    /// - Languages not well supported by pretrained models
    /// - Specific accent or dialect adaptation
    /// - Research and experimentation
    ///
    /// Example:
    /// <code>
    /// var whisper = new WhisperModel&lt;float&gt;(
    ///     architecture,
    ///     modelSize: WhisperModelSize.Base,
    ///     language: "en");
    ///
    /// // Training loop
    /// for (int epoch = 0; epoch &lt; numEpochs; epoch++)
    /// {
    ///     foreach (var (audio, tokens) in trainingData)
    ///     {
    ///         whisper.Train(audio, tokens);
    ///     }
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public WhisperModel(
        NeuralNetworkArchitecture<T> architecture,
        WhisperOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : this(architecture, options, null, optimizer, lossFunction)
    {
    }

    /// <summary>A native network of the options' dimensions as <paramref name="resize"/> changes them, not a released checkpoint's.</summary>
    internal WhisperModel(
        NeuralNetworkArchitecture<T> architecture,
        WhisperOptions? options,
        Func<WhisperDimensions, WhisperDimensions>? resize,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>())
    {
        _resize = resize;
        _options = options ?? new WhisperOptions();
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        _modelSize = _options.ModelSize;
        _language = _options.Language;
        _translate = _options.Translate;
        _maxAudioLengthSeconds = _options.MaxAudioLengthSeconds;
        _numMels = _options.NumMels;
        _maxTokens = _options.MaxTokens;
        _beamSize = _options.BeamSize;
        _temperature = _options.Temperature;

        // Get model dimensions based on size
        (_modelDim, _numEncoderLayers, _numDecoderLayers, _numHeads) = GetModelParameters(_options.ModelSize);

        // Set audio properties from base class
        SampleRate = _options.SampleRate;
        NumMels = _options.NumMels;

        // Initialize supported languages
        SupportedLanguages = GetSupportedLanguages(_modelSize);

        // Initialize training components
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        _lossFunction = LossFunction;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Builds the openai-whisper network for this checkpoint, or takes the layers the architecture supplies.
    /// </summary>
    protected override void InitializeLayers()
    {
        int seed = _options.Seed ?? 0;
        // Two mel frames per encoder position: 50 positions a second.
        var dimensions = new WhisperDimensions(_numMels, 50 * _maxAudioLengthSeconds, _modelDim, _numHeads, _numEncoderLayers,
            _modelSize == WhisperModelSize.LargeV3 ? WhisperVocabSize + 1 : WhisperVocabSize, 448, _modelDim, _numHeads, _numDecoderLayers);
        if (_resize is not null) dimensions = _resize(dimensions);
        if (_useNativeMode && !(Architecture.Layers is { Count: > 0 }))
        {
            var layers = new List<LayerBase<T>>();
            _recognizer = new WhisperRecognizer<T>(Engine, layers, dimensions, seed, _translate, _beamSize, _maxTokens);
            if (_resize is null && ReleasedName(_modelSize) is { } release) _recognizer.Network.SetAlignmentHeads(OpenAiWhisperNetwork<T>.ReleasedAlignmentHeads[release]);
            Layers.AddRange(layers);
            _networkLayers = layers;
            return;
        }

        if (_useNativeMode)
        {
            Layers.AddRange(Architecture.Layers!);
            ValidateLayerConfiguration(Layers);
            _decoderStartIndex = _options.EncoderLayerCount ?? FindDecoderStart(Layers);
            if (_decoderStartIndex < 1 || _decoderStartIndex >= Layers.Count)
                throw new ArgumentOutOfRangeException(nameof(_options.EncoderLayerCount), _decoderStartIndex,
                    $"EncoderLayerCount must leave at least one encoder and one decoder layer of the {Layers.Count} supplied.");
        }
        _recognizer = new WhisperRecognizer<T>(Engine, new WhisperLayerBackend<T>(Engine, dimensions, EncodeWindow, ForwardDecoder), seed, _translate, _beamSize, _maxTokens);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The network runs its own layers. A file with other layers, such as one saved before the network was openai's,
    /// would leave it running its initial weights, so it is refused.
    /// </remarks>
    private protected override void OnDeserialized()
    {
        base.OnDeserialized();
        if (_networkLayers is not { } own) return;
        bool same = own.Count == Layers.Count;
        for (int i = 0; same && i < own.Count; i++) same = ReferenceEquals(own[i], Layers[i]);
        if (!same)
            throw new InvalidOperationException(
                "This file holds a different Whisper network than this model runs, so its weights cannot be used. "
                + "Files saved before WhisperModel used openai-whisper's network must be trained or converted again.");
    }

    private static string? ReleasedName(WhisperModelSize size) => size switch
    {
        WhisperModelSize.Tiny => "tiny",
        WhisperModelSize.Base => "base",
        WhisperModelSize.Small => "small",
        WhisperModelSize.Medium => "medium",
        WhisperModelSize.Large => "large-v1",
        WhisperModelSize.LargeV2 => "large-v2",
        WhisperModelSize.LargeV3 => "large-v3",
        _ => null,
    };

    private static int FindDecoderStart(List<ILayer<T>> layers)
    {
        for (int i = 0; i < layers.Count; i++)
        {
            if (layers[i] is EmbeddingLayer<T>)
                return i;
        }

        // A fully custom stack may use a custom token-embedding layer. Preserve
        // the historical custom-layer contract by treating its first half as the
        // encoder when no standard embedding boundary can be identified.
        return Math.Max(1, layers.Count / 2);
    }

    /// <summary>
    /// Validates that custom layers meet Whisper requirements.
    /// </summary>
    private void ValidateLayerConfiguration(List<ILayer<T>> layers)
    {
        if (layers.Count < 3)
        {
            throw new ArgumentException(
                "Whisper requires at least 3 layers: encoder, decoder, and output projection. " +
                "Use LayerHelper.CreateDefaultWhisperLayers() as a reference.",
                nameof(layers));
        }
    }

    private static (int modelDim, int encoderLayers, int decoderLayers, int heads) GetModelParameters(WhisperModelSize size)
    {
        return size switch
        {
            WhisperModelSize.Tiny => (384, 4, 4, 6),
            WhisperModelSize.Base => (512, 6, 6, 8),
            WhisperModelSize.Small => (768, 12, 12, 12),
            WhisperModelSize.Medium => (1024, 24, 24, 16),
            WhisperModelSize.Large or WhisperModelSize.LargeV2 or WhisperModelSize.LargeV3 => (1280, 32, 32, 20),
            _ => (512, 6, 6, 8) // Default to Base
        };
    }

    // 99 languages, and Cantonese from large-v3 on.
    private static IReadOnlyList<string> GetSupportedLanguages(WhisperModelSize size) =>
        WhisperTiktoken.LanguageCodes.Take(size == WhisperModelSize.LargeV3 ? 100 : 99).ToList();

    #endregion

    #region ISpeechRecognizer Implementation

    /// <summary>
    /// Transcribes a recording of any length (openai-whisper's <c>transcribe</c>), or translates it to English when
    /// <see cref="Translate"/> is set.
    /// </summary>
    /// <param name="audio">One mono recording at the configured sample rate, shaped <c>[samples]</c>
    /// or <c>[1, samples]</c>. Call this method separately for each row of a batch.</param>
    /// <param name="language">The language spoken; null uses the configured language, or detects it.</param>
    /// <param name="includeTimestamps">Return word timings when the decoder exposes alignment heads,
    /// or segment timings otherwise. A null value uses the configured default.</param>
    public TranscriptionResult<T> Transcribe(Tensor<T> audio, string? language = null, bool? includeTimestamps = null)
    {
        ThrowIfDisposed();
        RequireSingleRecording(audio);
        bool timestamps = ResolveReturnTimestamps(includeTimestamps);
        var result = Recognizer.Transcribe(ExtractHostAudioSamples(AtWhisperRate(audio)), language ?? _language,
            wordTimestamps: timestamps && SupportsWordTimestamps, Temperatures());
        return new TranscriptionResult<T>
        {
            Text = result.Text,
            Language = result.Language,
            Confidence = result.Confidence,
            DurationSeconds = audio.Length / (double)SampleRate,
            Segments = timestamps ? result.Segments : Array.Empty<TranscriptionSegment<T>>()
        };
    }

    // openai-whisper's fallback: from the configured temperature to 1 in steps of 0.2.
    private double[] Temperatures() =>
        Enumerable.Range(0, 6).Select(i => _temperature + 0.2 * i).Where(t => t < 1.0 + 1e-6).ToArray();

    private static void RequireSingleRecording(Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        if (audio.Rank != 1 && (audio.Rank != 2 || audio.Shape[0] != 1))
            throw new ArgumentException("Expected one mono recording [samples] or [1, samples]. Process each recording separately.", nameof(audio));
    }

    private Tensor<T> AtWhisperRate(Tensor<T> audio)
    {
        if (SampleRate == WhisperSampleRate) return audio;
        int rows = audio.Rank == 1 ? 1 : audio.Shape[0], length = audio.Length / rows;
        var resampled = Enumerable.Range(0, rows)
            .Select(r => AudioHelper<double>.ResampleSamples(ExtractHostAudioSamples(audio, r * length, length), SampleRate, WhisperSampleRate)).ToArray();
        var values = resampled.SelectMany(row => row).ToArray();
        var shape = audio.Rank == 1 ? new[] { values.Length } : new[] { rows, resampled[0].Length };
        return new Tensor<double>(shape, new Vector<double>(values)).Cast<T>();
    }

    /// <summary>
    /// Transcribes one entire recording asynchronously. Cancellation prevents work from starting
    /// when requested before execution, and does not interrupt an in-progress transcription.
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
    /// Detects the language spoken in the recording's first window.
    /// </summary>
    public string DetectLanguage(Tensor<T> audio)
    {
        ThrowIfDisposed();
        RequireSingleRecording(audio);
        return DetectNativeWhisperLanguage(AtWhisperRate(audio), Recognizer);
    }

    /// <summary>
    /// Gets every supported language's probability for the recording's first window (openai-whisper's <c>detect_language</c>).
    /// </summary>
    public IReadOnlyDictionary<string, T> DetectLanguageProbabilities(Tensor<T> audio)
    {
        ThrowIfDisposed();
        RequireSingleRecording(audio);
        return DetectNativeWhisperLanguageProbabilities(AtWhisperRate(audio), Recognizer);
    }

    /// <summary>
    /// Starts a streaming transcription session.
    /// </summary>
    public IStreamingTranscriptionSession<T> StartStreamingSession(string? language = null)
    {
        throw new NotSupportedException("WhisperModel does not support streaming transcription.");
    }

    #endregion

    #region AudioNeuralNetworkBase Implementation

    /// <summary>
    /// Whisper's log-mel spectrogram of one window (<c>pad_or_trim</c>, then <c>log_mel_spectrogram</c>):
    /// <c>[frames, mels]</c>, or <c>[batch, frames, mels]</c>.
    /// </summary>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        var audio = AtWhisperRate(rawAudio);
        int rows = audio.Rank == 1 ? 1 : audio.Shape[0];
        var windows = new Tensor<T>[rows];
        for (int r = 0; r < rows; r++)
            windows[r] = Engine.TensorTranspose(Recognizer.WindowTensor(SliceBatchAudioRow(audio, r, rows))).Contiguous();
        return audio.Rank == 1 ? windows[0] : Engine.TensorStack(windows, 0);
    }

    private const int WhisperSampleRate = 16000;

    /// <summary>
    /// Postprocesses model output into the final result format.
    /// </summary>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        // For Whisper, postprocessing is handled in Transcribe method
        return modelOutput;
    }

    /// <summary>
    /// The decoder's logits after each start token, <c>[4, vocabulary]</c> or <c>[batch, 4, vocabulary]</c>.
    /// </summary>
    /// <remarks>
    /// The input is a waveform, or log-mel features <c>[.., frames, mels]</c>. The start tokens name the language and the
    /// task. When upgrading from the single-token prompt, read row 3 (the final row) for the next-token
    /// distribution after the full prompt. <see cref="Transcribe"/> returns the text of a single recording.
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input) => PromptLogits(EnsureMelFeatures(input));

    private Tensor<T> PromptLogits(Tensor<T> features)
    {
        int rows = features.Rank == 2 ? 1 : features.Shape[0];
        var outputs = new Tensor<T>[rows];
        for (int r = 0; r < rows; r++) outputs[r] = Recognizer.PromptLogits(WindowRow(features, r), _language ?? "en");
        return features.Rank == 2 ? outputs[0] : Engine.TensorStack(outputs, 0);
    }

    // Row r of the features as the network's [mels, frames].
    private Tensor<T> WindowRow(Tensor<T> features, int r)
    {
        int frames = features.Shape[^2], mels = features.Shape[^1];
        var row = features.Rank == 2 ? features : Engine.Reshape(Engine.TensorSlice(features, new[] { r, 0, 0 }, new[] { 1, frames, mels }), new[] { frames, mels });
        return Engine.TensorPermute(row, new[] { 1, 0 });
    }

    /// <inheritdoc/>
    protected override Tensor<T> Forward(Tensor<T> input) => PromptLogits(EnsureMelFeatures(input));

    /// <inheritdoc/>
    /// <remarks>Without a transcript there is nothing to teacher-force, so this is the start tokens' logits, as in prediction.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => PromptLogits(EnsureMelFeatures(input));

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    public override double MaxGradNormValue => _options?.MaxGradNorm ?? 1.0;

    /// <inheritdoc/>
    /// <remarks>
    /// Teacher forcing (Radford et al. 2022, section 2.3): the decoder reads the start tokens and the transcript, and the
    /// loss covers the transcript and the end token. The target holds the transcript's token ids, or a distribution over the
    /// vocabulary per token.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        => _useNativeMode ? new[] { new Training.TrainingObjective<T>(TrainingData(input, target), TranscriptLoss) { Optimizer = _optimizer } } : null;

    private protected override bool AccumulatesDeclaredObjective => _useNativeMode;

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        return TranscriptLoss(TrainingData(input, target)).AsSpan()[0];
    }

    // The features, then every row's decoder input and labels.
    private Tensor<T>[] TrainingData(Tensor<T> input, Tensor<T> target)
    {
        var features = EnsureMelFeatures(input);
        int rows = features.Rank == 2 ? 1 : features.Shape[0];
        if (rows == 0) throw new ArgumentException("No audio.", nameof(input));
        return new[] { features }.Concat(Enumerable.Range(0, rows).SelectMany(r =>
        {
            var row = SliceBatchTargetRow(target, r, rows, features.Rank > 2, width => width == Recognizer.Vocabulary);
            var (read, said) = Recognizer.TrainingRows(row, _language ?? "en");
            return new[] { read, said };
        })).ToArray();
    }

    // The batch's mean loss. A compiled step replays it, so all that changes from step to step comes from the data.
    private Tensor<T> TranscriptLoss(IReadOnlyList<Tensor<T>> data)
    {
        int rows = (data.Count - 1) / 2;
        int promptLength = Recognizer.Prompt(_language ?? "en").Length;
        Tensor<T> Row(int r) => Engine.Reshape(Recognizer.TranscriptLoss(WindowRow(data[0], r), data[(2 * r) + 1], data[(2 * r) + 2], promptLength, _lossFunction), new[] { 1 });
        var total = Row(0);
        for (int r = 1; r < rows; r++) total = Engine.TensorAdd(total, Row(r));
        return rows == 1 ? total : Engine.TensorMultiplyScalar(total, NumOps.FromDouble(1.0 / rows));
    }

    /// <inheritdoc />
    // The tokens the decoder is given.
    private protected override bool StepHooksChangeTraining => true;

    /// <summary>The multilingual vocabulary; large-v3 has one more token, for its hundredth language.</summary>
    private const int WhisperVocabSize = 51865;

    /// <summary>
    /// The log-mel features of a waveform; features, recognized by their mel axis, pass through.
    /// </summary>
    private Tensor<T> EnsureMelFeatures(Tensor<T> input) =>
        input.Rank >= 2 && input.Shape[input.Rank - 1] == _numMels ? input : PreprocessAudio(input);

    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = $"Whisper-{_modelSize}",
            Description = $"Whisper speech recognition model - {_modelSize} variant",
            FeatureCount = SampleRate * _maxAudioLengthSeconds,
            Complexity = (int)_modelSize
        };
        metadata.AdditionalInfo["InputFormat"] = $"Audio ({SampleRate}Hz, {_maxAudioLengthSeconds}s windows)";
        metadata.AdditionalInfo["OutputFormat"] = "Transcription";
        metadata.AdditionalInfo["Mode"] = _useNativeMode ? "Native" : "ONNX";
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

    internal static bool IsFrameMajorEncoder(int[] shape, int mels, int frames)
    {
        static bool Fits(int declared, int value) => declared < 0 || declared == value;
        if (shape.Length == 3 && Fits(shape[0], 1))
        {
            // Keep the original frame-major convention when metadata permits either layout.
            if (Fits(shape[1], frames) && Fits(shape[2], mels)) return true;
            if (Fits(shape[1], mels) && Fits(shape[2], frames)) return false;
        }
        throw new InvalidOperationException($"Whisper encoder input [{string.Join(", ", shape)}] must accept [1, {frames}, {mels}] or [1, {mels}, {frames}].");
    }

    // The recognizer supplies a [1, mels, frames] window. Supplied native layers read [1, frames, mels].
    private Tensor<T> EncodeWindow(Tensor<T> mel)
    {
        if (!_useNativeMode)
        {
            var encoder = OnnxEncoder ?? throw new InvalidOperationException("Encoder not loaded.");
            if (IsFrameMajorEncoder(encoder.Metadata.Inputs.First().Shape, mel.Shape[1], mel.Shape[2]))
                mel = Engine.TensorPermute(mel, new[] { 0, 2, 1 });
            return encoder.Run(mel.Contiguous());
        }

        var current = Engine.TensorPermute(mel, new[] { 0, 2, 1 });
        for (int i = 0; i < _decoderStartIndex && i < Layers.Count; i++) current = Layers[i].Forward(current);
        return current;
    }

    private Tensor<T> ForwardDecoder(Tensor<T> tokens, Tensor<T> encoderOutput)
    {
        if (!_useNativeMode)
        {
            var decoder = OnnxDecoder ?? throw new InvalidOperationException("Decoder not loaded.");
            return decoder.Run(new Dictionary<string, Tensor<T>> { ["input_ids"] = tokens, ["encoder_hidden_states"] = encoderOutput }).Values.First();
        }

        // Calculate where decoder layers start
        // Forward through decoder layers (starting after encoder layers)
        var current = tokens;
        for (int i = _decoderStartIndex; i < Layers.Count; i++)
        {
            var layer = Layers[i];
            if (layer is TransformerDecoderBlock<T> decoderBlock)
            {
                // Cross-attention reads the encoder output.
                current = decoderBlock.Forward(current, encoderOutput);
            }
            else if (layer is TransformerDecoderLayer<T> decoderLayer)
            {
                // Pass encoder output as context
                current = decoderLayer.Forward(current, encoderOutput);
            }
            else
            {
                current = layer.Forward(current);
            }
        }

        return current;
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

        if (disposing)
        {
            // Base class disposes OnnxEncoder, OnnxDecoder, OnnxModel
        }

        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}
