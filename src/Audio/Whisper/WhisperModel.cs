using AiDotNet.LearningRateSchedulers;
using System.Diagnostics;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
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
public partial class WhisperModel<T> : AudioNeuralNetworkBase<T>, ISpeechRecognizer<T>, IPaperOptimizerVariant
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
    /// The mel spectrogram preprocessor.
    /// </summary>
    private readonly MelSpectrogram<T> _melSpectrogram;

    /// <summary>
    /// The tokenizer for converting between text and tokens.
    /// </summary>
    private readonly WhisperTokenizer _tokenizer;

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
    /// Teacher-forcing token IDs used by the current native training step.
    /// </summary>
    /// <remarks>
    /// This is a channel from <c>Train</c> to <c>ForwardForTraining</c>, which cannot take an extra
    /// argument: the framework's <c>TrainWithTape</c> is what calls it. Two consequences, both
    /// handled rather than left implicit:
    /// <list type="bullet">
    /// <item>Two <c>Train</c> calls on one instance would overwrite each other's tokens, so both are
    /// serialized on <see cref="_trainingGate"/>. <c>TrainWithTape</c> invokes
    /// <c>ForwardForTraining</c> synchronously on the calling thread, so holding the gate across the
    /// whole call is what makes the field safe to read there.</item>
    /// <item><c>ForwardForTraining</c> is public and is legitimately called outside training -- the
    /// adversarial attacks (FGSMAttack, PGDAttack) do exactly that. Those calls find this null and
    /// take the start-token decode, which is the right forward for them but is NOT the function
    /// training optimizes. It is announced rather than silent; see the method.</item>
    /// </list>
    /// </remarks>
    [Scratch]
    private Tensor<T>? _teacherForcingTokens;

    /// <summary>Serializes native training steps, so their teacher-forcing state cannot interleave.</summary>
    private readonly object _trainingGate = new();

    /// <summary>
    /// Beam size for beam search decoding.
    /// </summary>
    private readonly int _beamSize;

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
    /// Feed-forward dimension.
    /// </summary>
    private readonly int _ffDim;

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
    /// Gets the maximum audio length in seconds.
    /// </summary>
    public int MaxAudioLengthSeconds => _maxAudioLengthSeconds;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Whisper network using pretrained ONNX models.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="encoderPath">Path to the encoder ONNX model.</param>
    /// <param name="decoderPath">Path to the decoder ONNX model.</param>
    /// <param name="modelSize">Model size variant (Tiny, Base, Small, Medium, Large).</param>
    /// <param name="language">Target language code (e.g., "en", "es"). Null for auto-detection.</param>
    /// <param name="translate">Whether to translate non-English to English.</param>
    /// <param name="sampleRate">Audio sample rate in Hz. Whisper expects 16000.</param>
    /// <param name="numMels">Number of mel filterbank channels. Whisper uses 80.</param>
    /// <param name="maxAudioLengthSeconds">Maximum audio length to process. Whisper uses 30s chunks.</param>
    /// <param name="maxTokens">Maximum number of tokens to generate.</param>
    /// <param name="beamSize">Beam size for beam search decoding.</param>
    /// <param name="temperature">Sampling temperature (0 = greedy/deterministic).</param>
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
    ///     modelSize: WhisperModelSize.Base,
    ///     language: "en");  // English transcription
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
        (_modelDim, _numEncoderLayers, _numDecoderLayers, _numHeads, _ffDim) = GetModelParameters(_options.ModelSize);

        // Set audio properties from base class
        SampleRate = _options.SampleRate;
        NumMels = _options.NumMels;

        // Create tokenizer
        _tokenizer = new WhisperTokenizer();

        // Create mel spectrogram preprocessor with Whisper parameters
        _melSpectrogram = new MelSpectrogram<T>(
            sampleRate: _options.SampleRate,
            nMels: _options.NumMels,
            nFft: 400,      // Whisper uses 25ms windows at 16kHz
            hopLength: WhisperHopLength, // Whisper uses 10ms hop at 16kHz
            fMin: 0,
            fMax: 8000,     // Whisper limits to 8kHz
            logMel: false); // mel power: PreprocessAudio applies Whisper's own log scale

        MelSpec = _melSpectrogram;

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
        SupportedLanguages = GetSupportedLanguages();

        // Default loss function (cross-entropy is standard for sequence-to-sequence ASR)
        _lossFunction = LossFunction;

        InitializeLayers();
    }

    /// <summary>
    /// Creates a Whisper network for training from scratch using native layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="modelSize">Model size variant (determines layer dimensions).</param>
    /// <param name="language">Target language code. Null for multilingual training.</param>
    /// <param name="translate">Whether to train for translation task.</param>
    /// <param name="sampleRate">Audio sample rate in Hz.</param>
    /// <param name="numMels">Number of mel filterbank channels.</param>
    /// <param name="maxAudioLengthSeconds">Maximum audio length to process.</param>
    /// <param name="maxTokens">Maximum sequence length for decoder.</param>
    /// <param name="beamSize">Beam size for inference.</param>
    /// <param name="temperature">Sampling temperature.</param>
    /// <param name="optimizer">Optimizer for training. If null, uses Adam with default settings.</param>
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
        : base(architecture: architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>())
    {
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
        (_modelDim, _numEncoderLayers, _numDecoderLayers, _numHeads, _ffDim) = GetModelParameters(_options.ModelSize);

        // Set audio properties from base class
        SampleRate = _options.SampleRate;
        NumMels = _options.NumMels;

        // Create tokenizer
        _tokenizer = new WhisperTokenizer();

        _melSpectrogram = new MelSpectrogram<T>(
            sampleRate: _options.SampleRate,
            nMels: _options.NumMels,
            nFft: 400,
            hopLength: WhisperHopLength,
            fMin: 0,
            fMax: 8000,
            logMel: false); // mel power: PreprocessAudio applies Whisper's own log scale

        MelSpec = _melSpectrogram;

        // Initialize supported languages
        SupportedLanguages = GetSupportedLanguages();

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
    /// Initializes layers following the golden standard pattern.
    /// </summary>
    protected override void InitializeLayers()
    {
        // ONNX mode - layers are handled by ONNX runtime
        if (!_useNativeMode)
        {
            return;
        }

        // Golden Standard Pattern:
        // 1. Check if user provided custom layers
        // 2. If yes, use them (full customization)
        // 3. If no, use LayerHelper.CreateDefaultWhisperLayers()
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateLayerConfiguration(Layers);
            _decoderStartIndex = FindDecoderStart(Layers);
        }
        else
        {
            // Calculate max frames from audio parameters
            int maxFrames = (SampleRate * _maxAudioLengthSeconds) / WhisperHopLength;

            // Use default Whisper architecture
            Layers.AddRange(LayerHelper<T>.CreateDefaultWhisperLayers(
                modelDim: _modelDim,
                numEncoderLayers: _numEncoderLayers,
                numDecoderLayers: _numDecoderLayers,
                numHeads: _numHeads,
                ffDim: _ffDim,
                numMels: _numMels,
                maxFrames: maxFrames,
                maxTokens: _maxTokens,
                vocabSize: WhisperVocabSize,
                dropoutRate: 0.0));

            // FOUND FROM THE LAYERS, not recomputed from the parameters that built them. The old
            // arithmetic (3 + _numEncoderLayers + 1) assumed one layer per encoder block; the factory
            // actually emits five per block -- attention, norm, two dense, norm -- plus a conditional
            // dropout. At the default six encoder layers the boundary landed inside the encoder, so
            // the "decoder" pass replayed encoder layers and the encoder pass stopped early. Asking
            // the built list where its token embedding is cannot drift from the factory the way a
            // parallel formula does.
            _decoderStartIndex = FindDecoderStart(Layers);
        }
    }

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

    private static (int modelDim, int encoderLayers, int decoderLayers, int heads, int ffDim) GetModelParameters(WhisperModelSize size)
    {
        return size switch
        {
            WhisperModelSize.Tiny => (384, 4, 4, 6, 1536),
            WhisperModelSize.Base => (512, 6, 6, 8, 2048),
            WhisperModelSize.Small => (768, 12, 12, 12, 3072),
            WhisperModelSize.Medium => (1024, 24, 24, 16, 4096),
            WhisperModelSize.Large or WhisperModelSize.LargeV2 or WhisperModelSize.LargeV3 => (1280, 32, 32, 20, 5120),
            _ => (512, 6, 6, 8, 2048) // Default to Base
        };
    }

    private static IReadOnlyList<string> GetSupportedLanguages()
    {
        // All Whisper models support these 99 languages
        return new[]
        {
            "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",
            "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
            "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
            "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk",
            "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk",
            "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
            "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
            "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
            "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
            "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su"
        };
    }

    #endregion

    #region ISpeechRecognizer Implementation

    /// <summary>
    /// Transcribes audio to text.
    /// </summary>
    /// <param name="audio">Audio waveform tensor [batch, samples] or [samples].</param>
    /// <param name="language">Optional language code. Auto-detected if null.</param>
    /// <param name="includeTimestamps">Whether to include word-level timestamps. When null,
    /// the model's configured <c>ReturnTimestamps</c> is used.</param>
    /// <returns>Transcription result containing text and optional timestamps.</returns>
    public TranscriptionResult<T> Transcribe(Tensor<T> audio, string? language = null, bool? includeTimestamps = null)
    {
        ThrowIfDisposed();

        // The declared ReturnTimestamps was unreachable while this defaulted to false: a caller
        // who configured it still got no timestamps unless they also passed the argument.

        var stopwatch = Stopwatch.StartNew();

        // Override language if specified
        string effectiveLanguage = language ?? _language ?? "en";

        // Preprocess audio to mel spectrogram
        var melFeatures = PreprocessAudio(audio);

        // Encode audio features
        var encoderOutput = EncodeAudio(melFeatures);

        // Decode to text tokens with confidence
        var (tokens, confidence) = DecodeTokens(encoderOutput, effectiveLanguage);

        // Convert tokens to text
        var text = _tokenizer.Decode(tokens);

        stopwatch.Stop();

        return new TranscriptionResult<T>
        {
            Text = text,
            Language = effectiveLanguage,
            Confidence = NumOps.FromDouble(confidence),
            DurationSeconds = (double)audio.Length / SampleRate,
            Segments = ResolveReturnTimestamps(includeTimestamps) ? ExtractSegments(tokens, text) : Array.Empty<TranscriptionSegment<T>>()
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
        var probabilities = DetectLanguageProbabilities(audio);
        if (probabilities.Count == 0)
            throw new InvalidOperationException("Sequence contains no elements");

        // First language with the highest probability (a stable descending sort's head); NaN ranks last.
        var languages = probabilities.Keys.ToArray();
        var scores = new Tensor<T>(probabilities.Values.ToArray(), [1, languages.Length]);
        var cleaned = AiDotNet.Helpers.NanToNumHelper.Apply(Engine, scores, double.NegativeInfinity, double.PositiveInfinity, double.NegativeInfinity);
        return languages[Engine.TensorArgMax(cleaned, 1).ToArray()[0]];
    }

    /// <summary>
    /// Gets language detection probabilities for the audio.
    /// </summary>
    public IReadOnlyDictionary<string, T> DetectLanguageProbabilities(Tensor<T> audio)
    {
        ThrowIfDisposed();

        // Preprocess audio
        var melFeatures = PreprocessAudio(audio);

        // Encode audio
        var encoderOutput = EncodeAudio(melFeatures);

        // Get language token probabilities from decoder
        if (OnnxDecoder is null && !_useNativeMode)
            throw new InvalidOperationException("Decoder not loaded.");

        // Create initial token sequence for language detection
        var initialTokens = new Tensor<T>([1, 1]);
        initialTokens[0, 0] = NumOps.FromDouble(_tokenizer.StartOfTranscript);

        Tensor<T> logits;
        if (_useNativeMode)
        {
            // Native mode: run through decoder layers
            logits = ForwardDecoder(initialTokens, encoderOutput);
        }
        else
        {
            var inputs = new Dictionary<string, Tensor<T>>
            {
                ["encoder_hidden_states"] = encoderOutput,
                ["input_ids"] = initialTokens
            };
            var output = (OnnxDecoder ?? throw new InvalidOperationException("OnnxDecoder has not been initialized.")).Run(inputs);
            logits = output.Values.First();
        }

        // Extract language token logits from the first decoder position with one gather
        int vocabSize = logits.Shape[^1];
        var languages = new List<string>();
        var languageTokens = new List<int>();
        foreach (var lang in SupportedLanguages)
        {
            var langToken = _tokenizer.GetLanguageToken(lang);
            if (langToken >= 0 && langToken < vocabSize)
            {
                languages.Add(lang);
                languageTokens.Add((int)langToken);
            }
        }

        var languageProbs = new Dictionary<string, T>();
        if (languages.Count > 0)
        {
            var firstPosition = Engine.TensorSlice(logits, [0, 0, 0], [1, 1, vocabSize]).Reshape([vocabSize]);
            var languageLogits = Engine.TensorIndexSelect(firstPosition, new Tensor<int>(languageTokens.ToArray(), [languageTokens.Count]), 0).ToArray();
            for (int i = 0; i < languages.Count; i++)
            {
                languageProbs[languages[i]] = languageLogits[i];
            }
        }

        // Apply softmax
        return ApplySoftmax(languageProbs);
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
    /// Preprocesses raw audio for model input.
    /// </summary>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        // Pad or truncate to max length
        int targetLength = SampleRate * _maxAudioLengthSeconds;
        var paddedAudio = PadOrTruncate(rawAudio, targetLength);

        // OpenAI Whisper computes a centered 400-point STFT and removes its
        // final time frame (`stft[..., :-1]`), leaving exactly 3000 frames for
        // a 30-second chunk (and proportionally fewer for shorter chunks).
        int expectedFrames = targetLength / WhisperHopLength;

        // whisper.audio.log_mel_spectrogram exactly (the release's mel filters, periodic Hann, log10 floored at
        // 1e-10, clamped to max - 8, then (x + 4) / 4), which is the input a Whisper encoder (an ONNX export of the
        // released weights included) was trained on. The dB scale this fed before ranged over -80..+34 instead of
        // about -1..1.5.
        if (SampleRate == WhisperSampleRate && _numMels is 80 or 128)
        {
            if (paddedAudio.Rank == 1)
                return TrimMelFrames(WhisperLogMel(paddedAudio), expectedFrames);

            int batch = paddedAudio.Shape[0];
            var items = new Tensor<T>[batch];
            for (int b = 0; b < batch; b++)
            {
                var row = Engine.TensorSlice(paddedAudio, [b, 0], [1, paddedAudio.Shape[1]]);
                items[b] = TrimMelFrames(WhisperLogMel(row), expectedFrames);
            }
            return Engine.TensorStack(items, 0);
        }

        // Other configurations have no released filter table: the same log scale over this model's mel power.
        return TrimMelFrames(WhisperLogScale(_melSpectrogram.Forward(paddedAudio)), expectedFrames);
    }

    private const int WhisperSampleRate = 16000;

    /// <summary><see cref="OpenAiWhisperTranscriber{T}.LogMelSpectrogram(Tensor{T}, int, int)"/> of one waveform,
    /// frame-major: <c>[frames, NumMels]</c>.</summary>
    private Tensor<T> WhisperLogMel(Tensor<T> audio)
    {
        var mel = OpenAiWhisperTranscriber<T>.LogMelSpectrogram(audio, _numMels);
        return Engine.TensorTranspose(mel).Contiguous();
    }

    /// <summary>Whisper's log scale on a mel power spectrogram <c>[frames, mels]</c> or <c>[batch, frames, mels]</c>:
    /// x = log10(max(p, 1e-10)), x = max(x, max(x) - 8) per waveform, (x + 4) / 4.</summary>
    private Tensor<T> WhisperLogScale(Tensor<T> power)
    {
        if (power.Rank == 3)
        {
            var items = new Tensor<T>[power.Shape[0]];
            for (int b = 0; b < items.Length; b++)
            {
                var item = Engine.Reshape(
                    Engine.TensorSlice(power, [b, 0, 0], [1, power.Shape[1], power.Shape[2]]),
                    [power.Shape[1], power.Shape[2]]);
                items[b] = WhisperLogScale(item);
            }
            return Engine.TensorStack(items, 0);
        }

        using var noGrad = new Tensors.Engines.Autodiff.NoGradScope<T>();
        var log = Engine.TensorLog10(Engine.TensorMax(power, NumOps.FromDouble(1e-10)));
        T max = Engine.TensorMaxValue(log);
        var clipped = Engine.TensorMax(log, NumOps.Subtract(max, NumOps.FromDouble(8.0)));
        return Engine.TensorDivideScalar(Engine.TensorAddScalar(clipped, NumOps.FromDouble(4.0)), NumOps.FromDouble(4.0));
    }

    /// <summary>
    /// Postprocesses model output into the final result format.
    /// </summary>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        // For Whisper, postprocessing is handled in Transcribe method
        return modelOutput;
    }

    /// <summary>
    /// Makes a prediction using the model.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Whisper's layer stack consumes frame-major log-mel features [.., frames, NumMels], and
        // Transcribe() feeds a RAW waveform and calls PreprocessAudio itself. Unconditionally
        // re-featurizing here made Predict disagree with Train (which forwards `input` straight
        // through Layers) and pushed an already-featurized tensor back through PadOrTruncate ->
        // a 30 s zero-padded buffer -> the STFT. Detect features that are already mel-shaped.
        var preprocessed = EnsureMelFeatures(input);

        if (!_useNativeMode)
        {
            return RunOnnxInference(preprocessed);
        }
        else
        {
            return Forward(preprocessed);
        }
    }

    /// <summary>
    /// Runs native Whisper encoder-decoder inference from preprocessed log-mel features.
    /// A single start-of-transcript token is used so the returned tensor contains the
    /// next-token vocabulary logits; autoregressive generation remains in Transcribe.
    /// </summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        var encoderOutput = EncodeAudio(input);
        int batchSize = encoderOutput.Rank >= 3 ? encoderOutput.Shape[0] : 1;
        var initialTokens = new Tensor<T>([batchSize, 1]);
        initialTokens.Fill(NumOps.FromDouble(_tokenizer.StartOfTranscript));

        return ForwardDecoder(initialTokens, encoderOutput);
    }

    /// <summary>
    /// Runs paper-correct teacher-forced native training: waveform to log-mel,
    /// audio encoder, shifted transcript tokens, decoder vocabulary logits.
    /// </summary>
    /// <remarks>
    /// <b>EnsureMelFeatures, not PreprocessAudio.</b> The tape reaches this method with a tensor that is
    /// ALREADY log-mel: <c>Train</c> calls <c>TrainWithTape(EnsureMelFeatures(input), ...)</c>. Calling
    /// <c>PreprocessAudio</c> here featurized it a second time -- <c>PadOrTruncate</c> accepts rank 2,
    /// reads <c>Shape[^1]</c> as a sample count, and expands a <c>[frames, 80]</c> mel tensor into
    /// <c>[frames, 480000]</c> before the STFT ever runs. That is the same double-featurization this PR
    /// fixes elsewhere, reintroduced on the one path that only training takes.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        var melFeatures = EnsureMelFeatures(input);
        var encoderOutput = EncodeAudio(melFeatures);
        var tokens = _teacherForcingTokens;
        if (tokens is null)
        {
            // Reached from outside a training step -- the adversarial attacks call this directly. The
            // decoder then sees only a start token, which is a legitimate forward but a DIFFERENT
            // function from the teacher-forced one training minimizes. Saying so is the point: the
            // difference is otherwise invisible, since both return well-formed vocabulary logits.
            System.Diagnostics.Trace.TraceWarning(
                "AiDotNet.WhisperModel.ForwardForTraining: called outside Train, so there is no " +
                "ground-truth token prefix to condition on. Decoding from the start token alone. " +
                "This is not the teacher-forced function used during training.");
            tokens = CreateStartTokens(batchSize: 1, sequenceLength: 1);
        }

        return ForwardDecoder(tokens, encoderOutput);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc/>
    /// <remarks>Audio is converted to log-mel features, as for transcription.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (EnsureMelFeatures(input), target);

    /// <inheritdoc/>
    /// <remarks>
    /// A training step holds the training gate, and the decoder is teacher-forced with the target transcript's tokens
    /// (Radford et al. 2022).
    /// </remarks>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        System.Threading.Monitor.Enter(_trainingGate);
        try
        {
            _teacherForcingTokens = CreateTeacherForcingTokens(target);
        }
        catch
        {
            // OnTrainingStepEnded runs only once this hook returns.
            System.Threading.Monitor.Exit(_trainingGate);
            throw;
        }
    }

    /// <inheritdoc/>
    protected override void OnTrainingStepEnded(bool succeeded)
    {
        _teacherForcingTokens = null;
        System.Threading.Monitor.Exit(_trainingGate);
        base.OnTrainingStepEnded(succeeded);
    }

    /// <inheritdoc />
    // The tokens the decoder is given.
    private protected override bool StepHooksChangeTraining => true;

    /// <summary>
    /// Converts a raw waveform to log-mel features, passing through tensors that are already
    /// mel-shaped. Shared by <see cref="PredictCore"/> and <see cref="Train"/> so the inference and
    /// training pipelines cannot drift apart again.
    /// </summary>
    /// <summary>
    /// Whisper's STFT hop: 10 ms at 16 kHz.
    /// </summary>
    /// <remarks>
    /// One constant because this number was written out four times -- twice as a constructor argument to
    /// the mel front-end and twice as a divisor deriving a frame count from a sample count. Those two
    /// roles must agree exactly: if a copy of the divisor drifts from the hop the front-end actually
    /// used, <c>TrimMelFrames</c> trims to the wrong length and the encoder is handed a silently
    /// mis-sized tensor rather than an error.
    /// </remarks>
    private const int WhisperHopLength = 160;

    /// <summary>
    /// Whisper's multilingual vocabulary size.
    /// </summary>
    /// <remarks>
    /// Written out twice before -- once configuring the decoder in <c>InitializeLayers</c> and once as a
    /// local <c>const</c> in <c>CreateTeacherForcingTokens</c>, where it decides whether a target tensor
    /// is a soft distribution by testing <c>Shape[^1] == vocabSize</c>. If those two ever disagreed, the
    /// soft-target branch would silently stop recognising its own decoder's output and fall through to
    /// the hard-token path, reading a probability as a token id.
    /// </remarks>
    private const int WhisperVocabSize = 51865;

    private Tensor<T> EnsureMelFeatures(Tensor<T> input)
    {
        // Whisper's layer stack consumes frame-major log-mel features [.., frames, NumMels], while
        // Transcribe() feeds a RAW waveform and calls PreprocessAudio itself. Re-featurizing
        // unconditionally would push an already-featurized tensor back through PadOrTruncate -> a
        // 30 s zero-padded buffer -> the STFT, so detect features that are already mel-shaped.
        bool alreadyMelFeatures = input.Rank >= 2 && input.Shape[input.Rank - 1] == _numMels;
        return alreadyMelFeatures ? input : PreprocessAudio(input);
    }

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
        metadata.AdditionalInfo["InputFormat"] = $"Audio ({SampleRate}Hz, {_maxAudioLengthSeconds}s max)";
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

    private Tensor<T> PadOrTruncate(Tensor<T> audio, int targetLength)
    {
        if (audio.Rank is not (1 or 2))
        {
            throw new ArgumentException(
                $"Whisper audio must have shape [samples] or [batch, samples], got [{string.Join(", ", audio.Shape)}].",
                nameof(audio));
        }

        int currentLength = audio.Shape[^1];

        if (currentLength == targetLength)
        {
            return audio;
        }

        // Zero pad or truncate the last axis (a fresh tensor, off the tape like the copy it replaces).
        return ResizeAxis(audio, audio.Rank - 1, targetLength);
    }

    /// <summary>
    /// A new tensor equal to <paramref name="source"/> truncated or zero padded to <paramref name="length"/>
    /// along <paramref name="axis"/>. It is not recorded on the gradient tape.
    /// </summary>
    private Tensor<T> ResizeAxis(Tensor<T> source, int axis, int length)
    {
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        int current = source.Shape[axis];
        int keep = Math.Min(current, length);
        var start = new int[source.Rank];
        var kept = source.Shape.ToArray();
        kept[axis] = keep;
        var head = new Tensor<T>(Engine.TensorSlice(source, start, kept).ToArray(), kept);
        if (keep == length)
        {
            return head;
        }

        var padShape = source.Shape.ToArray();
        padShape[axis] = length - keep;
        return Engine.TensorConcatenate(new[] { head, new Tensor<T>(padShape) }, axis);
    }

    /// <summary>
    /// Resizes a mel spectrogram to exactly <paramref name="frameCount"/> frames, padding as well as
    /// trimming.
    /// </summary>
    /// <remarks>
    /// <b>It only trimmed.</b> Both branches sized the output with <c>Math.Min</c>, so a long
    /// spectrogram was cut to length and a SHORT one passed through unchanged -- the one case with no
    /// symptom. OpenAI Whisper pads the mel spectrogram to exactly the chunk's frame count; it does not
    /// accept fewer. A short input shifts the encoder's positional encoding relative to the audio
    /// content, which degrades the transcription with no error and no log line. The output tensor is now
    /// allocated at <paramref name="frameCount"/> and the copy bound is the smaller of the two, so the
    /// tail stays zero -- which is what padding a log-mel buffer means here.
    /// </remarks>
    private Tensor<T> TrimMelFrames(Tensor<T> melSpec, int frameCount)
    {
        if (melSpec.Rank == 2)
        {
            return ResizeAxis(melSpec, 0, frameCount);
        }

        if (melSpec.Rank == 3)
        {
            return ResizeAxis(melSpec, 1, frameCount);
        }

        throw new InvalidOperationException(
            $"Whisper mel preprocessing expected rank 2 or 3, got rank {melSpec.Rank}.");
    }

    private Tensor<T> CreateTeacherForcingTokens(Tensor<T> target)
    {
        const int vocabSize = WhisperVocabSize;
        bool softTargets = target.Rank >= 2 && target.Shape[^1] == vocabSize;
        int batchSize = target.Rank >= (softTargets ? 3 : 2) ? target.Shape[0] : 1;
        int sequenceLength = softTargets
            ? target.Shape[^2]
            : target.Shape[^1];
        if (sequenceLength <= 1)
        {
            return CreateStartTokens(batchSize, sequenceLength);
        }

        // Token ids per (batch, position): the arg-max of each soft distribution (first maximum wins),
        // or the rounded hard label clamped into the vocabulary (NaN -> 0).
        Tensor<T> ids;
        using (new Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            if (softTargets)
            {
                var distributions = Engine.Reshape(target, [batchSize * sequenceLength, vocabSize]);
                ids = Engine.TensorArgMax(distributions, 1).Cast<T>().Reshape([batchSize, sequenceLength]);
            }
            else
            {
                var labels = Engine.Reshape(target, [batchSize, sequenceLength]);
                var rounded = Engine.TensorRound(AiDotNet.Helpers.NanToNumHelper.Apply(Engine, labels, 0.0, double.PositiveInfinity, double.NegativeInfinity));
                ids = Engine.TensorClamp(rounded, NumOps.Zero, NumOps.FromDouble(vocabSize - 1));
            }

            // Shift right: position p reads the token at p - 1, position 0 is start-of-transcript.
            var start = new Tensor<T>([batchSize, 1]);
            start.Fill(NumOps.FromDouble(_tokenizer.StartOfTranscript));
            var previous = new Tensor<T>(Engine.TensorSlice(ids, [0, 0], [batchSize, sequenceLength - 1]).ToArray(), [batchSize, sequenceLength - 1]);
            return Engine.TensorConcatenate(new[] { start, previous }, 1);
        }
    }

    private Tensor<T> CreateStartTokens(int batchSize, int sequenceLength)
    {
        if (sequenceLength < 1)
            throw new ArgumentOutOfRangeException(nameof(sequenceLength), "A token sequence needs at least the start token.");

        // Start-of-transcript in column 0, zeros after it.
        var start = new Tensor<T>([batchSize, 1]);
        start.Fill(NumOps.FromDouble(_tokenizer.StartOfTranscript));
        if (sequenceLength == 1)
            return start;
        return Engine.TensorConcatenate(new[] { start, new Tensor<T>([batchSize, sequenceLength - 1]) }, 1);
    }

    private Tensor<T> EncodeAudio(Tensor<T> melFeatures)
    {
        if (!_useNativeMode)
        {
            if (OnnxEncoder is null)
                throw new InvalidOperationException("Encoder not loaded.");

            // Add batch dimension if needed
            if (melFeatures.Rank == 2)
            {
                melFeatures = new Tensor<T>(melFeatures.ToArray(), [1, melFeatures.Shape[0], melFeatures.Shape[1]]);
            }

            return OnnxEncoder.Run(melFeatures);
        }
        else
        {
            // Native mode: forward through encoder layers
            // Encoder layers are approximately the first half of layers
            // (2 projection + 1 positional + numEncoderLayers * 4 layers per block + 1 final norm)
            var current = melFeatures;
            if (current.Rank == 2)
            {
                current = new Tensor<T>(current.ToArray(), [1, current.Shape[0], current.Shape[1]]);
            }

            for (int i = 0; i < _decoderStartIndex && i < Layers.Count; i++)
            {
                current = Layers[i].Forward(current);
            }
            return current;
        }
    }

    private Tensor<T> ForwardDecoder(Tensor<T> tokens, Tensor<T> encoderOutput)
    {
        if (!_useNativeMode)
        {
            // ONNX mode: create input dictionary with both tokens and encoder output
            var inputs = new Dictionary<string, Tensor<T>>
            {
                ["tokens"] = tokens,
                ["encoder_hidden_states"] = encoderOutput
            };
            var outputs = OnnxDecoder?.Run(inputs);
            return outputs?.Values.FirstOrDefault() ?? tokens;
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

    private (List<long> tokens, double confidence) DecodeTokens(Tensor<T> encoderOutput, string language)
    {
        var tokens = new List<long>();
        var tokenProbabilities = new List<double>();

        // Start with special tokens
        tokens.Add(_tokenizer.StartOfTranscript);
        tokens.Add(_tokenizer.GetLanguageToken(language));

        if (_translate)
        {
            tokens.Add(_tokenizer.TranslateToken);
        }
        else
        {
            tokens.Add(_tokenizer.TranscribeToken);
        }

        // Autoregressive decoding
        for (int step = 0; step < _maxTokens; step++)
        {
            // Create input tensor for decoder
            var tokenTensor = CreateTokenTensor(tokens);

            Tensor<T> logits;
            if (_useNativeMode)
            {
                logits = ForwardDecoder(tokenTensor, encoderOutput);
            }
            else
            {
                if (OnnxDecoder is null)
                    throw new InvalidOperationException("Decoder not loaded.");

                var inputs = new Dictionary<string, Tensor<T>>
                {
                    ["encoder_hidden_states"] = encoderOutput,
                    ["input_ids"] = tokenTensor
                };

                var output = OnnxDecoder.Run(inputs);
                logits = output.Values.First();
            }

            // Get next token and its probability
            var (nextToken, probability) = GetNextTokenWithProbability(logits, tokens.Count - 1);

            if (nextToken == _tokenizer.EndOfText)
            {
                break;
            }

            tokens.Add(nextToken);
            tokenProbabilities.Add(probability);
        }

        // Calculate overall confidence as geometric mean of token probabilities
        double confidence = 1.0;
        if (tokenProbabilities.Count > 0)
        {
            // Use log-sum for numerical stability, then convert back
            double logSum = tokenProbabilities.Sum(p => Math.Log(Math.Max(p, 1e-10)));
            confidence = Math.Exp(logSum / tokenProbabilities.Count);
        }

        return (tokens, confidence);
    }

    internal static (int token, double probability) GetNextTokenWithProbability(Tensor<T> logits, int position)
    {
        // Token selection and confidence use one finite, consistently sanitized row.
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int vocabSize = logits.Shape[^1];
        var row = engine.TensorSlice(logits, [0, position, 0], [1, 1, vocabSize]).Reshape([1, vocabSize]);
        var cleaned = AiDotNet.Helpers.NanToNumHelper.Apply(engine, row, numOps.ToDouble(numOps.MinValue), numOps.ToDouble(numOps.MaxValue), numOps.ToDouble(numOps.MinValue));
        int maxIdx = engine.TensorArgMax(cleaned, 1).ToArray()[0];
        var probabilities = engine.TensorSoftmax(cleaned.Cast<double>(), 1);
        double probability = probabilities.GetFlat(maxIdx);

        return (maxIdx, probability);
    }

    private Tensor<T> CreateTokenTensor(List<long> tokens)
    {
        // Whisper token ids fit in int; one bulk conversion to T.
        var ids = tokens.Select(token => checked((int)token)).ToArray();
        return new Tensor<int>(ids, [1, tokens.Count]).Cast<T>();
    }


    private IReadOnlyDictionary<string, T> ApplySoftmax(Dictionary<string, T> logits)
    {
        var result = new Dictionary<string, T>();
        if (logits.Count == 0)
        {
            return result;
        }

        // One engine softmax over the language logits (max-shifted inside the op)
        var keys = logits.Keys.ToArray();
        var values = new Tensor<T>(logits.Values.ToArray(), [1, keys.Length]);
        var probabilities = Engine.TensorSoftmax(values, 1).ToArray();
        for (int i = 0; i < keys.Length; i++)
        {
            result[keys[i]] = probabilities[i];
        }

        return result;
    }

    /// <summary>
    /// Segments a Whisper token stream into time-aligned text spans by
    /// parsing the timestamp tokens the model emits between transcribed
    /// phrases (Whisper §2.3 — timestamp tokens are interleaved with text
    /// tokens at the <c>TimestampBeginId + n</c> offsets, marking the start
    /// and end of each segment in 20 ms increments).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Token-stream shape: <c>&lt;|startoftranscript|&gt; &lt;|lang|&gt; &lt;|transcribe|&gt;
    /// &lt;|t1|&gt; text1 text1 &lt;|t2|&gt; &lt;|t3|&gt; text2 text2 &lt;|t4|&gt; …
    /// &lt;|endoftext|&gt;</c>, where every pair of timestamp tokens delimits a
    /// segment whose text is the BPE tokens between them.
    /// </para>
    /// </remarks>
    private IReadOnlyList<TranscriptionSegment<T>> ExtractSegments(List<long> tokens, string text)
    {
        var segments = new List<TranscriptionSegment<T>>();

        // Pairs of consecutive timestamp tokens delimit segments. Walk through
        // and accumulate the text-token run between each pair, decoding it
        // back into a string via the tokenizer.
        double? segStart = null;
        var pendingTextTokens = new List<long>();

        foreach (long tok in tokens)
        {
            // Token IDs always come from DecodeTokens internally, but the
            // long->int narrowing is defensive against future callers that
            // pass external token streams (e.g. an external rescorer feeding
            // generated IDs back through ExtractSegments).
            if (tok < int.MinValue || tok > int.MaxValue) continue;
            int tokId = (int)tok;
            if (_tokenizer.IsTimestampToken(tokId))
            {
                double time = _tokenizer.GetTimeFromToken(tokId);
                if (segStart is null)
                {
                    segStart = time;
                    pendingTextTokens.Clear();
                }
                else
                {
                    // End of this segment. Decode the accumulated text tokens.
                    var segText = _tokenizer.Decode(pendingTextTokens);
                    if (!string.IsNullOrWhiteSpace(segText))
                    {
                        segments.Add(new TranscriptionSegment<T>
                        {
                            Text = segText,
                            StartTime = segStart.Value,
                            EndTime = time,
                            Confidence = NumOps.One
                        });
                    }
                    // The closing timestamp may also open the next segment.
                    segStart = time;
                    pendingTextTokens.Clear();
                }
            }
            else if (segStart is not null && !_tokenizer.IsSpecialToken(tokId))
            {
                pendingTextTokens.Add(tok);
            }
        }

        // Flush a trailing segment when the stream ends mid-segment (e.g. the
        // decoder hit max_tokens before a closing timestamp token, or the
        // generation was truncated). Without this the in-flight text gets
        // silently dropped because the close-timestamp branch above never
        // fires for the final segment.
        if (segStart is not null && pendingTextTokens.Count > 0)
        {
            var tailText = _tokenizer.Decode(pendingTextTokens);
            if (!string.IsNullOrWhiteSpace(tailText))
            {
                segments.Add(new TranscriptionSegment<T>
                {
                    Text = tailText,
                    StartTime = segStart.Value,
                    EndTime = _maxAudioLengthSeconds,
                    Confidence = NumOps.One
                });
            }
        }

        // Fallback: when no timestamp tokens were emitted (e.g., decoded with
        // suppress_timestamps), surface the full transcription as one segment
        // spanning the configured maximum audio length.
        if (segments.Count == 0 && !string.IsNullOrWhiteSpace(text))
        {
            segments.Add(new TranscriptionSegment<T>
            {
                Text = text,
                StartTime = 0.0,
                EndTime = _maxAudioLengthSeconds,
                Confidence = NumOps.One
            });
        }

        return segments;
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
