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
/// Three ways to use this class:
/// 1. ONNX Mode: Load pretrained Wav2Vec2 models for fast inference
/// 2. Native Mode: Train your own speech recognition model from scratch
/// 3. Pre-training: Learn from recordings without transcripts, by setting <see cref="Wav2Vec2ModelOptions.Pretraining"/>
///
/// <c>ExtractEmbeddings</c>, <c>ExtractLayerFeatures</c> and <c>ExtractWeightedFeatures</c> return the encoder's
/// representations of a recording, for use in other models.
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
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", "https://arxiv.org/abs/2006.11477", Year = 2020, Authors = "Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, Michael Auli")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 5e-4,
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupFraction = 0.08,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0, MaxGradientNorm = 0,
                Source = "Baevski et al. 2020, Sec. 4.2 (pre-training): Adam, warmup over the first 8% of updates to a peak of 5e-4 for BASE "
                       + "(3e-4 for LARGE), then linear decay. fairseq's wav2vec2_base_librispeech.yaml sets no clip_norm.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-8,
                Schedule = LearningRateSchedulerType.TriStage, WarmupFraction = 0.1, HoldFraction = 0.4, MinLearningRate = 5e-6,
                Phase = TrainingPhase.FineTuning, MaxGradientNorm = 0,
                Source = "The authors' base_960h.yaml (fairseq, examples/wav2vec/config/finetuning): Adam (0.9, 0.98), eps 1e-8, lr 1e-4, "
                       + "tri-stage phases 0.1/0.4/0.5, warmup from 0.01 of the peak and exponential decay to 0.05.")]
public partial class Wav2Vec2Model<T> : AudioNeuralNetworkBase<T>, ISpeechRecognizer<T>, IAudioFoundationModel<T>,
    ITrainingObjectiveProvider<T>
{
    private readonly Wav2Vec2ModelOptions _options;

    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX models (false).
    /// </summary>
    private bool _useNativeMode;

    #endregion

    #region Native Mode Fields

    // The shared wav2vec 2.0 network with its CTC head (transformers' Wav2Vec2ForCTC).
    private Audio.Foundations.Wav2Vec2CtcStack<T>? _stack;

    /// <inheritdoc />
    /// <remarks>True when the encoder's LayerDrop is positive: a skipped layer is not stepped that step.</remarks>
    private protected override bool TrainingForwardSkipsLayersPerStep => Encoder is { } encoder && encoder.Configuration.LayerDrop > 0;

    // Pre-training's network (transformers' Wav2Vec2ForPreTraining): an encoder of its own and the quantizer, no CTC head.
    private Audio.Foundations.Wav2Vec2Network<T>? _pretrainingEncoder;
    private Audio.Foundations.Wav2Vec2Pretraining<T>? _pretraining;

    private Audio.Foundations.Wav2Vec2Network<T>? Encoder => _stack?.Network ?? _pretrainingEncoder;

    /// <summary>The loss terms of the last pre-training step.</summary>
    internal (double Contrastive, double Diversity, double FeaturePenalty) LastPretrainingLosses { get; private set; }

    private readonly Random _random;

    #endregion

    #region Shared Fields

    /// <summary>
    /// Optimizer for training (unused in ONNX mode).
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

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
    public override double MaxGradNormValue => _options?.MaxGradNorm ?? 0.0;

    /// <inheritdoc />
    public int EmbeddingDimension => _options.HiddenDim;

    /// <inheritdoc />
    public int NumLayers => _options.NumTransformerLayers;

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
        _optimizer = optimizer
            ?? (_options.Pretraining is { } objective
                ? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: objective.LearningRate)
                : PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, phase: TrainingPhase.FineTuning,
            learningRateOverride: _options.LearningRate,
            learningRateSchedulerOverride: FineTuningSchedule(_options.LearningRate,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>().MaxIterations)));
        _lossFunction = lossFunction ?? new CTCLoss<T>(numClasses: _vocabSize, blankIndex: 0);

        InitializeNativeLayers();
    }

    internal static TriStageScheduler FineTuningSchedule(double peak, int steps)
        => TriStageScheduler.FromFractions(peak, steps, 0.1, 0.4,
            initialScale: 0.01, finalScale: 0.05, exponentialDecay: true);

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
        if (_options.Pretraining is { } objective)
        {
            var layers = new List<LayerBase<T>>();
            _pretrainingEncoder = new Audio.Foundations.Wav2Vec2Network<T>(Engine, layers, _options.ToConfiguration());
            _pretraining = new Audio.Foundations.Wav2Vec2Pretraining<T>(Engine, layers, objective.ToConfiguration(), _options.FeatureEncoderDim, _options.HiddenDim);
            var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
            _pretrainingEncoder.InitializeLikeReference(random);
            _pretraining.InitializeLikeReference(random);
            Layers.Clear();
            Layers.AddRange(layers);
            return;
        }

        _stack = new Audio.Foundations.Wav2Vec2CtcStack<T>(Engine, _options.ToConfiguration(), _vocabSize, _options.Seed ?? 42);
        Layers.Clear();
        Layers.AddRange(_stack.Layers);
    }

    /// <summary>Loads a transformers <c>Wav2Vec2ForCTC</c> state dict (<c>wav2vec2.*</c> and <c>lm_head.*</c>), or a
    /// <c>Wav2Vec2ForPreTraining</c> one when <see cref="Wav2Vec2ModelOptions.Pretraining"/> is set.</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read));

    /// <summary>Loads a bare transformers Wav2Vec2Model checkpoint for embedding extraction.</summary>
    /// <param name="read">Reads unprefixed encoder tensors by name and shape.</param>
    /// <remarks>The CTC and pretraining heads retain their existing weights.</remarks>
    public void LoadEncoderWeights(Func<string, int[], double[]> read)
    {
        ThrowIfDisposed();
        var encoder = Encoder ?? throw new InvalidOperationException("Weights load into the native network.");
        encoder.LoadTorchWeights(read);
    }

    /// <summary>Loads a transformers <c>Wav2Vec2ForCTC</c> state dict straight from <paramref name="source"/>.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        if (_pretraining is not null && _pretrainingEncoder is not null)
        {
            _pretrainingEncoder.LoadTorchWeights(source.WithPrefix("wav2vec2."));
            _pretraining.LoadTorchWeights(source);
            return;
        }

        if (_stack is null) throw new InvalidOperationException("Weights load into the native network.");
        _stack.LoadTorchWeights(source, "wav2vec2.");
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
        if (_options.Pretraining is not null)
            throw new NotSupportedException("A model built with Pretraining options learns representations and has no transcription head. Leave Pretraining unset to transcribe.");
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

    #region IAudioFoundationModel Implementation

    /// <inheritdoc />
    /// <remarks>The last encoder layer's representations, <c>[frames, HiddenDim]</c> for a waveform (batched input keeps
    /// its batch axis). In ONNX mode, the file's own output, so export the encoder without its head.</remarks>
    public Tensor<T> ExtractEmbeddings(Tensor<T> audio)
    {
        ThrowIfDisposed();
        if (!_useNativeMode) return Predict(audio);
        var waveform = PreprocessAudio(audio);
        return Unbatch(audio, Encode(waveform).Hidden);
    }

    /// <inheritdoc />
    public Task<Tensor<T>> ExtractEmbeddingsAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
        => Task.Run(() => ExtractEmbeddings(audio), cancellationToken);

    /// <inheritdoc />
    /// <remarks>Layer <c>i</c>'s output (negative indices count from the last).</remarks>
    public Tensor<T> ExtractLayerFeatures(Tensor<T> audio, int layerIndex = -1)
    {
        ThrowIfDisposed();
        int target = layerIndex < 0 ? NumLayers + layerIndex : layerIndex;
        if (target < 0 || target >= NumLayers)
            throw new ArgumentOutOfRangeException(nameof(layerIndex),
                $"Layer index {layerIndex} is out of range. Valid range: [{-NumLayers}, {NumLayers - 1}].");
        var waveform = PreprocessAudio(audio);
        return Unbatch(audio, EncoderLayer(Encode(waveform), target));
    }

    /// <inheritdoc />
    /// <remarks>The encoder layers' outputs, each times its weight, added up; equal weights when none are given.</remarks>
    public Tensor<T> ExtractWeightedFeatures(Tensor<T> audio, T[]? layerWeights = null)
    {
        ThrowIfDisposed();
        if (layerWeights is not null && layerWeights.Length != NumLayers)
            throw new ArgumentException($"Give one weight per encoder layer ({NumLayers}).", nameof(layerWeights));
        var waveform = PreprocessAudio(audio);
        var output = Encode(waveform);
        T Weight(int layer) => layerWeights is null ? NumOps.FromDouble(1.0 / NumLayers) : layerWeights[layer];
        var sum = Engine.TensorMultiplyScalar(EncoderLayer(output, 0), Weight(0));
        for (int i = 1; i < NumLayers; i++)
            sum = Engine.TensorAdd(sum, Engine.TensorMultiplyScalar(EncoderLayer(output, i), Weight(i)));
        return Unbatch(audio, sum);
    }

    // State zero is the positional embedding. Stable-layer-norm encoders normalize the final
    // layer after recording its state, so Hidden is the representation exposed to the head.
    private Tensor<T> EncoderLayer(Audio.Foundations.Wav2Vec2Network<T>.Output output, int index)
        => index == NumLayers - 1 ? output.Hidden : output.LayerStates[index + 1];

    private Audio.Foundations.Wav2Vec2Network<T>.Output Encode(Tensor<T> waveform)
    {
        if (Encoder is null) throw new NotSupportedException("An ONNX file gives only its own output; layer features need the native network.");
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Encoder.Forward(Encoder.PadToReceptiveField(waveform), training: false, _random);
    }

    private Tensor<T> Unbatch(Tensor<T> waveform, Tensor<T> x)
        => waveform.Rank == 1 ? Engine.Reshape(x, new[] { x.Shape[1], x.Shape[2] }) : x;

    #endregion

    #region Pre-training

    /// <summary>
    /// One self-supervised step (Baevski et al. 2020, Sec. 3.2 and 4.2): spans of the latent features are masked, and the
    /// model learns to pick each masked step's quantized latent out of distractors, with the codebook diversity loss and
    /// the feature encoder's activation penalty. It reads no target.
    /// </summary>
    private bool Pretrain(Tensor<T> input)
    {
        if (Encoder is null || _pretraining is null) throw new InvalidOperationException("The native network is not initialized.");
        var network = Encoder;
        var pretraining = _pretraining;
        var waveformShape = input.Rank == 1 ? new[] { 1, input.Length }
            : input.Rank == 2 ? input.Shape.ToArray() : new[] { input.Shape[0], input.Length / input.Shape[0] };
        int batch = waveformShape[0], frames = network.Frames(waveformShape[1]);
        var stepMask = pretraining.Configuration.MaskProbability > 0
            ? network.DrawPretrainingMask(batch, frames, pretraining.Configuration.MaskProbability, _random)
            : new bool[batch, frames];
        var stepNegatives = pretraining.SampleNegatives(stepMask, _random);
        using var outputs = AiDotNet.Tensors.Engines.Autodiff.RetainedOutputCapture<T>.Begin();
        TrainWithCustomObjective(input, input, (stepInput, _) =>
        {
            var output = network.Forward(stepInput, training: true, _random, mask: stepMask,
                featureGradientScale: pretraining.Configuration.FeatureGradientScale);
            var losses = pretraining.Loss(output, stepNegatives, training: true, _random);
            if (AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>())
            {
                AiDotNet.Tensors.Engines.Autodiff.GradientRecording.RetainOutput(
                    "wav2vec2-contrastive", Engine.TensorAddScalar(Engine.StopGradient(losses.Contrastive), NumOps.Zero));
                AiDotNet.Tensors.Engines.Autodiff.GradientRecording.RetainOutput(
                    "wav2vec2-diversity", Engine.TensorAddScalar(Engine.StopGradient(losses.Diversity), NumOps.Zero));
                AiDotNet.Tensors.Engines.Autodiff.GradientRecording.RetainOutput(
                    "wav2vec2-feature-penalty", Engine.TensorAddScalar(Engine.StopGradient(losses.FeaturePenalty), NumOps.Zero));
            }
            return losses.Total;
        }, _optimizer);
        outputs.Complete();
        LastPretrainingLosses = (
            NumOps.ToDouble(outputs.Get("wav2vec2-contrastive")[0]),
            NumOps.ToDouble(outputs.Get("wav2vec2-diversity")[0]),
            NumOps.ToDouble(outputs.Get("wav2vec2-feature-penalty")[0]));
        pretraining.AfterUpdate();
        return true;
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind
        => _options.Pretraining is null ? TrainingObjectiveKind.Supervised : TrainingObjectiveKind.SelfSupervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>Pre-training is scored without dropout, with a mask and distractors drawn from a fixed seed, so the score
    /// depends only on the input and the weights. Transcription is scored as it is trained: label ids by the CTC loss
    /// of the rule below, any other target by the model's loss function.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        if (Encoder is null) throw new InvalidOperationException("The native network is not initialized.");
        if (_pretraining is null)
        {
            var logits = PredictCore(input);
            return (LearningRuleTakesStep(input, target)
                ? TranscriptLoss(logits, Transcripts(input, target))
                : LossFunction.ComputeTapeLoss(logits, target))[0];
        }
        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 2);
        var waveform = PreprocessAudio(input);
        if (waveform.Rank == 1) waveform = Engine.Reshape(waveform, new[] { 1, waveform.Length });
        int batch = waveform.Shape[0], frames = Encoder.Frames(waveform.Shape[1]);
        double rate = _pretraining.Configuration.MaskProbability;
        var mask = rate > 0 ? Encoder.DrawPretrainingMask(batch, frames, rate, random) : new bool[batch, frames];
        var output = Encoder.Forward(waveform, training: false, random, mask: mask);
        return _pretraining.Loss(output, _pretraining.SampleNegatives(mask, random), training: false, random).Total[0];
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
    private int FrameStep => Encoder?.Configuration.ConvStrides.Aggregate(1, (product, stride) => product * stride) ?? 320;

    // The logits [frames, vocabulary] of one 16 kHz recording, window by window (transformers' chunk_iter and
    // rescale_stride, with a stride of a sixth of the window at each side).
    internal Tensor<T> WindowedLogits(Tensor<T> waveform)
    {
        if (_options.MaxAudioLengthSeconds < 1)
            throw new InvalidOperationException("MaxAudioLengthSeconds must be at least 1: a recording is read in windows of that length.");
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

    // CTC logits: [frames, vocab] for a waveform [samples], [batch, frames, vocab] for [batch, samples].
    // A pre-training model has no head and returns the representations, one HiddenDim-wide row per frame.
    private Tensor<T> RunModel(Tensor<T> waveform, bool training = false)
    {
        if (_pretrainingEncoder is not null) return Unbatch(waveform, _pretrainingEncoder.Forward(waveform, training, _random).Hidden);
        if (_stack is null) throw new InvalidOperationException("The native network is not initialized.");
        return _stack.Run(waveform, training, _random, training && _options.FreezeFeatureEncoder, _options.FinalDropout);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
        => RunModel(PreprocessAudio(input), training: IsTrainingMode);

    /// <inheritdoc />
    // Supervised models with ordinary prediction inputs use this path for epoch selection.
    // A transcript row is a sequence of ids, not a per-frame target for the generic loss.
    private protected override T HeldOutObjective(Tensor<T> input, Tensor<T> target, ILossFunction<T> loss)
        => !LearningRuleTakesStep(input, target) ? base.HeldOutObjective(input, target, loss)
            : _pretraining is not null ? ((ITrainingObjectiveProvider<T>)this).EvaluateTrainingObjective(input, target)
            : EvaluateOnTrainingForward(input, logits => TranscriptLoss(logits, Transcripts(input, target)));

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
        if (_pretraining is not null) return Pretrain(PreprocessAudio(input));
        if (!_useNativeMode || _stack is null || target.Rank != input.Rank || target.Rank > 2) return false;
        // Decode label IDs outside the trace. The labels are host-side metadata for CTC.
        var labels = Transcripts(input, target);
        TrainWithCustomLossCore(input, logits => TranscriptLoss(logits, labels), _optimizer,
            clipCustomObjective: EffectiveMaxGradNormValue > 0.0);
        return true;
    }

    // The label ids of every row, without the padding.
    private int[][] Transcripts(Tensor<T> input, Tensor<T> target)
    {
        int rows = target.Rank == 1 ? 1 : target.Shape[0];
        if (input.Rank == 2 && input.Shape[0] != rows)
            throw new ArgumentException($"The CTC targets have {rows} rows for {input.Shape[0]} waveforms.", nameof(target));
        int perRow = target.Length / rows;
        // Label ids are rounded in bulk, so a float code such as 1.9999999 reads as label 2.
        int[] ids = Engine.TensorRound(target).Cast<int>().ToArray();
        foreach (int label in ids)
            if (label == 0 || label >= _vocabSize)
                throw new ArgumentException($"CTC label {label} is the blank or outside the {_vocabSize}-symbol vocabulary.", nameof(target));
        return Enumerable.Range(0, rows).Select(r => ids.Skip(r * perRow).Take(perRow).Where(id => id > 0).ToArray()).ToArray();
    }

    // The mean CTC loss of the utterances.
    private Tensor<T> TranscriptLoss(Tensor<T> logits, int[][] labels)
    {
        int rows = labels.Length;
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
    }

    /// <inheritdoc />
    // The condition under which the rule above takes the step.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> target)
        => _pretraining is not null || (_useNativeMode && _stack is not null && target.Rank == input.Rank && target.Rank <= 2);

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
        if (declared != AiDotNet.Models.Parameters.ParameterSlotRole.Trainable || !_options.FreezeFeatureEncoder || _stack is null)
            return declared;
        return _stack.IsFeatureEncoderLayer(Layers[layerIndex])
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
