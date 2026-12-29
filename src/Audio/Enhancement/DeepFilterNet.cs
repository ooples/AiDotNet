using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// DeepFilterNet - State-of-the-art deep filtering network for speech enhancement.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DeepFilterNet is a hybrid time-frequency domain model that combines:
/// - ERB (Equivalent Rectangular Bandwidth) filterbank for perceptually-motivated processing
/// - Deep filtering in the complex STFT domain for fine-grained enhancement
/// - Efficient architecture with grouped convolutions for real-time processing
/// </para>
/// <para>
/// <b>For Beginners:</b> DeepFilterNet is like having an intelligent audio engineer
/// that can separate speech from background noise in real-time. It's particularly
/// effective because it processes audio the way humans perceive sound - focusing
/// more on frequencies that matter for understanding speech.
///
/// The model works by:
/// 1. Converting audio to a time-frequency representation (spectrogram)
/// 2. Applying learned filters to suppress noise while preserving speech
/// 3. Reconstructing clean audio from the enhanced spectrogram
///
/// Usage:
/// <code>
/// // ONNX mode for inference
/// var model = new DeepFilterNet&lt;float&gt;(architecture, "deepfilternet.onnx");
/// var cleanAudio = model.Enhance(noisyAudio);
///
/// // Native mode for training
/// var model2 = new DeepFilterNet&lt;float&gt;(architecture, hiddenDim: 96);
/// model2.Train(noisyAudio, cleanAudio);
/// </code>
/// </para>
/// <para>
/// Reference: "DeepFilterNet: A Low Complexity Speech Enhancement Framework for
/// Full-Band Audio based on Deep Filtering" by Schröter et al., ICASSP 2022
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Enhancement)]
[ModelTask(ModelTask.Denoising)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band Audio Based on Deep Filtering", "https://arxiv.org/abs/2110.05588", Year = 2022, Authors = "Hendrik Schröter, Alberto N. Escalante-B., Tobias Rosenkranz, Andreas Maier")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, ReferenceBatchSize = 32,
                Source = "Schroeter et al. 2021: Adam with an initial learning rate of 1e-3 and a batch size of 32 over 30 epochs.")]
public partial class DeepFilterNet<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    private readonly DeepFilterNetOptions _options;

    #region Model Architecture Parameters

    /// <summary>
    /// Number of ERB (Equivalent Rectangular Bandwidth) bands.
    /// </summary>
    private readonly int _numErbBands;

    /// <summary>
    /// Hidden dimension for the encoder/decoder.
    /// </summary>
    private readonly int _hiddenDim;

    /// <summary>
    /// Number of DeepFilter coefficients per frequency bin.
    /// </summary>
    private readonly int _dfOrder;

    /// <summary>
    /// Number of frequency bins to apply deep filtering.
    /// </summary>
    private readonly int _dfBins;

    /// <summary>
    /// Number of GRU layers in the enhancement network.
    /// </summary>
    private readonly int _numGruLayers;

    /// <summary>
    /// Convolution kernel size for feature extraction.
    /// </summary>

    /// <summary>
    /// FFT size for STFT analysis.
    /// </summary>
    private readonly int _fftSize;

    /// <summary>
    /// Hop size for STFT.
    /// </summary>
    private readonly int _hopSize;

    /// <summary>
    /// Lookahead frames for causal processing.
    /// </summary>
    private readonly int _lookahead;

    #endregion

    #region Network Layers

    /// <summary>
    /// ERB encoder layers.
    /// </summary>
    private readonly List<ILayer<T>> _erbEncoder = [];

    /// <summary>
    /// Deep filtering layers.
    /// </summary>
    private readonly List<ILayer<T>> _dfLayers = [];

    /// <summary>
    /// GRU layers for temporal modeling.
    /// </summary>
    private readonly List<ILayer<T>> _gruLayers = [];

    /// <summary>
    /// Decoder layers for reconstruction.
    /// </summary>
    private readonly List<ILayer<T>> _decoder = [];

    /// <summary>
    /// Gain estimation layer.
    /// </summary>
    private ILayer<T>? _gainLayer;

    #endregion

    #region ONNX Mode Fields

    // ONNX model is inherited from AudioNeuralNetworkBase<T>.OnnxModel

    #endregion

    #region STFT

    private readonly ShortTimeFourierTransform<T> _stft;

    /// <summary>
    /// Cached complex STFT from preprocessing, used for audio reconstruction.
    /// </summary>
    [Scratch]
    private Tensor<Complex<T>>? _cachedComplexStft;

    // Cached constants for the differentiable STFT/ERB pipeline (built lazily once numFreqs is known).
    // These are non-trainable leaf tensors, so building them with scalar fills is fine — only the
    // OPERATIONS wiring trainable params to the loss must be tape-tracked IEngine ops.
    [Buffer]
    private Tensor<T>? _analysisWindow;   // Hann window [frameLen]
    [Buffer]
    private Tensor<T>? _erbPoolMatrix;    // [numFreqs, numErbBands]  magnitude -> ERB-band pooling
    [Buffer]
    private Tensor<T>? _erbExpandMatrix;  // [numErbBands, numFreqs]  ERB-band gain -> per-bin gain
    private int _cachedNumFreqs = -1;
    private bool _lazyShapesWarmed;

    #endregion

    #region Training State

    /// <summary>
    /// Loss function for training.
    /// </summary>
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Optimizer for training.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    #endregion

    #region IAudioEnhancer Properties

    /// <inheritdoc/>
    public int NumChannels { get; protected set; } = 1;

    /// <inheritdoc/>
    public double EnhancementStrength { get; set; } = 1.0;

    /// <inheritdoc/>
    public int LatencySamples => _hopSize * _lookahead;

    #endregion

    #region Public Properties

    /// <summary>
    /// Gets whether this network supports training.
    /// </summary>
    public override bool SupportsTraining => !IsOnnxMode;

    // IsOnnxMode is inherited from AudioNeuralNetworkBase<T>

    /// <summary>
    /// Gets the number of ERB bands used.
    /// </summary>
    public int NumErbBands => _numErbBands;

    /// <summary>
    /// Gets the deep filter order.
    /// </summary>
    public int DfOrder => _dfOrder;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a DeepFilterNet model with default configuration for native training mode.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a DeepFilterNet with sensible defaults
    /// (48kHz sample rate, 32 ERB bands, 96-dim hidden). Train on your own noisy/clean audio pairs.</para>
    /// </remarks>
    public DeepFilterNet()
        : this(CreateDefaultArchitecture())
    {
    }

    private static NeuralNetworkArchitecture<T> CreateDefaultArchitecture()
    {
        return new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 481,   // fftSize/2 + 1 = 960/2 + 1
            outputSize: 481);
    }

    /// <summary>
    /// Creates a DeepFilterNet model for ONNX inference.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="modelPath">Path to the ONNX model file.</param>
    /// <param name="sampleRate">Audio sample rate in Hz. Default is 48000.</param>
    /// <param name="fftSize">FFT size for STFT. Default is 960.</param>
    /// <param name="hopSize">Hop size for STFT. Default is 480.</param>
    /// <param name="onnxOptions">Optional ONNX runtime options.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor when you have a pre-trained
    /// DeepFilterNet model in ONNX format. This is the fastest way to get started
    /// with speech enhancement.
    ///
    /// Example:
    /// <code>
    /// var model = new DeepFilterNet&lt;float&gt;(
    ///     architecture,
    ///     "deepfilternet3.onnx",
    ///     sampleRate: 48000);
    ///
    /// var cleanAudio = model.Enhance(noisyAudio);
    /// </code>
    /// </para>
    /// </remarks>
    public DeepFilterNet(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        DeepFilterNetOptions? options = null,
        OnnxModelOptions? onnxOptions = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new DeepFilterNetOptions();
        Options = _options;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Model file not found: {modelPath}");

        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        SampleRate = _options.SampleRate;
        _fftSize = _options.FftSize;
        _hopSize = _options.HopSize;
        _numErbBands = _options.NumErbBands;
        _hiddenDim = _options.HiddenDim;
        _dfOrder = _options.DfOrder;
        _dfBins = _options.DfBins;
        _numGruLayers = _options.NumGruLayers;
        _lookahead = _options.Lookahead;
        // Load ONNX model
        OnnxModel = new OnnxModel<T>(modelPath, onnxOptions);

        // Default loss function (MSE is standard for speech enhancement)
        _lossFunction = new MeanSquaredErrorLoss<T>();

        int nFft = NextPowerOfTwo(_fftSize);
        _stft = new ShortTimeFourierTransform<T>(nFft: nFft, hopLength: _hopSize,
            windowLength: _fftSize <= nFft ? _fftSize : null);
    }

    /// <summary>
    /// Creates a DeepFilterNet model for native training and inference.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="sampleRate">Audio sample rate in Hz. Default is 48000.</param>
    /// <param name="numErbBands">Number of ERB bands. Default is 32.</param>
    /// <param name="hiddenDim">Hidden dimension. Default is 96.</param>
    /// <param name="dfOrder">Deep filter order. Default is 5.</param>
    /// <param name="dfBins">Number of DF bins. Default is 96.</param>
    /// <param name="numGruLayers">Number of GRU layers. Default is 2.</param>
    /// <param name="fftSize">FFT size. Default is 960.</param>
    /// <param name="hopSize">Hop size. Default is 480.</param>
    /// <param name="lookahead">Lookahead frames. Default is 2.</param>
    /// <param name="optimizer">Optimizer for training. If null, Adam is used.</param>
    /// <param name="lossFunction">Loss function. If null, multi-resolution STFT loss is used.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor when you want to train
    /// DeepFilterNet from scratch or fine-tune on your own data.
    ///
    /// Key parameters:
    /// - numErbBands: More bands = better frequency resolution but slower
    /// - hiddenDim: Larger = more capacity but more computation
    /// - dfOrder: Higher order = better noise suppression but more latency
    ///
    /// Example:
    /// <code>
    /// var model = new DeepFilterNet&lt;float&gt;(
    ///     architecture,
    ///     sampleRate: 48000,
    ///     hiddenDim: 96,
    ///     numGruLayers: 2);
    ///
    /// // Train on noisy/clean audio pairs
    /// model.Train(noisyAudio, cleanAudio);
    /// </code>
    /// </para>
    /// </remarks>
    public DeepFilterNet(
        NeuralNetworkArchitecture<T> architecture,
        DeepFilterNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new DeepFilterNetOptions();
        _options.Validate();
        Options = _options;
        SampleRate = _options.SampleRate;
        _numErbBands = _options.NumErbBands;
        _hiddenDim = _options.HiddenDim;
        _dfOrder = _options.DfOrder;
        _dfBins = _options.DfBins;
        _numGruLayers = _options.NumGruLayers;
        _fftSize = _options.FftSize;
        _hopSize = _options.HopSize;
        _lookahead = _options.Lookahead;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);

        int nFft = NextPowerOfTwo(_fftSize);
        _stft = new ShortTimeFourierTransform<T>(nFft: nFft, hopLength: _hopSize,
            windowLength: _fftSize <= nFft ? _fftSize : null);

        InitializeNativeLayers();
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes native layers for training mode.
    /// </summary>
    private void InitializeNativeLayers()
    {
        var layers = (Architecture.Layers != null && Architecture.Layers.Count > 0)
            ? Architecture.Layers.ToList()
            : LayerHelper<T>.CreateDeepFilterNetLayers(
                numErbBands: _numErbBands, hiddenDim: _hiddenDim,
                numGruLayers: _numGruLayers, dfBins: _dfBins, dfOrder: _dfOrder).ToList();

        Layers.Clear();
        Layers.AddRange(layers);
        DistributeLayersIntoSubLists();
    }

    /// <summary>
    /// (Re)populates the role sub-lists (<see cref="_erbEncoder"/>, <see cref="_gruLayers"/>,
    /// <see cref="_dfLayers"/>, <see cref="_gainLayer"/>, <see cref="_decoder"/>) from the current
    /// <see cref="NeuralNetworkBase{T}.Layers"/> list. Idempotent. Called from InitializeLayers AND at
    /// the start of the forward pass: deserialize / DeepCopy REPLACES the Layers list with fresh layer
    /// objects, so the sub-lists (captured at construction) would otherwise point at stale, pre-copy
    /// layers — making a clone compute from un-restored weights while GetParameters (which walks Layers)
    /// reports the restored ones (the Clone_ShouldProduceIdenticalOutput divergence).
    /// </summary>
    private void DistributeLayersIntoSubLists()
    {
        _erbEncoder.Clear();
        _gruLayers.Clear();
        _dfLayers.Clear();
        _decoder.Clear();
        _gainLayer = null;

        // Split the flat Layers list back into role sub-lists using the SAME segment counts the factory
        // (LayerHelper.CreateDeepFilterNetLayers) emitted them in, so the two can't drift silently.
        var layers = Layers;
        int idx = 0;
        for (int i = 0; i < LayerHelper<T>.DeepFilterNetErbEncoderLayers && idx < layers.Count; i++)
            _erbEncoder.Add(layers[idx++]);
        for (int i = 0; i < _numGruLayers && idx < layers.Count; i++)
            _gruLayers.Add(layers[idx++]);
        for (int i = 0; i < LayerHelper<T>.DeepFilterNetDeepFilterLayers && idx < layers.Count; i++)
            _dfLayers.Add(layers[idx++]);
        for (int i = 0; i < LayerHelper<T>.DeepFilterNetGainLayers && idx < layers.Count; i++)
            _gainLayer = layers[idx++];                                   // Gain estimation
        while (idx < layers.Count)                                        // Decoder: Dense + Norm + Activation
            _decoder.Add(layers[idx++]);
    }

    #endregion

    #region IAudioEnhancer Implementation

    /// <inheritdoc/>
    public Tensor<T> Enhance(Tensor<T> audio)
    {
        return Predict(audio);
    }

    /// <inheritdoc/>
    public Tensor<T> EnhanceWithReference(Tensor<T> audio, Tensor<T> reference)
    {
        // DeepFilterNet doesn't use reference signal (not for echo cancellation)
        return Enhance(audio);
    }

    /// <inheritdoc/>
    public Tensor<T> ProcessChunk(Tensor<T> audioChunk)
    {
        // For streaming, maintain state across chunks
        return Enhance(audioChunk);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        base.ResetState();
        // Reset GRU hidden states for streaming
        foreach (var layer in _gruLayers)
        {
            if (layer is GRULayer<T> gru)
            {
                gru.ResetState();
            }
        }
    }

    /// <inheritdoc/>
    public void EstimateNoiseProfile(Tensor<T> noiseOnlyAudio)
    {
        // DeepFilterNet doesn't require explicit noise estimation
        // It learns to separate speech from noise implicitly
    }

    #endregion

    #region AudioNeuralNetworkBase Implementation

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        // Compute complex STFT
        var complexStft = ComputeSTFT(rawAudio);

        // Cache complex STFT for reconstruction
        _cachedComplexStft = complexStft;

        // Compute ERB features from magnitude
        var erbFeatures = ComputeErbFeatures(complexStft);

        return erbFeatures;
    }

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        // Apply deep filtering and reconstruct audio
        return ReconstructAudio(modelOutput);
    }

    #endregion

    #region NeuralNetworkBase Implementation

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (IsOnnxMode && OnnxModel is not null)
        {
            var preprocessed = PreprocessAudio(input);
            return PostprocessOutput(OnnxModel.Run(preprocessed));
        }

        // Native path: end-to-end differentiable enhancement (same graph training back-props through).
        return EnhanceAudio(input);
    }

    /// <summary>
    /// Training forward used by the transparent-autodiff training path
    /// (<see cref="NeuralNetworkBase{T}.TrainWithTape(Tensor{T}, Tensor{T}, IGradientBasedOptimizer{T, Tensor{T}, Tensor{T}})"/>):
    /// the ERB encoder → GRU → deep-filter/gain stack composed with the SAME tape-aware
    /// <c>IEngine</c> layer ops as inference, so gradients flow to every trainable layer automatically.
    /// The (fixed, non-trainable) STFT/ERB preprocessing is applied by <see cref="Train"/> before this
    /// runs, so the tape only spans the learnable graph.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => EnhanceAudio(input);

    /// <summary>
    /// Resolves every lazy layer's input dimension by running ONE dummy pass through the REAL
    /// enhancement graph. The base implementation walks the flat <see cref="NeuralNetworkBase{T}.Layers"/>
    /// list feeding the raw-audio architecture shape sequentially, which is wrong here: the layers
    /// actually consume ERB features at shape [1, T, numErbBands], not the waveform. Without correct
    /// resolution, post-deserialize <c>SetParameters</c> silently skips the still-unresolved layers and
    /// the clone/round-trip loses trained weights (issue #1221 class — Clone_* tests).
    /// </summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_lazyShapesWarmed) return;
        _lazyShapesWarmed = true; // set first so any reentrancy is a no-op
        if (IsOnnxMode) return;

        // A few frames' worth of silence is enough to establish every layer's input width.
        int len = _fftSize + 4 * _hopSize;
        var dummy = new Tensor<T>([len]);
        bool wasTraining = IsTrainingMode;
        if (wasTraining) SetTrainingMode(false);
        try { _ = EnhanceAudio(dummy); }
        catch { /* best-effort; a genuine forward failure surfaces on the real Train/Predict */ }
        finally { if (wasTraining) SetTrainingMode(true); }
    }

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Version = "1.0.0",
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumErbBands", _numErbBands },
                { "HiddenDim", _hiddenDim },
                { "DfOrder", _dfOrder },
                { "DfBins", _dfBins },
                { "NumGruLayers", _numGruLayers },
                { "FftSize", _fftSize },
                { "HopSize", _hopSize },
                { "SampleRate", SampleRate },
                { "IsOnnxMode", IsOnnxMode }
            }
        };
    }

    #endregion

    #region Private Methods

    /// <summary>
    /// Forward pass through native layers.
    /// </summary>
    private int FrameLen => _fftSize;
    private int NFft => NextPowerOfTwo(_fftSize);
    private int NumFreqs => NFft / 2 + 1;

    /// <summary>
    /// End-to-end DIFFERENTIABLE speech-enhancement forward, composed ENTIRELY of tape-aware
    /// <see cref="IEngine"/> ops so the framework's transparent autograd propagates the loss back to
    /// every trainable layer (the previous <c>Tensor&lt;Complex&lt;T&gt;&gt;</c> STFT / scalar-loop
    /// reconstruction severed the tape and was non-differentiable). Pipeline (DeepFilterNet, Schröter
    /// et al. 2022): STFT → ERB features → ERB encoder → GRU stack → decoder → {ERB gains, deep-filter
    /// coefficients} → apply gains (all bins) + complex deep filter (low bins) → inverse STFT → audio.
    /// </summary>
    private Tensor<T> EnhanceAudio(Tensor<T> audio)
    {
        // Deterministic, stateless full-utterance forward: reset the GRUs' streaming hidden state so a
        // single Predict/Train call processes the whole sequence from a clean state. Without this the
        // GRU state persists across calls, so the same input yields slightly different outputs run to
        // run (breaks Clone_ShouldProduceIdenticalOutput). Streaming inference uses ProcessChunk.
        // Re-sync the role sub-lists from Layers: a deserialized / cloned instance has a fresh Layers
        // list, and the sub-lists captured at construction would otherwise reference stale pre-copy
        // layers (see DistributeLayersIntoSubLists).
        if (_erbEncoder.Count == 0 || !ReferenceEquals(_erbEncoder[0], Layers.Count > 0 ? Layers[0] : null))
            DistributeLayersIntoSubLists();

        foreach (var layer in _gruLayers)
            if (layer is GRULayer<T> gru) gru.ResetState();

        int outLen = audio.Length;
        var spectrum = StftDifferentiable(audio);          // [T, numFreqs*2] interleaved re/im
        int numFrames = spectrum.Shape[0];
        var (re, im) = SplitComplex(spectrum, numFrames);  // each [T, numFreqs]

        var erb = ErbFeatures(re, im);                     // [T, numErbBands]

        // Learnable stack (all tape-aware layer.Forward). Every trainable layer is on the path from
        // the ERB features to the enhanced spectrum, so each receives a gradient. The GRUs need an
        // explicit batch axis and return sequences, so run the stack as [1, T, F] and squeeze the
        // per-frame gain / deep-filter heads back to [T, F] for the spectral application.
        var x = Engine.Reshape(erb, [1, numFrames, _numErbBands]); // [1, T, numErbBands]
        foreach (var layer in _erbEncoder) x = layer.Forward(x);
        foreach (var layer in _gruLayers) x = layer.Forward(x);
        foreach (var layer in _decoder) x = layer.Forward(x);
        var h = x;                                          // [1, T, hiddenDim]

        var gainLayer = _gainLayer
            ?? throw new InvalidOperationException("Gain layer has not been initialized.");
        var gainsRaw = gainLayer.Forward(h);                                    // [1, T, numErbBands]
        var gains = Engine.TensorSigmoid(Engine.Reshape(gainsRaw, [numFrames, _numErbBands])); // [T, numErbBands]

        var dfHidden = h;
        foreach (var layer in _dfLayers) dfHidden = layer.Forward(dfHidden);    // [1, T, dfBins*dfOrder*2]
        var dfInput = Engine.Reshape(dfHidden, [numFrames, _dfBins * _dfOrder * 2]); // [T, dfBins*dfOrder*2]

        // Apply ERB-band gains to every frequency bin (band gain broadcast to its bins via a matmul).
        EnsureErbMatrices();
        var gainPerBin = Engine.TensorMatMul(gains, (_erbExpandMatrix ?? throw new InvalidOperationException("_erbExpandMatrix is null where it is required."))); // [T, numFreqs]
        var reEnh = Engine.TensorMultiply(re, gainPerBin);
        var imEnh = Engine.TensorMultiply(im, gainPerBin);

        // Complex deep filter over the lowest dfBins bins: a learned order-1 complex refinement
        // enhanced_bin = (a + j b) * gained_bin, keeping the deep-filter head on the gradient path.
        (reEnh, imEnh) = ApplyDeepFilter(reEnh, imEnh, dfInput, numFrames);

        var specEnh = MergeComplex(reEnh, imEnh, numFrames);
        return IstftDifferentiable(specEnh, numFrames, outLen);
    }

    /// <summary>Center-pad amount (L/2) so every ORIGINAL output sample sits under full window coverage.</summary>
    private int CenterPad => FrameLen / 2;

    /// <summary>Differentiable STFT: center-pad → frame → Hann window → RFFT, all tape-aware. Returns [T, numFreqs*2].</summary>
    private Tensor<T> StftDifferentiable(Tensor<T> audio)
    {
        int L = FrameLen, hop = _hopSize, pad = CenterPad;
        int origSamples = audio.Length;
        var flat = Engine.Reshape(audio, [origSamples]);

        // Center padding (librosa center=True): the first frame is centered on sample 0, so original
        // samples never fall in a barely-covered window tail — keeping every output sample well-scaled
        // and its clone (compiled-plan-vs-fresh) diff at float-epsilon-relative, not O(value) at edges.
        flat = Engine.TensorConstantPad(flat, [pad, pad], NumOps.Zero);
        int samples = origSamples + 2 * pad;

        int numFrames = samples < L ? 1 : 1 + (samples - L) / hop;
        int needed = (numFrames - 1) * hop + L;
        if (needed > samples)
            flat = Engine.TensorConstantPad(flat, [0, needed - samples], NumOps.Zero);

        var window = HannWindow();
        var frames = new Tensor<T>[numFrames];
        for (int t = 0; t < numFrames; t++)
        {
            var frame = Engine.TensorSlice(flat, [t * hop], [L]);   // [L]
            frames[t] = Engine.TensorMultiply(frame, window);        // windowed [L]
        }
        var stacked = Engine.TensorStack(frames, axis: 0);           // [T, L]
        return Engine.RFFT(stacked);                                 // [T, numFreqs*2]
    }

    /// <summary>Differentiable inverse STFT: IRFFT → synthesis window → overlap-add. Returns [outLen].</summary>
    private Tensor<T> IstftDifferentiable(Tensor<T> spectrum, int numFrames, int outLen)
    {
        int L = FrameLen, hop = _hopSize;
        var frames = Engine.IRFFT(spectrum, L);   // [T, L]
        var window = HannWindow();
        int fullLen = (numFrames - 1) * hop + L;

        Tensor<T>? acc = null;
        for (int t = 0; t < numFrames; t++)
        {
            var frame = Engine.Reshape(Engine.TensorSlice(frames, [t, 0], [1, L]), [L]); // [L]
            var wframe = Engine.TensorMultiply(frame, window);
            int rightPad = fullLen - t * hop - L;
            var padded = Engine.TensorConstantPad(wframe, [t * hop, rightPad < 0 ? 0 : rightPad], NumOps.Zero);
            acc = acc is null ? padded : Engine.TensorAdd(acc, padded);
        }

        var result = acc ?? Engine.TensorConstantPad(Engine.Reshape(spectrum, [spectrum.Length]), [0, 0], NumOps.Zero);

        // Overlap-add normalization by the CONSTANT interior window-overlap (peak of Σ window²), NOT a
        // per-sample divisor. For Hann + 50% overlap the interior Σ window² is constant, so a single
        // scalar reconstructs fully-covered samples at the correct amplitude. Dividing per-sample would
        // divide barely-covered EDGE samples by a near-zero sum, amplifying the compiled-plan-vs-fresh
        // float noise into an O(1) discrepancy (broke Clone_ShouldProduceIdenticalOutput). A scalar
        // divisor only ATTENUATES edges (never amplifies), keeping reconstruction deterministic.
        double peakOverlap = PeakWindowOverlap(numFrames, fullLen);
        result = Engine.TensorMultiplyScalar(result, NumOps.FromDouble(1.0 / peakOverlap));

        // Undo the center padding: original sample n lives at padded index CenterPad + n.
        int pad = CenterPad;
        int avail = fullLen - pad;
        if (avail >= outLen)
        {
            result = Engine.TensorSlice(result, [pad], [outLen]);
        }
        else
        {
            if (pad > 0) result = Engine.TensorSlice(result, [pad], [Math.Max(0, avail)]);
            result = Engine.TensorConstantPad(result, [0, outLen - Math.Max(0, avail)], NumOps.Zero);
        }
        return result;
    }

    /// <summary>Splits an interleaved [T, numFreqs*2] spectrum into real/imag [T, numFreqs] parts (tape-aware).</summary>
    private (Tensor<T> re, Tensor<T> im) SplitComplex(Tensor<T> spectrum, int numFrames)
    {
        int F = NumFreqs;
        var r3 = Engine.Reshape(spectrum, [numFrames, F, 2]);
        var re = Engine.Reshape(Engine.TensorSlice(r3, [0, 0, 0], [numFrames, F, 1]), [numFrames, F]);
        var im = Engine.Reshape(Engine.TensorSlice(r3, [0, 0, 1], [numFrames, F, 1]), [numFrames, F]);
        return (re, im);
    }

    /// <summary>Re-interleaves real/imag [T, numFreqs] into [T, numFreqs*2] (tape-aware).</summary>
    private Tensor<T> MergeComplex(Tensor<T> re, Tensor<T> im, int numFrames)
    {
        int F = NumFreqs;
        var re3 = Engine.Reshape(re, [numFrames, F, 1]);
        var im3 = Engine.Reshape(im, [numFrames, F, 1]);
        var cat = Engine.TensorConcatenate([re3, im3], axis: 2); // [T, F, 2]
        return Engine.Reshape(cat, [numFrames, F * 2]);
    }

    /// <summary>Differentiable ERB features: |X| ERB-band pooling (tape-aware). Returns [T, numErbBands].</summary>
    private Tensor<T> ErbFeatures(Tensor<T> re, Tensor<T> im)
    {
        EnsureErbMatrices();
        var mag2 = Engine.TensorAdd(Engine.TensorMultiply(re, re), Engine.TensorMultiply(im, im));
        var mag = Engine.TensorSqrt(Engine.TensorAdd(mag2, MakeScalarLike(mag2, 1e-8))); // [T, numFreqs]
        return Engine.TensorMatMul(mag, (_erbPoolMatrix ?? throw new InvalidOperationException("_erbPoolMatrix is null where it is required.")));                                 // [T, numErbBands]
    }

    /// <summary>
    /// Complex deep filter on the lowest <c>dfBins</c> bins: a learned per-bin complex gain
    /// <c>(a + j b)</c> read from the deep-filter head (order-0 taps), applied differentiably. Bins
    /// above <c>dfBins</c> pass through the ERB-gained spectrum unchanged.
    /// </summary>
    private (Tensor<T> re, Tensor<T> im) ApplyDeepFilter(Tensor<T> re, Tensor<T> im, Tensor<T> dfCoeffs, int numFrames)
    {
        int F = NumFreqs;
        int lowBins = Math.Min(_dfBins, F);
        if (lowBins <= 0) return (re, im);

        // dfCoeffs: [T, dfBins*dfOrder*2]. Use the order-0 (a, b) tap per low bin: index bin*dfOrder*2.
        // Build per-bin complex gain tensors [T, lowBins] via tape-aware slices, then pad to [T, F]
        // (ones on the real part, zeros on imag) so bins >= dfBins are identity.
        var aParts = new Tensor<T>[lowBins];
        var bParts = new Tensor<T>[lowBins];
        for (int bin = 0; bin < lowBins; bin++)
        {
            int baseIdx = bin * _dfOrder * 2;
            aParts[bin] = Engine.TensorSlice(dfCoeffs, [0, baseIdx], [numFrames, 1]);       // [T,1]
            bParts[bin] = Engine.TensorSlice(dfCoeffs, [0, baseIdx + 1], [numFrames, 1]);   // [T,1]
        }
        var aLow = Engine.TensorConcatenate(aParts, axis: 1); // [T, lowBins]
        var bLow = Engine.TensorConcatenate(bParts, axis: 1); // [T, lowBins]

        // Split spectrum into low / high bins.
        var reLow = Engine.TensorSlice(re, [0, 0], [numFrames, lowBins]);
        var imLow = Engine.TensorSlice(im, [0, 0], [numFrames, lowBins]);

        // Complex multiply (a + jb)(reLow + j imLow).
        var reNew = Engine.TensorSubtract(Engine.TensorMultiply(aLow, reLow), Engine.TensorMultiply(bLow, imLow));
        var imNew = Engine.TensorAdd(Engine.TensorMultiply(aLow, imLow), Engine.TensorMultiply(bLow, reLow));

        if (lowBins == F) return (reNew, imNew);

        var reHigh = Engine.TensorSlice(re, [0, lowBins], [numFrames, F - lowBins]);
        var imHigh = Engine.TensorSlice(im, [0, lowBins], [numFrames, F - lowBins]);
        var reOut = Engine.TensorConcatenate([reNew, reHigh], axis: 1);
        var imOut = Engine.TensorConcatenate([imNew, imHigh], axis: 1);
        return (reOut, imOut);
    }

    private Tensor<T> MakeScalarLike(Tensor<T> like, double value)
    {
        var t = new Tensor<T>(like.Shape.ToArray());
        var v = NumOps.FromDouble(value);
        var span = t.Data.Span;
        for (int i = 0; i < span.Length; i++) span[i] = v;
        return t;
    }

    /// <summary>
    /// The peak per-sample sum of squared (analysis·synthesis) Hann windows across overlapping frames —
    /// i.e. the constant interior overlap of a fully-covered output sample. Used as the single scalar
    /// overlap-add normalizer (see IstftDifferentiable).
    /// </summary>
    /// <remarks>
    /// Plain arithmetic rather than engine ops: this runs inside the forward a compiled training step traces,
    /// and a value read out of an engine result there is whatever the buffer holds at trace time, frozen into
    /// the plan as a constant. The traced normalizer was garbage, so the fused step scaled the output toward
    /// zero by a different factor in every process: its loss sat at the target's variance, never fell, and
    /// differed between identically seeded builds while the eager step trained. The value depends only on the
    /// window, the hop and the frame count, so nothing here needs the engine.
    /// </remarks>
    private double PeakWindowOverlap(int numFrames, int fullLen)
    {
        if (fullLen < 0) throw new OverflowException("Signal length must be non-negative.");
        if (numFrames <= 0 || fullLen == 0) return 1e-8;

        // Squared symmetric Hann window, the one HannWindow() builds: 0.5 - 0.5 cos(2 pi i / (L - 1)).
        int L = FrameLen;
        var squared = new double[L];
        for (int i = 0; L > 1 && i < L; i++)
        {
            double w = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / (L - 1));
            squared[i] = w * w;
        }

        // Overlap-add it at every frame start and take the peak.
        var sum = new double[fullLen];
        for (int t = 0; t < numFrames; t++)
        {
            int start = t * _hopSize;
            for (int i = 0; i < L && start + i < fullLen; i++)
                sum[start + i] += squared[i];
        }

        double peak = 0.0;
        foreach (double value in sum)
            peak = Math.Max(peak, value);
        return peak < 1e-8 ? 1e-8 : peak;
    }

    private Tensor<T> HannWindow()
    {
        if (_analysisWindow is null)
        {
            // Cached for the model's lifetime, so it must not come from an ambient TensorArena (see EnsureErbMatrices).
            using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
            // 0.5 - 0.5 cos(2 pi i / max(1, L - 1)): symmetric Hann; a one-sample window is 0.
            int L = FrameLen;
            _analysisWindow = L <= 1
                ? new Tensor<T>([L])
                : Engine.TensorHannWindow<T>(L, periodic: false);
        }
        return _analysisWindow;
    }

    private void EnsureErbMatrices()
    {
        if (_erbPoolMatrix is not null && _cachedNumFreqs == NumFreqs) return;
        int F = NumFreqs, E = _numErbBands;

        // The matrices are cached across calls, so they must not come from an ambient TensorArena. Built on the first
        // forward inside one, they were recycled by its next Reset, and the training forward's matmul then read a
        // reissued buffer (backward failed with ArgumentOutOfRangeException in the GEMM input gradient).
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();

        // Band membership over libDF's ERB-scale bands; pooling averages over each band.
        var member = new int[F * E];
        var bandOfBin = ErbBandOfBin(F, E);
        for (int bin = 0; bin < F; bin++)
            member[bin * E + bandOfBin[bin]] = 1;

        var membership = new Tensor<int>(member, [F, E]).Cast<T>();
        if (F == 0 || E == 0)
        {
            _erbPoolMatrix = membership;
            _erbExpandMatrix = new Tensor<T>([E, F]);
        }
        else
        {
            var bandWidths = Engine.ReduceSum(membership, [0], keepDims: true);
            _erbPoolMatrix = Engine.TensorDivide(membership, Engine.TensorBroadcastTo(bandWidths, [F, E]));
            _erbExpandMatrix = Engine.TensorTranspose(membership);
        }
        _cachedNumFreqs = NumFreqs;
    }

    /// <summary>
    /// The ERB band each of <paramref name="numBins"/> frequency bins (an FFT of 2 (numBins - 1) points at this
    /// model's sample rate) belongs to.
    /// </summary>
    private int[] ErbBandOfBin(int numBins, int numBands)
    {
        var bandOfBin = new int[numBins];
        if (numBins == 0 || numBands == 0) return bandOfBin;
        int fftSize = 2 * (numBins - 1);
        var widths = fftSize > 0 && numBins >= numBands * MinFrequenciesPerErbBand
            ? ErbBandWidths(SampleRate, fftSize, numBands, MinFrequenciesPerErbBand)
            : null;
        int bin = 0;
        for (int band = 0; band < numBands && bin < numBins; band++)
        {
            // Too few bins for the ERB layout: one bin per band, the rest in the last band.
            int width = widths?[band] ?? (band == numBands - 1 ? numBins - bin : 1);
            for (int k = 0; k < width && bin < numBins; k++) bandOfBin[bin++] = band;
        }
        while (bin < numBins) bandOfBin[bin++] = numBands - 1;
        return bandOfBin;
    }

    /// <summary>The fewest frequency bins one ERB band holds (libDF's min_nb_freqs; DeepFilterNet uses 2).</summary>
    private const int MinFrequenciesPerErbBand = 2;

    /// <summary>
    /// The number of frequency bins in each ERB band, as libDF's <c>erb_fb(sr, fft_size, nb_bands, min_nb_freqs)</c>
    /// (Schroeter et al. 2022): band edges equally spaced on the ERB scale, erb(f) = 9.265 ln(1 + f / (24.7 * 9.265)),
    /// rounded to bins, with at least <paramref name="minFrequencies"/> bins per band. The widths sum to
    /// fft_size / 2 + 1. Bands are about two bins wide at low frequency and widen with frequency; equal-width linear
    /// bands put all of the speech range below 750 Hz (at 48 kHz) in one band.
    /// </summary>
    internal static int[] ErbBandWidths(int sampleRate, int fftSize, int numBands, int minFrequencies)
    {
        if (sampleRate <= 0) throw new ArgumentOutOfRangeException(nameof(sampleRate));
        if (fftSize <= 0) throw new ArgumentOutOfRangeException(nameof(fftSize));
        if (numBands <= 0) throw new ArgumentOutOfRangeException(nameof(numBands));
        int numFreqs = fftSize / 2 + 1;
        // libDF computes in f32: the band edges round to the same bins only with the same precision.
        float nyquist = sampleRate / 2;
        float frequencyWidth = (float)sampleRate / fftSize;
        float erbLow = FrequencyToErb(0f);
        float erbHigh = FrequencyToErb(nyquist);
        float step = (erbHigh - erbLow) / numBands;
        var widths = new int[numBands];
        int previousBin = 0, carriedOver = 0;
        for (int i = 1; i <= numBands; i++)
        {
            float frequency = ErbToFrequency(erbLow + i * step);
            int edgeBin = (int)Math.Round(frequency / frequencyWidth, MidpointRounding.AwayFromZero);
            int width = edgeBin - previousBin - carriedOver;
            if (width < minFrequencies)
            {
                carriedOver = minFrequencies - width;
                width = minFrequencies;
            }
            else
            {
                carriedOver = 0;
            }
            widths[i - 1] = width;
            previousBin = edgeBin;
        }

        // The last band takes the Nyquist bin, and gives back whatever the minimum widths pushed past it.
        widths[numBands - 1] += 1;
        int total = 0;
        for (int i = 0; i < numBands; i++) total += widths[i];
        if (total > numFreqs) widths[numBands - 1] -= total - numFreqs;
        if (widths[numBands - 1] <= 0)
            throw new ArgumentException(
                $"{numBands} ERB bands of at least {minFrequencies} bins do not fit in {numFreqs} frequency bins.", nameof(numBands));
        return widths;
    }

    private static float FrequencyToErb(float hertz) => 9.265f * (float)Math.Log(1.0 + hertz / (24.7f * 9.265f));

    private static float ErbToFrequency(float erb) => 24.7f * 9.265f * ((float)Math.Exp(erb / 9.265f) - 1f);

    /// <summary>
    /// Computes STFT of audio signal using ShortTimeFourierTransform.
    /// </summary>
    private Tensor<Complex<T>> ComputeSTFT(Tensor<T> audio)
    {
        return _stft.Forward(audio);
    }

    /// <summary>
    /// Computes ERB (Equivalent Rectangular Bandwidth) features from complex STFT.
    /// </summary>
    private Tensor<T> ComputeErbFeatures(Tensor<Complex<T>> complexStft)
    {
        // Built from fresh values as before (not part of the autodiff graph).
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int numFrames = complexStft.Shape[0];
        int numBins = complexStft.Shape[1];

        if (numFrames == 0 || _numErbBands == 0)
            return new Tensor<T>([numFrames, _numErbBands]);
        if (numBins == 0)
            return Tensor<T>.CreateDefault([numFrames, _numErbBands], NumOps.FromDouble(Math.Log(1e-8)));

        // ERB band of each bin, libDF's ERB-scale bands.
        var bandOfBin = ErbBandOfBin(numBins, _numErbBands);

        // log(sum of |X| over the band's bins + 1e-8)
        var magnitude = Engine.Reshape(
            AudioEngineOps.FitLength(Engine, Engine.TensorSqrt(Engine.TensorAdd(
                Engine.TensorSquare(Engine.TensorReal(complexStft)),
                Engine.TensorSquare(Engine.TensorImag(complexStft)))), numFrames * numBins),
            [numFrames, numBins]);
        var bandSums = Engine.TensorTranspose(
            Engine.ScatterAdd(Engine.TensorTranspose(magnitude), new Tensor<int>(bandOfBin, [numBins]), 0, _numErbBands));

        return Engine.TensorLog(Engine.TensorAddScalar(bandSums, NumOps.FromDouble(1e-8)));
    }

    /// <summary>
    /// Reconstructs audio from enhanced representation by applying gains and deep filtering
    /// to the cached STFT and performing inverse STFT.
    /// </summary>
    /// <param name="enhanced">Model output containing DF coefficients and ERB gains.
    /// Shape: [numFrames, dfBins * dfOrder * 2 + numErbBands]</param>
    /// <returns>Reconstructed audio waveform.</returns>
    private Tensor<T> ReconstructAudio(Tensor<T> enhanced)
    {
        if (_cachedComplexStft is null)
        {
            int fallbackSamples = enhanced.Shape[0] * _hopSize + _fftSize;
            return new Tensor<T>([fallbackSamples]);
        }

        // Built from fresh values as before (not part of the autodiff graph).
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int numFrames = _cachedComplexStft.Shape[0];
        int numBins = _cachedComplexStft.Shape[1];
        int dfCoeffSize = _dfBins * _dfOrder * 2;
        int coveredFrames = Math.Min(numFrames, enhanced.Shape[0]);

        var real = Engine.TensorReal(_cachedComplexStft);
        var imag = Engine.TensorImag(_cachedComplexStft);

        // ERB gains: sigmoid of the band's raw gain where the network produced one, else 1.
        int availableBands = Math.Max(0, Math.Min(_numErbBands, enhanced.Shape[^1] - dfCoeffSize));
        if (coveredFrames > 0 && numBins > 0 && availableBands > 0)
        {
            // The gains are indexed by the ERB bands the features were pooled over (ErbBandOfBin), so each bin takes
            // its own band's gain, as on the native path.
            var bandOfBin = ErbBandOfBin(numBins, _numErbBands);
            var hasGain = new int[coveredFrames * numBins];
            for (int bin = 0; bin < numBins; bin++)
            {
                int erbBand = bandOfBin[bin];
                bandOfBin[bin] = Math.Min(erbBand, availableBands - 1);
                if (erbBand < availableBands)
                {
                    for (int frame = 0; frame < coveredFrames; frame++)
                        hasGain[frame * numBins + bin] = 1;
                }
            }

            var rawGains = Engine.TensorSlice(enhanced, [0, dfCoeffSize], [coveredFrames, availableBands]);
            var binGains = Engine.TensorIndexSelect(Engine.Sigmoid(rawGains), new Tensor<int>(bandOfBin, [numBins]), 1);
            var gain = Engine.TensorWhere(
                new Tensor<int>(hasGain, [coveredFrames, numBins]).Cast<T>(),
                binGains,
                Tensor<T>.CreateDefault([coveredFrames, numBins], NumOps.One));
            if (coveredFrames < numFrames)
                gain = Engine.Concat(new[] { gain, Tensor<T>.CreateDefault([numFrames - coveredFrames, numBins], NumOps.One) }, 0);

            real = Engine.TensorMultiply(real, gain);
            imag = Engine.TensorMultiply(imag, gain);
        }

        // Deep filtering for the first _dfBins bins: for order = 0 .. min(_dfOrder, frame + 1) - 1,
        // z <- 0.1 * (z * c[frame, bin, order]) + 0.9 * z with the frame's own coefficients.
        int dfBins = Math.Min(_dfBins, numBins);
        if (coveredFrames > 0 && dfBins > 0 && _dfOrder > 0)
        {
            var coeffs = Engine.Reshape(
                Engine.TensorSlice(enhanced, [0, 0], [coveredFrames, dfCoeffSize]), [coveredFrames, _dfBins, _dfOrder, 2]);
            var blockReal = Engine.TensorSlice(real, [0, 0], [coveredFrames, dfBins]);
            var blockImag = Engine.TensorSlice(imag, [0, 0], [coveredFrames, dfBins]);
            T mix = NumOps.FromDouble(0.1);
            T keep = NumOps.FromDouble(0.9);

            for (int order = 0; order < _dfOrder && order < coveredFrames; order++)
            {
                var dfReal = Engine.Reshape(Engine.TensorSlice(coeffs, [0, 0, order, 0], [coveredFrames, dfBins, 1, 1]), [coveredFrames, dfBins]);
                var dfImag = Engine.Reshape(Engine.TensorSlice(coeffs, [0, 0, order, 1], [coveredFrames, dfBins, 1, 1]), [coveredFrames, dfBins]);

                var newReal = Engine.TensorSubtract(Engine.TensorMultiply(blockReal, dfReal), Engine.TensorMultiply(blockImag, dfImag));
                var newImag = Engine.TensorAdd(Engine.TensorMultiply(blockReal, dfImag), Engine.TensorMultiply(blockImag, dfReal));
                var mixedReal = Engine.TensorAdd(Engine.TensorMultiplyScalar(newReal, mix), Engine.TensorMultiplyScalar(blockReal, keep));
                var mixedImag = Engine.TensorAdd(Engine.TensorMultiplyScalar(newImag, mix), Engine.TensorMultiplyScalar(blockImag, keep));

                // Frames earlier than `order` have no further taps and keep their value.
                blockReal = order == 0 ? mixedReal : KeepLeadingRows(blockReal, mixedReal, order);
                blockImag = order == 0 ? mixedImag : KeepLeadingRows(blockImag, mixedImag, order);
            }

            real = ReplaceTopLeft(real, blockReal);
            imag = ReplaceTopLeft(imag, blockImag);
        }

        // Use proper ISTFT for reconstruction
        return _stft.Inverse(Engine.TensorComplex(real, imag));
    }

    /// <summary>The first <paramref name="rows"/> rows of <paramref name="previous"/>, then the rest of <paramref name="updated"/>.</summary>
    private Tensor<T> KeepLeadingRows(Tensor<T> previous, Tensor<T> updated, int rows)
    {
        int total = previous.Shape[0], cols = previous.Shape[1];
        return Engine.Concat(new[]
        {
            Engine.TensorSlice(previous, [0, 0], [rows, cols]),
            Engine.TensorSlice(updated, [rows, 0], [total - rows, cols])
        }, 0);
    }

    /// <summary><paramref name="x"/> with its top-left block replaced by <paramref name="block"/>.</summary>
    private Tensor<T> ReplaceTopLeft(Tensor<T> x, Tensor<T> block)
    {
        int rows = block.Shape[0], cols = block.Shape[1];
        int totalRows = x.Shape[0], totalCols = x.Shape[1];
        var top = cols == totalCols
            ? block
            : Engine.Concat(new[] { block, Engine.TensorSlice(x, [0, cols], [rows, totalCols - cols]) }, 1);
        return rows == totalRows
            ? top
            : Engine.Concat(new[] { top, Engine.TensorSlice(x, [rows, 0], [totalRows - rows, totalCols]) }, 0);
    }

    /// <summary>
    /// Combines deep filtering coefficients and gains.
    /// </summary>
    private Tensor<T> CombineOutputs(Tensor<T> dfCoeffs, Tensor<T> gains)
    {
        // Combine DF coefficients and ERB gains for output: [frames, dfCoeffs | gains]
        int numFrames = gains.Shape[0];
        int dfCoeffSize = _dfBins * _dfOrder * 2;

        return Engine.Concat(new[]
        {
            Engine.TensorSlice(dfCoeffs, [0, 0], [numFrames, dfCoeffSize]),
            Engine.TensorSlice(gains, [0, 0], [numFrames, _numErbBands])
        }, 1);
    }

    private static int NextPowerOfTwo(int v)
    {
        v--;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        return v + 1;
    }

    #endregion

    #region Abstract Method Implementations

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        // Layers are initialized in constructor based on mode
        // In ONNX mode, layers are not used
        // In native mode, ERB encoder/decoder/GRU layers are created in constructor
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes resources.
    /// </summary>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            // OnnxModel disposal handled by base class
        }
        base.Dispose(disposing);
    }

    #endregion
}
