using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// WaveNet model adapted for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// WaveNet was originally developed by DeepMind for audio generation. It uses dilated causal
/// convolutions with gated activation units and dual residual/skip connections. This architecture
/// has proven highly effective for time series forecasting as well.
/// </para>
/// <para>
/// <b>For Beginners:</b> WaveNet is like a more sophisticated version of TCN:
///
/// <b>Gated Activation Units:</b>
/// Instead of using simple ReLU activations, WaveNet multiplies two signals:
/// - output = tanh(filter_output) * sigmoid(gate_output)
/// - The tanh extracts features, the sigmoid controls which features pass through
/// - This is inspired by LSTM gates and helps model complex patterns
///
/// <b>Two Types of Connections:</b>
/// 1. <b>Residual Connection:</b> Each block adds its input to output (like TCN)
///    - Helps gradients flow during training
/// 2. <b>Skip Connection:</b> Each block sends output directly to the final layers
///    - Allows combining features from ALL time scales
///    - Skip outputs are summed at the end
///
/// <b>Why Two Connection Types?</b>
/// The residual path maintains the signal through deep networks.
/// The skip path lets early layers contribute directly to the output,
/// ensuring fine-grained (high-frequency) and coarse (low-frequency) patterns
/// are both captured in the final prediction.
///
/// <b>Example:</b>
/// With 2 stacks of 8 layers each:
/// - 16 total dilated layers
/// - Dilations: [1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128]
/// - Receptive field: 2 * (2^8 - 1) + 1 = 511 time steps
/// </para>
/// <para>
/// <b>Output:</b> as in the paper, a softmax over mu-law classes (256 by default) of the next value given all earlier
/// ones, trained by maximum likelihood. A forecast samples future paths one value at a time, feeding each sampled value
/// back in: the point forecast is their median, and quantiles are read from them. The paper covers one series; with
/// several features each feature is forecast as its own series with shared weights.
/// </para>
/// <para>
/// <b>Reference:</b> van den Oord et al., "WaveNet: A Generative Model for Raw Audio", 2016.
/// https://arxiv.org/abs/1609.03499
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 256, inputWidth: 1, inputDepth: 1, outputSize: 24);
/// var model = new WaveNet&lt;double&gt;(architecture);
/// var onnxModel = new WaveNet&lt;double&gt;(architecture, "wavenet.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("WaveNet: A Generative Model for Raw Audio", "https://arxiv.org/abs/1609.03499", Year = 2016, Authors = "Aaron van den Oord, Sander Dieleman, Heiga Zen, Karen Simonyan, Oriol Vinyals, Alex Graves, Nal Kalchbrenner, Andrew Senior, Koray Kavukcuoglu")]
[DistinctImplementationOf(typeof(AiDotNet.TextToSpeech.Vocoders.WaveNet<>), "a per-series forecaster on companded values, with GluonTS's small network and sampled paths; the vocoder is the audio network, with one-hot input, upsampled mel conditioning and its own layers")]
public partial class WaveNet<T> : ForecastingModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private bool _useNativeMode;

    #endregion


    #region Native Mode Fields

    /// <summary>
    /// Input projection layer.
    /// </summary>
    private ILayer<T>? _inputProjection;

    /// <summary>
    /// The layers of every dilated block in order: filter, gate (gated only), dropout (with a rate above 0), skip, and
    /// residual (all blocks but the last, whose residual nothing would read).
    /// </summary>
    private List<ILayer<T>> BlockLayers(int block)
    {
        int start = 1;   // after the input projection
        for (int earlier = 0; earlier < block; earlier++) start += LayersInBlock(earlier);
        return Layers.GetRange(start, LayersInBlock(block));
    }

    /// <summary>
    /// First output layer after skip aggregation.
    /// </summary>
    private ILayer<T>? _output1;

    /// <summary>
    /// Final output projection layer.
    /// </summary>
    private ILayer<T>? _output2;

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly WaveNetOptions<T> _options;

    private int _lookbackWindow;
    private int _forecastHorizon;
    private int _numFeatures;
    private int _residualChannels;
    private int _skipChannels;
    private int _dilationDepth;
    private int _numStacks;
    private int _kernelSize;
    private bool _useGatedActivations;
    private double _dropout;

    /// <summary>The number of mu-law classes the softmax covers.</summary>
    private int _muLawLevels;

    /// <summary>The number of future paths sampled per series.</summary>
    private int _numSamples;

    /// <summary>How a series is brought into [-1, 1].</summary>
    private MuLawScaling _muLawScaling;

    /// <summary>How far [-1, 1] reaches, in units of the scaling.</summary>
    private double _muLawScalingRange;

    /// <summary>What the class scores are divided by before a value is drawn.</summary>
    private double _temperature;

    /// <summary>The number of input columns, after the targets, that are also known over the horizon.</summary>
    private int _numKnown;

    /// <summary>Paths sampled in one batch: more rows are split, so the step caches stay small.</summary>
    private const int MaximumPathsPerBatch = 2048;

    /// <summary>The seed of the forecast's sampling when the options name none.</summary>
    private const int DefaultForecastSeed = 0x5EED;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _lookbackWindow;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => _kernelSize;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a WaveNet using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">
    /// Not used by <c>Train</c>, which maximizes the likelihood of the mu-law classes as the paper does.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, WaveNet sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    public WaveNet(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        WaveNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        // No clipping by the network: the optimizer's options alone decide, so a caller's own optimizer keeps its setting.
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new WaveNetOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // GluonTS's trainer limits every gradient element to 10. A norm of 10 keeps that bound and compiled training.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, MaxGradientNorm = 10 });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numKnown = options.NumKnownFutureFeatures;
        _temperature = options.Temperature;
        _numFeatures = ArchitectureAgreement.TargetFeatureCount(architecture, _numKnown);
        _residualChannels = options.ResidualChannels;
        _skipChannels = options.SkipChannels;
        _dilationDepth = options.DilationDepth;
        _numStacks = options.NumStacks;
        _kernelSize = options.KernelSize;
        _useGatedActivations = options.UseGatedActivations;
        _dropout = options.DropoutRate;
        _muLawLevels = options.MuLawLevels;
        _numSamples = options.NumSamples;
        _muLawScaling = options.MuLawScaling;
        _muLawScalingRange = options.MuLawScalingRange;
    }

    /// <summary>
    /// Creates a WaveNet in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">
    /// Not used by <c>Train</c>, which maximizes the likelihood of the mu-law classes as the paper does.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new WaveNet model.
    /// WaveNet excels at:
    /// - Capturing patterns at multiple time scales simultaneously
    /// - Modeling complex conditional dependencies
    /// - Audio, speech, and financial time series
    /// </para>
    /// </remarks>
    public WaveNet(
        NeuralNetworkArchitecture<T> architecture,
        WaveNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        // No clipping by the network: the optimizer's options alone decide, so a caller's own optimizer keeps its setting.
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        options ??= new WaveNetOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // GluonTS's trainer limits every gradient element to 10. A norm of 10 keeps that bound and compiled training.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, MaxGradientNorm = 10 });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numKnown = options.NumKnownFutureFeatures;
        _temperature = options.Temperature;
        _numFeatures = ArchitectureAgreement.TargetFeatureCount(architecture, _numKnown);
        _residualChannels = options.ResidualChannels;
        _skipChannels = options.SkipChannels;
        _dilationDepth = options.DilationDepth;
        _numStacks = options.NumStacks;
        _kernelSize = options.KernelSize;
        _useGatedActivations = options.UseGatedActivations;
        _dropout = options.DropoutRate;
        _muLawLevels = options.MuLawLevels;
        _numSamples = options.NumSamples;
        _muLawScaling = options.MuLawScaling;
        _muLawScalingRange = options.MuLawScalingRange;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for WaveNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets up the WaveNet building blocks:
    /// 1. Input projection
    /// 2. Multiple dilated blocks with gated activations
    /// 3. Skip connection aggregation
    /// 4. Output projections
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(CreateLayers());
            ExtractLayerReferences();
        }
    }

    private int BlockCount => _numStacks * _dilationDepth;

    /// <summary>The number of layers of one block, the last of which has no residual output.</summary>
    private int LayersInBlock(int block) =>
        2 + (_useGatedActivations ? 1 : 0) + (_dropout > 0 ? 1 : 0) + (block < _numStacks * _dilationDepth - 1 ? 1 : 0);

    /// <summary>
    /// The layers of the paper's network (van den Oord et al. 2016, sections 2.1 to 2.4). Every feature is its own
    /// series, so the input at each step is one companded value and the known covariates, and the head gives one logit
    /// per mu-law class. The convolutions have no padding: the model puts each block's past in front of its input.
    /// </summary>
    private IEnumerable<ILayer<T>> CreateLayers()
    {
        // Every width is known here, so the lazy layers are resolved at once: the weights exist, and are counted, before
        // the first forecast.
        DenseLayer<T> Pointwise(int inputs, int channels, IActivationFunction<T>? activation = null)
        {
            var layer = new DenseLayer<T>(channels, activation);
            layer.ResolveFromShape(new[] { 1, inputs });
            return layer;
        }

        Conv1DLayer<T> Dilated(int dilation, IActivationFunction<T> activation) => new(
            inputChannels: _residualChannels, outputChannels: _residualChannels, kernelSize: _kernelSize,
            dilation: dilation, padding: 0, activation: activation);

        yield return Pointwise(1 + _numKnown, _residualChannels);
        int blocks = _numStacks * _dilationDepth;
        for (int block = 0; block < blocks; block++)
        {
            int dilation = 1 << (block % _dilationDepth);
            yield return Dilated(dilation, new TanhActivation<T>());
            if (_useGatedActivations)
                yield return Dilated(dilation, new SigmoidActivation<T>());
            if (_dropout > 0)
                yield return new DropoutLayer<T>(_dropout);
            yield return Pointwise(_residualChannels, _skipChannels);
            if (block < blocks - 1)
                yield return Pointwise(_residualChannels, _residualChannels);
        }

        yield return Pointwise(_skipChannels, _skipChannels, new ReLUActivation<T>());
        yield return Pointwise(_skipChannels, _muLawLevels);
    }

    /// <summary>Binds the input projection and the output layers to the layer list.</summary>
    private void ExtractLayerReferences()
    {
        int index = 1;
        for (int block = 0; block < BlockCount; block++) index += LayersInBlock(block);
        _inputProjection = Layers[0];
        _output1 = Layers[index];
        _output2 = Layers[index + 1];
    }

    /// <summary>
    /// Binds the restored layers with the restored sizes: the instance a saved model is loaded into may have been built
    /// with another number of them.
    /// </summary>
    private protected override void OnDeserialized()
    {
        base.OnDeserialized();
        if (Layers.Count > 0) ExtractLayerReferences();
    }

    /// <summary>
    /// Validates that custom layers meet WaveNet architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, ValidateCustomLayers checks inputs and configuration. This protects the WaveNet architecture from mismatches and errors.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        int needed = 3 + Enumerable.Range(0, _numStacks * _dilationDepth).Sum(LayersInBlock);
        if (layers.Count != needed)
            throw new ArgumentException(
                $"WaveNet with these options needs {needed} layers, got {layers.Count}: an input projection, then for each of "
                + $"{_numStacks * _dilationDepth} blocks a filter convolution, a gate convolution (UseGatedActivations), dropout "
                + "(DropoutRate above 0), a skip projection and a residual projection (not in the last block), then two output layers.",
                nameof(layers));
    }

    /// <summary>
    /// Validates the WaveNet options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, ValidateOptions checks inputs and configuration. This protects the WaveNet architecture from mismatches and errors.
    /// </para>
    /// </remarks>
    private static void ValidateOptions(WaveNetOptions<T> options)
    {
        var errors = new List<string>();

        if (options.LookbackWindow < 1)
            errors.Add("LookbackWindow must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.ResidualChannels < 1)
            errors.Add("ResidualChannels must be at least 1.");
        if (options.KernelSize < 2)
            errors.Add("KernelSize must be at least 2.");
        if (options.SkipChannels < 1)
            errors.Add("SkipChannels must be at least 1.");
        if (options.DilationDepth < 1)
            errors.Add("DilationDepth must be at least 1.");
        if (options.NumStacks < 1)
            errors.Add("NumStacks must be at least 1.");
        if (options.DropoutRate < 0 || options.DropoutRate >= 1)
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");
        if (options.MuLawLevels < 2)
            errors.Add("MuLawLevels must be at least 2.");
        if (options.NumSamples < 1)
            errors.Add("NumSamples must be at least 1.");
        if (options.MuLawScaling is not (MuLawScaling.StandardDeviation or MuLawScaling.MaximumAbsolute or MuLawScaling.None))
            errors.Add("MuLawScaling must be StandardDeviation, MaximumAbsolute or None.");
        if (!(options.MuLawScalingRange > 0) || double.IsInfinity(options.MuLawScalingRange))
            errors.Add("MuLawScalingRange must be positive and finite.");

        if (!(options.Temperature >= 0) || double.IsInfinity(options.Temperature))
            errors.Add("Temperature must be 0 or a positive, finite number.");
        if (options.NumKnownFutureFeatures < 0)
            errors.Add("NumKnownFutureFeatures must not be negative.");

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, Predict produces predictions from input data. This is the main inference step of the WaveNet architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    /// <summary>
    /// The differentiable forecast: the path that feeds back the expected value of each step's distribution, with
    /// dropout active. <c>Train</c> uses the likelihood of <see cref="DefineTrainingObjectives"/> instead.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
        => ExpectedPath(input);

    /// <inheritdoc/>
    /// <remarks>
    /// The mean cross-entropy of every value's mu-law class given all earlier values (van den Oord et al. 2016,
    /// Eq. 1 and Section 2.2), over the input window and the target horizon.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            return null;
        var (previous, classes) = TrainingRows(input, target);
        return new[] { new Training.TrainingObjective<T>(new[] { previous, classes }, data => ClassLoss(data[0], data[1])) };
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc/>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (previous, classes) = TrainingRows(input, target);
        return InInferenceMode(() => Engine.TensorSum(ClassLoss(previous, classes)));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Declares the layout of the network. A model saved with a point forecast head (version 0), or with a residual output
    /// in the last block (version 1), has other layers, so it is refused.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("WaveNet.$muLawOutputLayout", 2,
            "This WaveNet model was saved by a version with a different network, so it cannot be loaded. Train the model again and "
            + "save it with this version.");
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, GetModelMetadata performs a supporting step in the workflow. It keeps the WaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        int receptiveField = _numStacks * (_kernelSize - 1) * ((1 << _dilationDepth) - 1) + 1;

        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "WaveNet" },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", _forecastHorizon },
                { "ResidualChannels", _residualChannels },
                { "SkipChannels", _skipChannels },
                { "DilationDepth", _dilationDepth },
                { "NumStacks", _numStacks },
                { "ReceptiveField", receptiveField },
                { "MuLawLevels", _muLawLevels },
                { "NumSamples", _numSamples },
                { "MuLawScaling", _muLawScaling.ToString() },
                { "MuLawScalingRange", _muLawScalingRange },
                { "Temperature", _temperature },
                { "NumKnownFutureFeatures", _numKnown },
                { "UseGatedActivations", _useGatedActivations },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes WaveNet-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the WaveNet architecture be reused later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads WaveNet-specific configuration during deserialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the WaveNet architecture be reused later.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// The point forecast is the median of <c>NumSamples</c> sampled paths, [batch, horizon, features]; quantile levels
    /// return the quantiles of the same paths, [batch, horizon, features x levels], the levels of one feature next to
    /// each other. A forecast is repeatable: the paths come from a generator seeded with the architecture's explicit seed,
    /// else the options' <c>Seed</c>.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> WaveNet plays out the future many times, one step after another. The middle of those
    /// futures is the forecast, and their spread shows how sure it is.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is not { Length: > 0 })
            return _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);

        ForecastQuantiles<T>.ValidateLevels(quantiles);
        if (!_useNativeMode)
            throw new NotSupportedException(
                "WaveNet does not support quantile forecasting from an ONNX graph, which holds the point forecast only. "
                + "Pass null for a point forecast, or use the native model.");
        return SampledForecast(historicalData, _forecastHorizon, quantiles);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the WaveNet architecture.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        // The native model generates one value at a time, so any number of steps is one run.
        if (_useNativeMode)
            return InInferenceMode(() => SampledForecast(input, steps, Median));

        var predictions = new List<Tensor<T>>();
        var currentInput = input;

        int stepsRemaining = steps;
        while (stepsRemaining > 0)
        {
            var prediction = Forecast(currentInput, null);
            predictions.Add(prediction);

            int stepsUsed = Math.Min(_forecastHorizon, stepsRemaining);
            stepsRemaining -= stepsUsed;

            if (stepsRemaining > 0)
            {
                currentInput = ShiftInputWithPredictions(currentInput, prediction, stepsUsed);
            }
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, Evaluate performs a supporting step in the workflow. It keeps the WaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();

        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);

        return metrics;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the WaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the WaveNet architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        int receptiveField = _numStacks * (_kernelSize - 1) * ((1 << _dilationDepth) - 1) + 1;

        return new Dictionary<string, T>
        {
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["ResidualChannels"] = NumOps.FromDouble(_residualChannels),
            ["SkipChannels"] = NumOps.FromDouble(_skipChannels),
            ["ReceptiveField"] = NumOps.FromDouble(receptiveField),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// The logits of the class of the value that follows each step.
    /// </summary>
    /// <param name="previous">The companded value before each step and the known covariates of the step, [rows, steps, 1 + known].</param>
    /// <param name="history">
    /// For every block the residual values just before <paramref name="previous"/>, [rows, (kernel - 1) x dilation,
    /// channels], replaced by those that end this call; null for a series start, whose history is zero.
    /// </param>
    /// <param name="activations">Receives the output of every block.</param>
    /// <returns>The logits [rows, steps, classes].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The WaveNet forward pass:
    ///
    /// 1. <b>Input Projection</b>: Transform input to residual channels
    ///
    /// 2. <b>For each dilated block</b>:
    ///    a. Compute filter output: tanh(filter_layer(x))
    ///    b. Compute gate output: sigmoid(gate_layer(x))
    ///    c. Gated activation: filter * gate
    ///    d. Compute residual output: residual_layer(gated)
    ///    e. Add to input for next layer: x = x + residual
    ///    f. Compute skip output: skip_layer(gated)
    ///    g. Accumulate skip: total_skip += skip
    ///
    /// 3. <b>Output</b>: Apply ReLU and project the skip sum to one score per mu-law class
    /// </para>
    /// </remarks>
    private Tensor<T> Logits(Tensor<T> previous, Tensor<T>[]? history = null, Dictionary<string, Tensor<T>>? activations = null)
    {
        if (_inputProjection is null || _output1 is null || _output2 is null)
            throw new InvalidOperationException(
                "WaveNet has no input projection or output layers to run: the layers are not bound.");

        var residual = _inputProjection.Forward(previous);
        activations?.Add("InputProjection", residual.Clone());

        Tensor<T>? totalSkip = null;
        for (int blockIndex = 0; blockIndex < BlockCount; blockIndex++)
        {
            var block = BlockLayers(blockIndex);
            // The convolutions see the block's own past and nothing later. Both are built without padding.
            int past = BlockHistoryLength(blockIndex);
            var before = history is null ? new Tensor<T>(new[] { residual.Shape[0], past, _residualChannels }) : history[blockIndex];
            var extended = Engine.TensorConcatenate(new[] { before, residual }, 1);
            if (history is not null)
                history[blockIndex] = Engine.TensorNarrow(extended, 1, extended.Shape[1] - past, past).Contiguous();

            // tanh(W_f * x) x sigmoid(W_g * x), both causal dilated convolutions (Eq. 2), or the tanh alone.
            int layer = 0;
            var output = CausalConv1D(block[layer++], extended, 0);
            if (_useGatedActivations)
                output = Engine.TensorMultiply(output, CausalConv1D(block[layer++], extended, 0));
            if (_dropout > 0)
                output = block[layer++].Forward(output);
            var skip = block[layer++].Forward(output);
            totalSkip = totalSkip is null ? skip : Engine.TensorAdd(totalSkip, skip);
            if (layer < block.Count)
                residual = Engine.TensorAdd(residual, block[layer].Forward(output));
            activations?.Add($"ResidualBlock_{blockIndex}", residual.Clone());
        }

        // Output layers: relu(sum of skips) -> 1x1 -> relu -> 1x1 (Sec. 2.4, Fig. 4)
        var logits = _output2.Forward(_output1.Forward(Engine.ReLU(totalSkip ?? residual)));
        if (logits.Rank != 3 || logits.Shape[2] != _muLawLevels)
            throw new InvalidOperationException(
                $"WaveNet's output layer gives [{string.Join(", ", logits.Shape.ToArray())}], but it needs {_muLawLevels} values per step, "
                + "one per mu-law class.");
        activations?.Add("ClassLogits", logits.Clone());
        return logits;
    }

    /// <summary>The past steps block <paramref name="blockIndex"/> convolves over: every stack repeats the dilations
    /// 1, 2, ..., 2^(dilationDepth - 1).</summary>
    private int BlockHistoryLength(int blockIndex) => (_kernelSize - 1) * (1 << (blockIndex % _dilationDepth));

    private static readonly double[] Median = { 0.5 };

    /// <summary>
    /// A window as one row of raw values per batch entry and feature, with the center and scale of each row:
    /// amplitude = (value - center) / scale. <c>Known</c> holds the covariates [rows, steps + horizon, known], and is
    /// empty without any.
    /// </summary>
    private (double[] Values, int Rows, int Steps, double[] Center, double[] Scale, double[] Known) SeriesRows(Tensor<T> input, int horizon)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var sequence = AsSequence(input);
        int columns = _numFeatures + _numKnown;
        if (sequence.Rank != 3 || sequence.Shape[1] == 0 || sequence.Shape[2] != columns)
            throw new ArgumentException(
                $"WaveNet expects [batch, time, {columns}] input, got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));

        int batch = sequence.Shape[0], rows = batch * _numFeatures, steps = sequence.Shape[1];
        var known = Array.Empty<double>();
        if (_numKnown > 0)
        {
            if (steps < _lookbackWindow + horizon)
                throw new ArgumentException(
                    $"With NumKnownFutureFeatures = {_numKnown}, WaveNet needs the known values of the horizon too: "
                    + $"{_lookbackWindow} + {horizon} time steps, got {steps}.", nameof(input));
            steps = _lookbackWindow;
            int all = steps + horizon;
            double[] covariates = Engine.TensorSlice(
                sequence.Contiguous(), new[] { 0, 0, _numFeatures }, new[] { batch, all, _numKnown }).Contiguous().Cast<double>().ToArray();
            if (covariates.Any(v => double.IsNaN(v) || double.IsInfinity(v)))
                throw new ArgumentException("WaveNet needs finite known values.", nameof(input));
            known = new double[rows * all * _numKnown];
            for (int r = 0; r < rows; r++)
                Array.Copy(covariates, r / _numFeatures * all * _numKnown, known, r * all * _numKnown, all * _numKnown);
            sequence = Engine.TensorSlice(sequence.Contiguous(), new[] { 0, 0, 0 }, new[] { batch, steps, _numFeatures });
        }

        double[] values = Engine.TensorPermute(sequence, new[] { 0, 2, 1 }).Contiguous().Cast<double>().ToArray();
        var center = new double[rows];
        var scale = new double[rows];
        for (int r = 0; r < rows; r++)
            (center[r], scale[r]) = AmplitudeScale(new ReadOnlySpan<double>(values, r * steps, steps));
        return (values, rows, steps, center, scale, known);
    }

    /// <summary>The center and scale of one window under the configured scaling. A window without spread gets the scale 1.</summary>
    private (double Center, double Scale) AmplitudeScale(ReadOnlySpan<double> window)
    {
        double sum = 0, largest = 0;
        foreach (double value in window)
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
                throw new ArgumentException("WaveNet needs finite input values.", nameof(window));
            sum += value;
            largest = Math.Max(largest, Math.Abs(value));
        }

        if (_muLawScaling == MuLawScaling.None)
            return (0, 1);
        if (_muLawScaling == MuLawScaling.MaximumAbsolute)
            return (0, largest > 0 ? _muLawScalingRange * largest : 1);

        double mean = sum / window.Length, squares = 0;
        foreach (double value in window)
            squares += (value - mean) * (value - mean);
        double deviation = Math.Sqrt(squares / window.Length);
        // A constant window's deviation is rounding noise relative to its values.
        return (mean, deviation > 1e-12 * largest ? _muLawScalingRange * deviation : 1);
    }

    /// <summary>The mu-law companded amplitude sign(x) ln(1 + mu |x|) / ln(1 + mu), limited to [-1, 1].</summary>
    private double Compand(double amplitude)
    {
        double mu = _muLawLevels - 1, x = Math.Max(-1, Math.Min(1, amplitude));
        return Math.Sign(x) * Math.Log(1 + mu * Math.Abs(x)) / Math.Log(1 + mu);
    }

    private double[] CompandedRows(double[] values, int steps, double[] center, double[] scale)
    {
        var companded = new double[values.Length];
        for (int i = 0; i < values.Length; i++)
            companded[i] = Compand((values[i] - center[i / steps]) / scale[i / steps]);
        return companded;
    }

    /// <summary>The companded value in the middle of a class.</summary>
    private double CompandedClass(int index) => 2.0 * index / (_muLawLevels - 1) - 1;

    /// <summary>The class nearest a companded value.</summary>
    private double NearestClass(double companded) => Math.Floor((companded + 1) / 2 * (_muLawLevels - 1) + 0.5);

    /// <summary>The amplitude of a companded value: the inverse of <see cref="Compand"/>.</summary>
    private double Expand(double companded)
        => Math.Sign(companded) * (Math.Pow(_muLawLevels, Math.Abs(companded)) - 1) / (_muLawLevels - 1);

    /// <summary>
    /// The network input of a series that starts with these values: a zero, then every companded value but the last
    /// <paramref name="omitted"/>, so step t holds the value before step t, next to the covariates known for step t
    /// itself. [rows, 1 + steps - omitted, 1 + known].
    /// </summary>
    private Tensor<T> PreviousValues(double[] companded, int rows, int omitted, double[] known)
    {
        int steps = companded.Length / rows, width = 1 + steps - omitted, columns = 1 + _numKnown;
        int knownSteps = _numKnown == 0 ? 0 : known.Length / (rows * _numKnown);
        var inputs = new double[rows * width * columns];
        for (int r = 0; r < rows; r++)
            for (int t = 0; t < width; t++)
            {
                int at = (r * width + t) * columns;
                inputs[at] = t == 0 ? 0 : companded[r * steps + t - 1];
                Array.Copy(known, (r * knownSteps + t) * _numKnown, inputs, at + 1, _numKnown);
            }

        return new Tensor<double>(inputs, new[] { rows, width, columns }).Cast<T>();
    }

    /// <summary>
    /// The training data of a batch of windows and the values that followed them: the companded value before every
    /// step, with the step's covariates, [rows, steps, 1 + known] and the class of the value at that step [rows, steps, 1].
    /// </summary>
    private (Tensor<T> Previous, Tensor<T> Classes) TrainingRows(Tensor<T> input, Tensor<T> target)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (values, rows, window, center, scale, known) = SeriesRows(input, _forecastHorizon);
        if (target.Length != rows * _forecastHorizon)
            throw new ArgumentException(
                $"The target holds {target.Length} values, but {rows / _numFeatures} window(s) x {_forecastHorizon} steps x {_numFeatures} "
                + $"feature(s) need {rows * _forecastHorizon}.", nameof(target));
        var byStep = Engine.Reshape(target.Contiguous(), new[] { rows / _numFeatures, _forecastHorizon, _numFeatures });
        double[] future = Engine.TensorPermute(byStep, new[] { 0, 2, 1 }).Contiguous().Cast<double>().ToArray();

        int steps = window + _forecastHorizon;
        var companded = new double[rows * steps];
        var classes = new double[rows * steps];
        for (int r = 0; r < rows; r++)
        {
            for (int t = 0; t < steps; t++)
            {
                double value = t < window ? values[r * window + t] : future[r * _forecastHorizon + t - window];
                if (double.IsNaN(value) || double.IsInfinity(value))
                    throw new ArgumentException("WaveNet needs finite target values.", nameof(target));
                double amplitude = (value - center[r]) / scale[r];
                companded[r * steps + t] = Compand(amplitude);
                classes[r * steps + t] = NearestClass(companded[r * steps + t]);
            }
        }

        return (PreviousValues(companded, rows, omitted: 1, known), new Tensor<double>(classes, new[] { rows, steps, 1 }).Cast<T>());
    }

    /// <summary>The mean cross-entropy of the classes [rows, steps, 1] under the network's softmax.</summary>
    private Tensor<T> ClassLoss(Tensor<T> previous, Tensor<T> classes)
    {
        var logProbability = Engine.TensorLogSoftmax(Logits(previous), axis: -1);                       // [R, S, K]
        // One-hot rows from class numbers: 1 - |class - k| is 1 at the class and at most 0 everywhere else.
        var shape = logProbability.Shape.ToArray();
        var distance = Engine.TensorAbs(Engine.TensorSubtract(
            Engine.TensorBroadcastTo(classes, shape), Engine.TensorBroadcastTo(ClassAxis(k => k), shape)));
        var oneHot = Engine.ReLU(Engine.TensorAddScalar(Engine.TensorNegate(distance), NumOps.One));
        var picked = Engine.ReduceSum(Engine.TensorMultiply(oneHot, logProbability), null, keepDims: false);
        return Engine.TensorNegate(Engine.TensorDivideScalar(picked, NumOps.FromDouble(classes.Length)));
    }

    /// <summary>One number per class, [1, 1, classes].</summary>
    private Tensor<T> ClassAxis(Func<int, double> value)
        => new Tensor<double>(Enumerable.Range(0, _muLawLevels).Select(value).ToArray(), new[] { 1, 1, _muLawLevels }).Cast<T>();

    /// <summary>Runs the window and keeps every block's history, ready to continue one value at a time.</summary>
    /// <returns>The logits of the first forecast step [rows, 1, classes], and the histories.</returns>
    private (Tensor<T> Logits, Tensor<T>[] History) Encode(
        double[] values, int rows, double[] center, double[] scale, double[] known)
    {
        int steps = values.Length / rows;
        var history = new Tensor<T>[BlockCount];
        for (int block = 0; block < history.Length; block++)
            history[block] = new Tensor<T>(new[] { rows, BlockHistoryLength(block), _residualChannels });
        var logits = Logits(PreviousValues(CompandedRows(values, steps, center, scale), rows, omitted: 0, known), history);
        return (Engine.TensorNarrow(logits, 1, steps, 1).Contiguous(), history);
    }

    /// <summary>
    /// The quantiles of sampled future paths, laid out like the input: [batch, steps, features x levels] for a batch
    /// with a feature axis, [batch, steps x levels] for a batch of single series, and a flat vector for one series.
    /// </summary>
    private Tensor<T> SampledForecast(Tensor<T> input, int steps, double[] quantiles)
    {
        if (steps < 1)
            throw new ArgumentOutOfRangeException(nameof(steps), steps, "At least one step must be forecast.");

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (values, rows, window, center, scale, known) = SeriesRows(input, steps);
        int knownPerRow = known.Length / rows;
        var samples = new double[rows * steps * _numSamples];
        int rowsPerBatch = Math.Max(1, MaximumPathsPerBatch / _numSamples);
        for (int first = 0; first < rows; first += rowsPerBatch)
        {
            int count = Math.Min(rowsPerBatch, rows - first);
            SamplePaths(
                values.Skip(first * window).Take(count * window).ToArray(), count,
                center.Skip(first).Take(count).ToArray(), scale.Skip(first).Take(count).ToArray(),
                known.Skip(first * knownPerRow).Take(count * knownPerRow).ToArray(),
                steps, new Span<double>(samples, first * steps * _numSamples, count * steps * _numSamples));
        }

        var levels = ForecastQuantiles<T>.OfSamples(
            new Tensor<double>(samples, new[] { rows, steps, _numSamples }).Cast<T>(), quantiles);        // [B x F, H, Q]
        int batch = rows / _numFeatures, width = _numFeatures * quantiles.Length;
        var byFeature = Engine.Reshape(levels.Contiguous(), new[] { batch, _numFeatures, steps, quantiles.Length });
        var byStep = Engine.TensorPermute(byFeature, new[] { 0, 2, 1, 3 }).Contiguous();                    // [B, H, F, Q]
        return Engine.Reshape(byStep, IsUnbatchedSeries(input)
            ? new[] { steps * width }
            : input.Rank == 2 ? new[] { batch, steps * width } : new[] { batch, steps, width });
    }

    /// <summary>
    /// Samples <c>NumSamples</c> paths per row into <paramref name="samples"/> [rows, steps, paths], in the units of the
    /// input. Every row has its own generator with the same seed, so a series' forecast does not depend on its batch.
    /// </summary>
    private void SamplePaths(
        double[] values, int rows, double[] center, double[] scale, double[] known, int steps, Span<double> samples)
    {
        // An explicit architecture seed wins over the options' seed, as it does for the weights.
        int seed = (Architecture.HasExplicitRandomSeed ? Architecture.RandomSeed : _options.Seed) ?? DefaultForecastSeed;
        var generators = new Random[rows];
        for (int r = 0; r < rows; r++)
            generators[r] = RandomHelper.CreateSeededRandom(seed);

        var (logits, history) = Encode(values, rows, center, scale, known);
        int window = values.Length / rows, columns = 1 + _numKnown;
        int paths = rows * _numSamples;
        for (int h = 0; h < steps; h++)
        {
            double[] probabilities = Engine.Softmax(Tempered(logits), axis: -1).Contiguous().Cast<double>().ToArray();
            int distributions = probabilities.Length / _muLawLevels;      // one per row at first, then one per path
            var drawn = new double[paths * columns];
            for (int path = 0; path < paths; path++)
            {
                int row = path / _numSamples;
                int source = distributions == rows ? row : path;
                int index = DrawClass(
                    new ReadOnlySpan<double>(probabilities, source * _muLawLevels, _muLawLevels), generators[row].NextDouble());
                drawn[path * columns] = CompandedClass(index);
                if (h < steps - 1)
                    Array.Copy(
                        known, (row * (window + steps) + window + h + 1) * _numKnown, drawn, path * columns + 1, _numKnown);
                samples[(row * steps + h) * _numSamples + path % _numSamples] =
                    center[row] + scale[row] * Expand(CompandedClass(index));
            }

            if (h == steps - 1)
                break;
            if (h == 0 && _numSamples > 1)
                for (int block = 0; block < history.Length; block++)
                    history[block] = Engine.TensorRepeatInterleave(history[block], _numSamples, 0);
            logits = Logits(new Tensor<double>(drawn, new[] { paths, 1, columns }).Cast<T>(), history);
        }
    }

    /// <summary>
    /// The class scores divided by the temperature. At 0 only the most likely class of each row keeps a chance.
    /// </summary>
    private Tensor<T> Tempered(Tensor<T> logits)
    {
        if (_temperature == 1.0)
            return logits;
        double[] scores = logits.Contiguous().Cast<double>().ToArray();
        for (int first = 0; first < scores.Length; first += _muLawLevels)
        {
            // Relative to the largest score, so a small temperature cannot overflow.
            double largest = double.NegativeInfinity;
            int best = first;
            for (int k = first; k < first + _muLawLevels; k++)
            {
                if (double.IsNaN(scores[k])) largest = double.NaN;
                if (scores[k] > largest) (largest, best) = (scores[k], k);
            }

            for (int k = first; k < first + _muLawLevels; k++)
                scores[k] = double.IsNaN(largest) ? double.NaN
                    : _temperature > 0 ? Math.Max((scores[k] - largest) / _temperature, -1000)
                    : k == best ? 0 : -1000;
        }

        return new Tensor<double>(scores, logits.Shape.ToArray()).Cast<T>();
    }

    /// <summary>The class whose share of the cumulative probability holds <paramref name="uniform"/>.</summary>
    private static int DrawClass(ReadOnlySpan<double> probabilities, double uniform)
    {
        double total = 0;
        foreach (double probability in probabilities)
            total += probability;
        if (double.IsNaN(total) || double.IsInfinity(total))
            throw new InvalidOperationException(
                "WaveNet's class probabilities are not finite, so no forecast can be sampled. The model has probably diverged in training.");

        double threshold = uniform * total, cumulative = 0;
        int last = 0;
        for (int k = 0; k < probabilities.Length; k++)
        {
            if (probabilities[k] <= 0) continue;
            last = k;
            cumulative += probabilities[k];
            if (cumulative > threshold) return k;
        }

        return last;
    }

    /// <summary>
    /// The path [batch, horizon, features] that feeds back each step's expected companded value and returns its expected
    /// amplitude, recorded for training.
    /// </summary>
    private Tensor<T> ExpectedPath(Tensor<T> input)
    {
        var (values, rows, window, center, scale, known) = SeriesRows(input, _forecastHorizon);
        var oneStep = new[] { rows, 1, _muLawLevels };
        var amplitudes = Engine.TensorBroadcastTo(ClassAxis(k => Expand(CompandedClass(k))), oneStep);
        var companded = Engine.TensorBroadcastTo(ClassAxis(CompandedClass), oneStep);
        var (logits, history) = Encode(values, rows, center, scale, known);

        var steps = new Tensor<T>[_forecastHorizon];
        for (int h = 0; h < _forecastHorizon; h++)
        {
            var probabilities = Engine.Softmax(logits, axis: -1);
            steps[h] = Engine.ReduceSum(Engine.TensorMultiply(probabilities, amplitudes), new[] { 2 }, keepDims: true);
            if (h == _forecastHorizon - 1) break;
            var next = Engine.ReduceSum(Engine.TensorMultiply(probabilities, companded), new[] { 2 }, keepDims: true);
            if (_numKnown > 0)
            {
                var covariates = new double[rows * _numKnown];
                for (int r = 0; r < rows; r++)
                    Array.Copy(
                        known, (r * (window + _forecastHorizon) + window + h + 1) * _numKnown, covariates, r * _numKnown, _numKnown);
                next = Engine.TensorConcatenate(
                    new[] { next, new Tensor<double>(covariates, new[] { rows, 1, _numKnown }).Cast<T>() }, 2);
            }

            logits = Logits(next, history);
        }

        var path = Engine.Reshape(steps.Length == 1 ? steps[0] : Engine.TensorConcatenate(steps, 1), new[] { rows, _forecastHorizon });
        Tensor<T> EveryStep(double[] perRow) => Engine.TensorBroadcastTo(
            new Tensor<double>(perRow, new[] { rows, 1 }).Cast<T>(), new[] { rows, _forecastHorizon });
        var restored = Engine.TensorAdd(Engine.TensorMultiply(path, EveryStep(scale)), EveryStep(center));

        int batch = rows / _numFeatures;
        var byStep = Engine.TensorPermute(
            Engine.Reshape(restored, new[] { batch, _numFeatures, _forecastHorizon }), new[] { 0, 2, 1 }).Contiguous();
        return Engine.Reshape(byStep, IsUnbatchedSeries(input)
            ? new[] { _forecastHorizon * _numFeatures }
            : input.Rank == 2 ? new[] { batch, _forecastHorizon } : new[] { batch, _forecastHorizon, _numFeatures });
    }

    /// <summary>A bare series <c>[steps]</c> or one <c>[steps, features]</c> window, forecast as one vector.</summary>
    private bool IsUnbatchedSeries(Tensor<T> input)
        => input.Rank == 1 || (input.Rank == 2 && (_numFeatures + _numKnown != 1 || input.Shape[1] == 1));

    /// <summary>
    /// The input as <c>[batch, steps, features]</c>: a bare series <c>[steps]</c> and a univariate batch
    /// <c>[batch, steps]</c> gain the missing axes.
    /// </summary>
    private Tensor<T> AsSequence(Tensor<T> input)
    {
        if (input.Rank == 1)
            return Engine.Reshape(input, new[] { 1, input.Length / (_numFeatures + _numKnown), _numFeatures + _numKnown });
        if (input.Rank == 2 && !IsUnbatchedSeries(input))
            return Engine.Reshape(input, new[] { input.Shape[0], input.Shape[1], 1 });
        if (input.Rank == 2)
            return Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] });
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>The layers are not a plain chain: the filter and gate convolutions run causally on the steps axis,
    /// and every block adds its residual and skip. The activations are those of one run over the window, one row per
    /// batch entry and feature.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var activations = new Dictionary<string, Tensor<T>>();
        if (!_useNativeMode || Layers.Count == 0)
            return activations;
        InInferenceMode(() =>
        {
            var (values, rows, steps, center, scale, known) = SeriesRows(input, _numKnown > 0 ? _forecastHorizon : 0);
            var companded = CompandedRows(values, steps, center, scale);
            return Logits(PreviousValues(companded, rows, omitted: 0, known), activations: activations);
        });
        return activations;
    }

    /// <summary>
    /// Performs native mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, ForecastNative produces predictions from input data. This is the main inference step of the WaveNet architecture.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return SampledForecast(input, _forecastHorizon, Median);
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, ForecastOnnx produces predictions from input data. This is the main inference step of the WaveNet architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData.AsSpan(0, input.Length));

        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        var inputMeta = OnnxSession.InputMetadata;
        string inputName = inputMeta.Keys.First();

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), outputData.AsSpan(0, (int)outputTensor.Length));

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    #endregion

    #region Helper Methods



    /// <summary>
    /// Shifts the input tensor by incorporating new predictions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, ShiftInputWithPredictions produces predictions from input data. This is the main inference step of the WaveNet architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        int batchSize = input.Shape[0];
        int inputLen = input.Length / batchSize;

        var shifted = new Tensor<T>(input._shape);

        for (int b = 0; b < batchSize; b++)
        {
            for (int t = 0; t < inputLen - stepsUsed; t++)
            {
                int srcIdx = b * inputLen + t + stepsUsed;
                int dstIdx = b * inputLen + t;

                if (srcIdx < input.Length && dstIdx < shifted.Length)
                {
                    shifted.Data.Span[dstIdx] = input.Data.Span[srcIdx];
                }
            }

            for (int t = 0; t < stepsUsed; t++)
            {
                int srcIdx = b * _forecastHorizon + t;
                int dstIdx = b * inputLen + (inputLen - stepsUsed + t);

                if (srcIdx < predictions.Length && dstIdx < shifted.Length)
                {
                    shifted.Data.Span[dstIdx] = predictions.Data.Span[srcIdx];
                }
            }
        }

        return shifted;
    }

    /// <summary>
    /// Concatenates multiple prediction tensors into a single result.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, ConcatenatePredictions produces predictions from input data. This is the main inference step of the WaveNet architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        if (predictions.Count == 0)
            return new Tensor<T>(new[] { 1, totalSteps });

        int batchSize = predictions[0].Shape[0];
        if (batchSize > 0 && totalSteps > 0 && predictions.TrueForAll(p => p.Length / batchSize * batchSize <= p.Length))
        {
            // Row b takes the leading steps of each prediction's row b (rows are p.Length / batchSize long), then zeros (detached).
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var parts = new List<Tensor<T>>();
            int filled = 0;
            foreach (var p in predictions)
            {
                int rowLength = p.Length / batchSize;
                int take = Math.Min(rowLength, totalSteps - filled);
                if (take <= 0)
                    continue;
                var rows = Engine.Reshape(
                    Engine.TensorNarrow(Engine.Reshape(p.Contiguous(), new[] { p.Length }), 0, 0, batchSize * rowLength).Contiguous(),
                    new[] { batchSize, rowLength });
                parts.Add(Engine.TensorSlice(rows, new[] { 0, 0 }, new[] { batchSize, take }));
                filled += take;
            }
            if (filled < totalSteps)
                parts.Add(new Tensor<T>(new[] { batchSize, totalSteps - filled }));
            return parts.Count == 1 ? parts[0].Contiguous() : Engine.TensorConcatenate(parts.ToArray(), 1);
        }

        var result = new Tensor<T>(new[] { batchSize, totalSteps });

        int currentStep = 0;
        foreach (var pred in predictions)
        {
            int predLen = pred.Length / batchSize;
            int stepsToCopy = Math.Min(predLen, totalSteps - currentStep);

            for (int b = 0; b < batchSize; b++)
            {
                for (int t = 0; t < stepsToCopy; t++)
                {
                    int srcIdx = b * predLen + t;
                    int dstIdx = b * totalSteps + currentStep + t;

                    if (srcIdx < pred.Length && dstIdx < result.Length)
                    {
                        result.Data.Span[dstIdx] = pred.Data.Span[srcIdx];
                    }
                }
            }

            currentStep += stepsToCopy;
            if (currentStep >= totalSteps) break;
        }

        return result;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases managed resources used by this model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the WaveNet model, Dispose performs a supporting step in the workflow. It keeps the WaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxSession?.Dispose();
        }
        base.Dispose(disposing);
    }

    #endregion
}

