using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Validation;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Implements the MobileNetV3 architecture for efficient mobile inference.
/// </summary>
/// <remarks>
/// <para>
/// MobileNetV3 (Howard et al., 2019) builds on MobileNetV2 with three key improvements:
/// 1. Hard-Swish activation: x * min(max(0, x+3), 6) / 6 - computationally efficient
/// 2. Squeeze-and-Excitation blocks: Adaptive channel weighting
/// 3. Efficient network head: Reduced computational cost in final layers
/// </para>
/// <para>
/// <b>For Beginners:</b> MobileNetV3 is the latest in the MobileNet family, optimized for
/// both accuracy and latency on mobile devices.
///
/// Key innovations over V2:
/// - Hard-Swish: A faster activation function that works better with quantization
/// - SE blocks: Helps the network learn which channels are most important
/// - Network search: The architecture was found using neural architecture search (NAS)
/// - Two variants: "Large" for higher accuracy, "Small" for extreme efficiency
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 224, 224 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new MobileNetV3Network&lt;float&gt;())
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Searching for MobileNetV3", "https://arxiv.org/abs/1905.02244", Year = 2019, Authors = "Andrew Howard, Mark Sandler, Grace Chu, Liang-Chieh Chen, Bo Chen, Mingxing Tan, Weijun Wang, Yukun Zhu, Ruoming Pang, Vijay Vasudevan, Quoc V. Le, Hartwig Adam")]
[PaperOptimizer(OptimizerKind.RmsProp, Momentum = 0.9, Rho = 0.9, Epsilon = 0.002, WeightDecay = 1e-5,
                LearningRate = 0.1, ReferenceBatchSize = 4096,
                Schedule = LearningRateSchedulerType.Step, StepSize = 3, DecayRate = 0.99,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Howard et al. 2019, Sec. 6.1.1: RMSProp with momentum 0.9, an initial learning rate of 0.1 at batch size 4096, a learning rate decay of 0.01 every 3 epochs (so 0.99 of it stays), and L2 weight decay 1e-5. The decay of the mean square (0.9) and the epsilon (0.002) are those of the official TensorFlow-Slim training command.")]
public partial class MobileNetV3Network<T> : ConvolutionalClassifierBase<T>
{
    /// <inheritdoc/>
    /// <remarks>Its layers are sized from its options, not its architecture (#2147).</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc/>
    /// <remarks>An architecture may state the image it is configured for, height x width x channels (#2147).</remarks>
    protected override IReadOnlyCollection<int>? ArchitectureInputSizesFromOptions =>
        new[] { _configuration.InputHeight * _configuration.InputWidth * _configuration.InputChannels };

    private readonly MobileNetV3Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly MobileNetV3Configuration _configuration;

    /// <summary>
    /// Gets the MobileNetV3 variant used by this network.
    /// </summary>
    public MobileNetV3Variant Variant => _configuration.Variant;

    /// <summary>
    /// Gets the number of output classes.
    /// </summary>
    public int NumClasses => _configuration.NumClasses;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public MobileNetV3Network()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3,
            outputSize: 1000),
            configuration: new MobileNetV3Configuration(MobileNetV3Variant.Large, 1000))
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV3Network{T}"/> class.
    /// </summary>
    /// <param name="architecture">The architecture defining the structure of the neural network.</param>
    /// <param name="configuration">The MobileNetV3-specific configuration.</param>
    /// <param name="optimizer">Optional optimizer for training (default: the paper's RMSProp).</param>
    /// <param name="lossFunction">Optional loss function (default: cross-entropy with logits).</param>
    /// <param name="options">Weights to load, dropout, label smoothing, stem and tail; null for the published values.</param>
    public MobileNetV3Network(NeuralNetworkArchitecture<T> architecture,
        MobileNetV3Configuration configuration,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MobileNetV3Options? options = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), (options ??= new MobileNetV3Options()).MaxGradNorm)
    {
        _options = new MobileNetV3Options(options);
        _options.Validate();
        Options = _options;
        Guard.NotNull(configuration);
        _configuration = configuration;

        ArchitectureValidator.ValidateInputType(
            architecture,
            InputType.ThreeDimensional,
            nameof(MobileNetV3Network<T>));

        _optimizer = optimizer ?? TensorFlowRmsProp();

        InitializeLayers();
    }

    private protected override ImageClassifierOptions Settings => _options;

    private protected override int ClassCount => _configuration.NumClasses;

    private protected override int[] ImageShape => _configuration.InputShape;

    private protected override string ClassifierName => "classifier.3.";

    private protected override IEnumerable<ILayer<T>> BuildLayers() =>
        LayerHelper<T>.CreateDefaultMobileNetV3Layers(_configuration, _options);

    private protected override void ReadWeights(TorchTensorSource source)
    {
        ReadConvolution(source, Layers[0], Layers[1], "features.0.0.", "features.0.1.");
        int feature = 1, at = 3;
        for (; Layers[at] is InvertedResidualBlock<T> block; at++, feature++)
        {
            string name = $"features.{feature}.block.";
            int step = 0;
            if (block.Expansion is { } expansion)
                ReadConvolution(source, expansion.Convolution, expansion.Norm, $"{name}{step}.0.", $"{name}{step++}.1.");
            ReadConvolution(source, block.Depthwise.Convolution, block.Depthwise.Norm, $"{name}{step}.0.", $"{name}{step++}.1.");
            block.SqueezeAndExcitation?.LoadTorchWeights(source, $"{name}{step++}.");
            ReadConvolution(source, block.Projection.Convolution, block.Projection.Norm, $"{name}{step}.0.", $"{name}{step}.1.");
        }
        ReadConvolution(source, Layers[at], Layers[at + 1], $"features.{feature}.0.", $"features.{feature}.1.");
        var dense = Layers.OfType<DenseLayer<T>>().ToArray();
        ReadLinear(source, dense[0], "classifier.0.");
        ReadLinear(source, dense[1], ClassifierName);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "MobileNetV3Network" },
                { "Variant", _configuration.Variant.ToString() },
                { "WidthMultiplier", _configuration.Alpha },
                { "NumClasses", _configuration.NumClasses },
                { "InputShape", $"{_configuration.InputChannels}x{_configuration.InputHeight}x{_configuration.InputWidth}" },
                { "LayerCount", Layers.Count },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
