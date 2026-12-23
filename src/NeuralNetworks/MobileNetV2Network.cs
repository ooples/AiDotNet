using AiDotNet.LearningRateSchedulers;
using AiDotNet.ModelLoading;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Validation;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Implements the MobileNetV2 architecture for efficient mobile inference.
/// </summary>
/// <remarks>
/// <para>
/// MobileNetV2 (Sandler et al., 2018) introduced the inverted residual structure with
/// linear bottlenecks, making it highly efficient for mobile and embedded vision applications.
/// </para>
/// <para>
/// Architecture overview:
/// <code>
/// Input (3x224x224)
///   ↓
/// Conv 3x3, 32, stride 2 → BN → ReLU6
///   ↓
/// InvertedResidual (t=1, c=16, n=1, s=1)
///   ↓
/// InvertedResidual (t=6, c=24, n=2, s=2)
///   ↓
/// InvertedResidual (t=6, c=32, n=3, s=2)
///   ↓
/// InvertedResidual (t=6, c=64, n=4, s=2)
///   ↓
/// InvertedResidual (t=6, c=96, n=3, s=1)
///   ↓
/// InvertedResidual (t=6, c=160, n=3, s=2)
///   ↓
/// InvertedResidual (t=6, c=320, n=1, s=1)
///   ↓
/// Conv 1x1, 1280 → BN → ReLU6
///   ↓
/// Global Average Pool (1x1)
///   ↓
/// FC (num_classes)
/// </code>
/// Where t=expansion, c=output channels, n=repeat count, s=stride.
/// </para>
/// <para>
/// <b>For Beginners:</b> MobileNetV2 is designed to be efficient on mobile devices.
///
/// Key innovations:
/// - Inverted Residuals: Expand → Depthwise Conv → Project (opposite of traditional bottlenecks)
/// - Linear Bottlenecks: No activation after the projection layer (preserves information)
/// - ReLU6: Activation capped at 6 for better quantization on mobile devices
/// - Depthwise Separable Convolutions: Much fewer parameters than standard convolutions
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MobileNetV2: Inverted Residuals and Linear Bottlenecks", "https://arxiv.org/abs/1801.04381", Year = 2018, Authors = "Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen")]
[PaperOptimizer(OptimizerKind.RmsProp, Momentum = 0.9, Rho = 0.9, Epsilon = 1.0,
                LearningRate = 0.045, WeightDecay = 0.00004, ReferenceBatchSize = 96,
                Schedule = LearningRateSchedulerType.Exponential, DecayRate = 0.98,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Sandler et al. 2018, Sec. 6.1: RMSProp with decay and momentum 0.9, weight decay 0.00004, an initial learning rate of 0.045 decayed by 0.98 per epoch, batch size 96. The epsilon (1.0) is the default of the official TensorFlow-Slim training script.")]
public partial class MobileNetV2Network<T> : ConvolutionalClassifierBase<T>
{
    /// <inheritdoc/>
    /// <remarks>Its layers are sized from its options, not its architecture (#2147).</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc/>
    /// <remarks>An architecture may state the image it is configured for, height x width x channels (#2147).</remarks>
    protected override IReadOnlyCollection<int>? ArchitectureInputSizesFromOptions =>
        new[] { _configuration.InputHeight * _configuration.InputWidth * _configuration.InputChannels };

    private readonly MobileNetV2Options _options;

    /// <inheritdoc/>
    protected override bool FusedTrainingDisabledByConfiguration => _options is not null && _options.DisableFusedOptimizerStep;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly MobileNetV2Configuration _configuration;

    /// <summary>
    /// Gets the width multiplier used by this network.
    /// </summary>
    public MobileNetV2WidthMultiplier WidthMultiplier => _configuration.WidthMultiplier;

    /// <summary>
    /// Gets the number of output classes.
    /// </summary>
    public int NumClasses => _configuration.NumClasses;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public MobileNetV2Network()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3,
            outputSize: 1000),
            configuration: new MobileNetV2Configuration(MobileNetV2WidthMultiplier.Alpha100, 1000))
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV2Network{T}"/> class.
    /// </summary>
    /// <param name="architecture">The architecture defining the structure of the neural network.</param>
    /// <param name="configuration">The MobileNetV2-specific configuration.</param>
    /// <param name="optimizer">Optional optimizer for training (default: the paper's RMSProp).</param>
    /// <param name="lossFunction">Optional loss function (default: cross-entropy with logits).</param>
    /// <param name="options">Weights to load, dropout, label smoothing and training settings; null for the published values.</param>
    public MobileNetV2Network(NeuralNetworkArchitecture<T> architecture,
        MobileNetV2Configuration configuration,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        MobileNetV2Options? options = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), (options ??= new MobileNetV2Options()).MaxGradNorm)
    {
        _options = new MobileNetV2Options(options);
        _options.Validate();
        Options = _options;
        // The configured value itself, not the virtual FusedTrainingDisabledByConfiguration: a subclass override would
        // run here before that subclass is initialized. The base's later resets read the virtual, after construction.
        IsFusedTrainingDisabled = options.DisableFusedOptimizerStep;
        Guard.NotNull(configuration);
        _configuration = configuration;

        ArchitectureValidator.ValidateInputType(
            architecture,
            InputType.ThreeDimensional,
            nameof(MobileNetV2Network<T>));

        _optimizer = optimizer ?? TensorFlowRmsProp();

        InitializeLayers();
    }

    /// <summary>
    /// The generated MobileNetV2 stack keeps nothing between calls, so each Predict frees its GPU intermediates when it
    /// ends instead of leaving them to the finalizer (a b16 inference loop held 1,300+ dead convolution outputs, about
    /// 450 MB at peak). Caller-supplied <c>Architecture.Layers</c> may carry a tensor between calls, so they keep the
    /// default; so do layers added afterwards and derived types, as for <see cref="ResNetNetwork{T}"/>.
    /// </summary>
    protected override bool ReleasesInferenceIntermediates =>
        GetType() == typeof(MobileNetV2Network<T>) && Architecture.Layers is not { Count: > 0 }
        && LayersMatchTheGeneratedStack();

    private protected override ImageClassifierOptions Settings => _options;

    private protected override int ClassCount => _configuration.NumClasses;

    private protected override int[] ImageShape => _configuration.InputShape;

    private protected override string ClassifierName => "classifier.1.";

    private protected override IEnumerable<ILayer<T>> BuildLayers() =>
        LayerHelper<T>.CreateDefaultMobileNetV2Layers(_configuration, _options.DropoutRate);

    private protected override void ReadWeights(TorchTensorSource source)
    {
        ReadConvolution(source, Layers[0], Layers[1], "features.0.0.", "features.0.1.");
        int feature = 1, at = 3;
        for (; Layers[at] is InvertedResidualBlock<T> block; at++, feature++)
        {
            string name = $"features.{feature}.conv.";
            int step = 0;
            if (block.Expansion is { } expansion)
                ReadConvolution(source, expansion.Convolution, expansion.Norm, $"{name}{step}.0.", $"{name}{step++}.1.");
            ReadConvolution(source, block.Depthwise.Convolution, block.Depthwise.Norm, $"{name}{step}.0.", $"{name}{step++}.1.");
            ReadConvolution(source, block.Projection.Convolution, block.Projection.Norm, $"{name}{step}.", $"{name}{step + 1}.");
        }
        ReadConvolution(source, Layers[at], Layers[at + 1], $"features.{feature}.0.", $"features.{feature}.1.");
        ReadLinear(source, Layers[Layers.Count - 1], ClassifierName);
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
                { "NetworkType", "MobileNetV2Network" },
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
