using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Validation;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Implements the DenseNet (Densely Connected Convolutional Network) architecture.
/// </summary>
/// <remarks>
/// <para>
/// DenseNet (Huang et al., 2017) connects each layer to every other layer in a
/// feed-forward fashion. This creates strong gradient flow and feature reuse,
/// enabling very deep networks with fewer parameters.
/// </para>
/// <para>
/// Architecture overview:
/// <code>
/// Input (3x224x224)
///   ↓
/// Stem: Conv 7x7, stride 2 → BN → ReLU → MaxPool 3x3, stride 2
///   ↓
/// Dense Block 1 (6 layers, k=32) → Transition 1
///   ↓
/// Dense Block 2 (12 layers, k=32) → Transition 2
///   ↓
/// Dense Block 3 (24 layers, k=32) → Transition 3
///   ↓
/// Dense Block 4 (16 layers, k=32)
///   ↓
/// BN → ReLU → Global Average Pool → FC (num_classes)
/// </code>
/// </para>
/// <para>
/// <b>For Beginners:</b> DenseNet is designed to maximize information flow
/// through the network by connecting each layer directly to all subsequent layers.
///
/// Key innovations:
/// - Dense Connectivity: Each layer receives features from ALL previous layers
/// - Feature Reuse: Reduces redundant feature learning, fewer parameters
/// - Strong Gradient Flow: Direct connections help train very deep networks
/// - Compact Models: Can achieve similar accuracy with fewer parameters than ResNet
///
/// The "growth rate" (k) determines how many new feature maps each layer adds.
/// Typical values are 12, 24, or 32. Higher values increase capacity but also cost.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Densely Connected Convolutional Networks", "https://arxiv.org/abs/1608.06993", Year = 2017, Authors = "Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger")]
[PaperOptimizer(OptimizerKind.SgdMomentum, UseNesterov = true, Momentum = 0.9,
                LearningRate = 0.1, WeightDecay = 1e-4, ReferenceBatchSize = 64,
                Schedule = LearningRateSchedulerType.MultiStep, DecayRate = 0.1,
                MilestoneFractions = [0.5, 0.75],
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Huang et al. 2017, Sec. 4: SGD with Nesterov momentum 0.9 without dampening and weight decay 1e-4, initial learning rate 0.1 divided by 10 at 50% and 75% of the total epochs, batch size 64 on CIFAR (256 on ImageNet). The decay points are kept as the fractions the paper states rather than transcribed for one epoch count.")]
public partial class DenseNetNetwork<T> : ConvolutionalClassifierBase<T>
{
    /// <summary>
    /// The generated DenseNet keeps nothing between calls, so each Predict frees its GPU intermediates when it ends
    /// (#2383: without it every op allocated a fresh device buffer and process memory grew to 4.6-7.4 GB at b1-b16).
    /// Caller-supplied <c>Architecture.Layers</c> may carry a tensor between calls, so they keep the default.
    /// So do layers added to the generated stack afterwards, and a derived model may override Predict and keep a result
    /// itself: only this exact type, holding the stack it generated, opts in.
    /// </summary>
    protected override bool ReleasesInferenceIntermediates =>
        GetType() == typeof(DenseNetNetwork<T>) && Architecture.Layers is not { Count: > 0 } && LayersMatchTheGeneratedStack();

    /// <inheritdoc/>
    /// <remarks>Its layers are sized from its options, not its architecture (#2147).</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc/>
    /// <remarks>An architecture may state the image it is configured for, height x width x channels (#2147).</remarks>
    protected override IReadOnlyCollection<int>? ArchitectureInputSizesFromOptions =>
        new[] { _configuration.InputHeight * _configuration.InputWidth * _configuration.InputChannels };

    private readonly DenseNetOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly DenseNetConfiguration _configuration;

    /// <summary>
    /// Gets the DenseNet variant.
    /// </summary>
    public DenseNetVariant Variant => _configuration.Variant;

    /// <summary>
    /// Gets the number of output classes.
    /// </summary>
    public int NumClasses => _configuration.NumClasses;

    /// <summary>
    /// Gets the growth rate (k).
    /// </summary>
    public int GrowthRate => _configuration.GrowthRate;

    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public DenseNetNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3,
            outputSize: 1000),
            configuration: new DenseNetConfiguration(DenseNetVariant.DenseNet121, 1000))
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="DenseNetNetwork{T}"/> class.
    /// </summary>
    /// <param name="architecture">The architecture defining the structure of the neural network.</param>
    /// <param name="configuration">The DenseNet-specific configuration.</param>
    /// <param name="optimizer">Optional optimizer for training (default: Adam with lr=1e-4 and AMSGrad enabled via <c>new AdamOptimizer&lt;T, Tensor&lt;T&gt;, Tensor&lt;T&gt;&gt;(this, new AdamOptimizerOptions&lt;T, Tensor&lt;T&gt;, Tensor&lt;T&gt;&gt; { InitialLearningRate = 1e-4, UseAMSGrad = true })</c>).</param>
    /// <param name="lossFunction">Optional loss function (default: based on task type).</param>
    public DenseNetNetwork(NeuralNetworkArchitecture<T> architecture,
        DenseNetConfiguration configuration,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        DenseNetOptions? options = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossForGeneratedLogitsHead(architecture), (options ??= new DenseNetOptions()).MaxGradNorm)
    {
        _options = new DenseNetOptions(options);
        _options.Validate();
        Options = _options;
        Guard.NotNull(configuration);
        _configuration = configuration;

        ArchitectureValidator.ValidateInputType(
            architecture,
            InputType.ThreeDimensional,
            nameof(DenseNetNetwork<T>));

        _optimizer = optimizer ?? PublishedRecipe();

        InitializeLayers();
    }

    private protected override ImageClassifierOptions Settings => _options;

    private protected override int ClassCount => _configuration.NumClasses;

    private protected override int[] ImageShape => _configuration.InputShape;

    private protected override string ClassifierName => "classifier.";

    // The official training code gives the optimizer all parameters with one weight decay.
    private protected override bool DecaysEveryParameter => true;

    private protected override IEnumerable<ILayer<T>> BuildLayers() =>
        LayerHelper<T>.CreateDefaultDenseNetLayers(_configuration, _options);

    // torchvision's starting weights: convolutions N(0, 2 / fan-in), the classifier torch's default for linear layers.
    private protected override void Start(Random random, string name, int[] shape, Span<double> values)
    {
        if (shape.Length == 1)
        {
            base.Start(random, name, shape, values);
            return;
        }
        double fanIn = 1;
        for (int i = 1; i < shape.Length; i++) fanIn *= shape[i];
        for (int i = 0; i < values.Length; i++)
            values[i] = shape.Length == 4
                ? Math.Sqrt(2 / fanIn) * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble())
                : (2 * random.NextDouble() - 1) / Math.Sqrt(fanIn);
    }

    // The published files say denselayer1.norm.1.weight for the module's denselayer1.norm1.weight.
    private protected override string? PublishedName(string name)
    {
        foreach (string part in new[] { "norm1.", "norm2.", "conv1.", "conv2." })
        {
            int at = name.IndexOf("." + part, StringComparison.Ordinal);
            if (at > 0 && name.IndexOf("denselayer", StringComparison.Ordinal) >= 0) return name.Insert(at + 5, ".");
        }
        return null;
    }

    private protected override void ReadWeights(TorchTensorSource source)
    {
        ReadConvolution(source, Layers[0], Layers[1], "features.conv0.", "features.norm0.");
        int blocks = 0, last = Layers.Count - 1;
        int channels = ((ConvolutionalLayer<T>)Layers[0]).OutputDepth;
        foreach (var layer in Layers)
        {
            if (layer is DenseBlock<T> block)
            {
                blocks++;
                int number = 0;
                foreach (var dense in block.GetSubLayers().OfType<DenseBlockLayer<T>>())
                {
                    string name = $"features.denseblock{blocks}.denselayer{++number}.";
                    var parts = dense.GetSubLayers();
                    var bottleneck = (ConvolutionalLayer<T>)parts[1];
                    ReadNorm(source, parts[0], name + "norm1.", channels);
                    ReadConvolution(source, bottleneck, name + "conv1.");
                    ReadNorm(source, parts[2], name + "norm2.", bottleneck.OutputDepth);
                    ReadConvolution(source, parts[3], name + "conv2.");
                    channels += _configuration.GrowthRate;
                }
            }
            else if (layer is TransitionLayer<T> transition)
            {
                string name = $"features.transition{blocks}.";
                ReadNorm(source, transition.GetSubLayers().OfType<BatchNormalizationLayer<T>>().Single(), name + "norm.", channels);
                ReadConvolution(source, transition.GetSubLayers().OfType<ConvolutionalLayer<T>>().Single(), name + "conv.");
                channels = transition.OutputChannels;
            }
        }
        // torchvision calls it norm5 for any number of blocks.
        ReadNorm(source, Layers[last - 4], "features.norm5.", channels);
        ReadLinear(source, Layers[last], ClassifierName);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "DenseNetNetwork" },
                { "Variant", _configuration.Variant.ToString() },
                { "GrowthRate", _configuration.GrowthRate },
                { "NumClasses", _configuration.NumClasses },
                { "InputShape", $"{_configuration.InputChannels}x{_configuration.InputHeight}x{_configuration.InputWidth}" },
                { "LayerCount", Layers.Count },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
