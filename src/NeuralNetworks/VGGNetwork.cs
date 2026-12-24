using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Validation;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a VGG (Visual Geometry Group) neural network architecture for image classification.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// VGG networks are deep convolutional neural networks developed by the Visual Geometry Group at
/// Oxford University. They are characterized by their use of small (3x3) convolution filters stacked
/// in increasing depth, which allows them to learn complex hierarchical features.
/// </para>
/// <para>
/// <b>For Beginners:</b> VGG networks are one of the foundational architectures in deep learning for
/// image recognition. Despite being developed in 2014, they remain popular because:
/// <list type="bullet">
/// <item>They're simple to understand - just stacked convolutions and pooling</item>
/// <item>They serve as excellent baselines for comparing new architectures</item>
/// <item>They're great for transfer learning (using a pre-trained network as a starting point)</item>
/// <item>The features they learn are highly transferable to other visual tasks</item>
/// </list>
/// </para>
/// <para>
/// <b>Architecture:</b> VGG networks consist of:
/// <list type="bullet">
/// <item>Multiple blocks of 3x3 convolutional layers with ReLU activation</item>
/// <item>Max pooling (2x2, stride 2) after each block to reduce spatial dimensions</item>
/// <item>Optional batch normalization after each convolution (in _BN variants)</item>
/// <item>Average pooling to 7x7, so that images of any size fit</item>
/// <item>Three fully connected layers (4096 -> 4096 -> num_classes)</item>
/// <item>Dropout regularization in the fully connected layers</item>
/// </list>
/// </para>
/// <para>
/// <b>Typical Usage:</b>
/// <code>
/// // Create VGG16 with batch normalization for 10-class classification
/// var config = new VGGConfiguration(VGGVariant.VGG16_BN, numClasses: 10);
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     inputHeight: 224,
///     inputWidth: 224,
///     inputDepth: 3,
///     outputSize: 10,
///     taskType: NeuralNetworkTaskType.MultiClassClassification);
/// var network = new VGGNetwork&lt;float&gt;(architecture, config);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Very Deep Convolutional Networks for Large-Scale Image Recognition", "https://arxiv.org/abs/1409.1556", Year = 2015, Authors = "Karen Simonyan, Andrew Zisserman")]
[PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 0.01, Momentum = 0.9, WeightDecay = 5e-4, ReferenceBatchSize = 256,
                Schedule = LearningRateSchedulerType.ReduceOnPlateau,
                Source = "Simonyan and Zisserman 2015, Sec. 3.1 (Training): SGD, initial lr 0.01 divided by 10 on plateau, momentum 0.9, weight decay 5e-4.")]
public partial class VGGNetwork<T> : ConvolutionalClassifierBase<T>
{
    /// <summary>
    /// The generated feed-forward CNN keeps nothing between calls, so each Predict frees its GPU intermediates when it
    /// ends. Caller-supplied <c>Architecture.Layers</c> may carry a tensor between calls, so they keep the default.
    /// So do layers added to the generated stack afterwards, and a derived model may override Predict and keep a result
    /// itself: only this exact type, holding the stack it generated, opts in.
    /// </summary>
    protected override bool ReleasesInferenceIntermediates =>
        GetType() == typeof(VGGNetwork<T>) && Architecture.Layers is not { Count: > 0 } && LayersMatchTheGeneratedStack();

    private readonly VGGOptions _options;

    /// <summary>
    /// The optimization algorithm used to update the network's parameters during training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The VGG configuration specifying the variant and parameters.
    /// </summary>
    private readonly VGGConfiguration _configuration;

    /// <summary>
    /// Gets the VGG variant being used.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The variant determines how deep the network is (VGG11, 13, 16, or 19)
    /// and whether batch normalization is used (variants ending in _BN).
    /// </para>
    /// </remarks>
    public VGGVariant Variant => _configuration.Variant;

    /// <summary>
    /// Gets whether this network uses batch normalization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Batch normalization is a technique that normalizes layer inputs,
    /// making training faster and more stable. VGG variants ending in "_BN" use this.
    /// </para>
    /// </remarks>
    public bool UsesBatchNormalization => _configuration.UseBatchNormalization;

    /// <summary>
    /// Gets the number of output classes for classification.
    /// </summary>
    public int NumClasses => _configuration.NumClasses;

    /// <summary>
    /// Initializes a new instance of the VGGNetwork class.
    /// </summary>
    /// <param name="architecture">The architecture defining the structure of the neural network.</param>
    /// <param name="configuration">The VGG-specific configuration.</param>
    /// <param name="optimizer">Optional optimizer for training (default: Adam).</param>
    /// <param name="lossFunction">Optional loss function (default: based on task type).</param>
    /// <exception cref="InvalidInputTypeException">Thrown when the input type is not three-dimensional.</exception>
    /// <exception cref="ArgumentNullException">Thrown when configuration is null.</exception>
    /// <remarks>
    /// <para>
    /// VGG networks require three-dimensional input data (channels, height, width).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> When creating a VGG network, you need to provide:
    /// <list type="bullet">
    /// <item>An architecture object that describes the input/output dimensions</item>
    /// <item>A configuration that specifies which VGG variant to use</item>
    /// <item>Optionally, custom optimizer and loss function (good defaults are provided)</item>
    /// </list>
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public VGGNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3,
            outputSize: 1000),
            configuration: new VGGConfiguration(VGGVariant.VGG16_BN, 1000))
    {
    }

    public VGGNetwork(NeuralNetworkArchitecture<T> architecture,
        VGGConfiguration configuration,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        VGGOptions? options = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossForGeneratedLogitsHead(architecture), (options ??= new VGGOptions()).MaxGradNorm)
    {
        _options = new VGGOptions(options);
        _options.Validate();
        Options = _options;

        Guard.NotNull(configuration);
        _configuration = configuration;

        ArchitectureValidator.ValidateInputType(
            architecture,
            InputType.ThreeDimensional,
            nameof(VGGNetwork<T>));

        // Validate that architecture matches configuration
        ValidateArchitectureMatchesConfiguration(architecture, configuration);

        _optimizer = optimizer ?? PublishedRecipe();

        InitializeLayers();
    }

    /// <summary>
    /// Validates that the architecture parameters match the configuration.
    /// </summary>
    private static void ValidateArchitectureMatchesConfiguration(
        NeuralNetworkArchitecture<T> architecture,
        VGGConfiguration configuration)
    {
        if (architecture.OutputSize != configuration.NumClasses)
        {
            throw new ArgumentException(
                $"Architecture output size ({architecture.OutputSize}) does not match " +
                $"configuration NumClasses ({configuration.NumClasses}).",
                nameof(architecture));
        }

        var inputShape = architecture.GetInputShape();
        if (inputShape[0] != configuration.InputChannels ||
            inputShape[1] != configuration.InputHeight ||
            inputShape[2] != configuration.InputWidth)
        {
            throw new ArgumentException(
                $"Architecture input shape [{inputShape[0]}, {inputShape[1]}, {inputShape[2]}] " +
                $"does not match configuration input shape " +
                $"[{configuration.InputChannels}, {configuration.InputHeight}, {configuration.InputWidth}].",
                nameof(architecture));
        }
    }

    private protected override ImageClassifierOptions Settings => _options;

    private protected override int ClassCount => _configuration.NumClasses;

    private protected override int[] ImageShape => _configuration.InputShape;

    private protected override string ClassifierName => "classifier.6.";

    // The published network has 138 million weights: they are drawn when they are needed, not in the constructor.
    private protected override bool StartsOnFirstUse => true;

    private protected override bool HasNoPlaceFor(string name) =>
        !_configuration.IncludeClassifier && name.StartsWith("classifier.", StringComparison.Ordinal);

    private protected override IEnumerable<ILayer<T>> BuildLayers() => LayerHelper<T>.CreateDefaultVGGLayers(_configuration, _options);

    private protected override void ReadWeights(TorchTensorSource source)
    {
        int feature = 0, linear = 0;
        foreach (var layer in Layers)
            switch (layer)
            {
                case ConvolutionalLayer<T> convolution:
                    TorchParameters.Conv2d(convolution, source, $"features.{feature}.weight",
                        new[] { convolution.OutputDepth, convolution.InputDepth, convolution.KernelSize, convolution.KernelSize }, $"features.{feature}.bias");
                    // Without batch normalization the ReLU is part of the convolution here, and a module of its own there.
                    feature += _configuration.UseBatchNormalization ? 1 : 2;
                    break;
                case BatchNormalizationLayer<T> norm:
                    TorchParameters.BatchNorm(norm, source, $"features.{feature}.", ((ConvolutionalLayer<T>)Layers[Layers.IndexOf(layer) - 1]).OutputDepth);
                    feature++;
                    break;
                case ActivationLayer<T> or MaxPoolingLayer<T>:
                    feature++;
                    break;
                case DenseLayer<T>:
                    ReadLinear(source, layer, $"classifier.{linear}.");
                    linear += 3;
                    break;
            }
    }

    /// <summary>
    /// Retrieves metadata about the VGG network model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the network.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This returns a summary of the network's structure and configuration,
    /// including the VGG variant, input/output shapes, and layer information.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "VGG" },
                { "Variant", _configuration.Variant.ToString() },
                { "NumClasses", _configuration.NumClasses },
                { "UseBatchNormalization", _configuration.UseBatchNormalization },
                { "InputShape", Architecture.GetInputShape() },
                { "OutputShape", Layers.Count > 0 ? Layers[Layers.Count - 1].GetOutputShape() : Array.Empty<int>() },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() },
                { "NumConvLayers", _configuration.NumConvLayers },
                { "NumWeightLayers", _configuration.NumWeightLayers },
                { "DropoutRate", _configuration.DropoutRate }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
