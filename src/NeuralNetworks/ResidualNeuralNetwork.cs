using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Residual Neural Network, which is a type of neural network that uses skip connections to address the vanishing gradient problem in deep networks.
/// </summary>
/// <remarks>
/// <para>
/// A Residual Neural Network (ResNet) is an advanced neural network architecture that introduces "skip connections" or "shortcuts"
/// that allow information to bypass one or more layers. These residual connections help address the vanishing gradient problem
/// that occurs in very deep networks, enabling the training of networks with many more layers than previously possible.
/// ResNets were a breakthrough in deep learning that significantly improved performance on image recognition and other tasks.
/// </para>
/// <para>
/// For pictures, <see cref="ResidualNeuralNetworkOptions.NumResidualBlocks"/> is the number of stages: each stage has two
/// blocks of two 3x3 convolutions, and every stage after the first halves the picture and doubles the channels, so 4 gives
/// the layout of ResNet-18 (Table 1 of the paper).
/// </para>
/// <para><b>For Beginners:</b> A Residual Neural Network is like a highway system for information in a neural network.
/// 
/// Think of it like this:
/// - In a traditional neural network, information must pass through every layer sequentially
/// - In a ResNet, there are "shortcut paths" or "highways" that let information skip ahead
/// 
/// For example, imagine trying to pass a message through a line of 100 people:
/// - In a regular network, each person must whisper to the next person in line
/// - In a ResNet, some people can also shout directly to someone 5 positions ahead
/// 
/// This design solves a major problem: in very deep networks (many layers), information and learning signals
/// tend to fade away or "vanish" as they travel through many layers. The shortcuts in ResNets help information
/// flow more easily through the network, allowing for much deeper networks (some with over 100 layers!)
/// that can learn more complex patterns.
/// 
/// ResNets revolutionized image recognition and are now used in many AI systems that need to identify
/// complex patterns in data.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 784 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ResidualNeuralNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.General)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[ResearchPaper("Deep Residual Learning for Image Recognition", "https://arxiv.org/abs/1512.03385", Year = 2016, Authors = "Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun")]
[PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 0.1, Momentum = 0.9, WeightDecay = 1e-4, ReferenceBatchSize = 256,
                Schedule = LearningRateSchedulerType.ReduceOnPlateau,
                Source = "He et al. 2016, Sec. 3.4 (Implementation): SGD, lr 0.1 divided by 10 when the error plateaus, momentum 0.9, weight decay 1e-4.")]
public partial class ResidualNeuralNetwork<T> : VectorModelLayoutBase<T>
{
    /// <inheritdoc/>
    private protected override bool RowsPredictIndependently(int sampleRank)
        => InferenceForwardDeclaredBy(typeof(ResidualNeuralNetwork<T>)) && LayersKeepRowsApart(sampleRank);

    private readonly ResidualNeuralNetworkOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Gets or sets the learning rate for parameter updates.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The learning rate controls how quickly the model adapts to the training data.
    /// It determines the size of the steps taken during gradient descent optimization.
    /// </para>
    /// <para><b>For Beginners:</b> The learning rate is like the size of steps when learning.
    /// 
    /// Think of it as:
    /// - Large steps (high learning rate): Move quickly toward the goal but might overshoot
    /// - Small steps (low learning rate): Move carefully but might take a long time
    /// 
    /// Finding the right balance is important:
    /// - Too high: learning becomes unstable, weights oscillate wildly
    /// - Too low: learning takes very long, might get stuck in suboptimal solutions
    /// 
    /// Typical values range from 0.0001 to 0.1, with 0.01 being a common starting point.
    /// </para>
    /// </remarks>
    private T _learningRate;

    /// <summary>
    /// Persistent Adam optimizer for Train() calls. Momentum state persists across
    /// iterations for stable convergence on deep residual networks.
    /// </summary>
    /// <summary>
    /// Indicates whether this network supports training (learning from data).
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property indicates whether the network is capable of learning from data through training.
    /// For ResidualNeuralNetwork, this property always returns true since the network is designed for training.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you if the network can learn from data.
    /// 
    /// The Residual Neural Network supports training, which means:
    /// - It can adjust its internal values based on examples
    /// - It can improve its performance over time
    /// - It can learn to recognize patterns in data
    /// 
    /// This property always returns true because ResNets are specifically designed
    /// to be trainable, even when they're very deep (many layers).
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Initializes a new instance of the <see cref="ResidualNeuralNetwork{T}"/> class with the specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture to use for the ResNet.</param>
    /// <param name="learningRate">The learning rate for training. Default is 0.01 converted to type T.</param>
    /// <param name="lossFunction">Optional custom loss function. If null, a default will be chosen based on task type.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Residual Neural Network with the specified architecture.
    /// It initializes the network layers based on the architecture, or creates default ResNet layers if
    /// no specific layers are provided.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up the Residual Neural Network with its basic structure.
    /// 
    /// When creating a new ResNet:
    /// - The architecture defines what the network looks like - how many layers it has, how they're connected, etc.
    /// - The constructor prepares the network by either:
    ///   * Using the specific layers provided in the architecture, or
    ///   * Creating default layers designed for ResNets if none are specified
    /// 
    /// The default ResNet layers include special residual blocks that have both:
    /// - A main path where information is processed through multiple layers
    /// - A shortcut path that allows information to skip these layers
    /// 
    /// This combination of paths is what gives ResNets their special ability to train very deep networks.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public ResidualNeuralNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 1))
    {
    }

    public ResidualNeuralNetwork(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ResidualNeuralNetworkOptions? options = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType),
            (options ??= new ResidualNeuralNetworkOptions()).MaxGradNorm)
    {
        options.Validate();
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        _options = options;
        Options = _options;
        _learningRate = NumOps.FromDouble(_optimizer.GetCurrentLearningRate());

        // Initialize NumOps-based fields
        InitializeResidualLayers();
    }

    // Releases up to 0.237.1 saved the layers of auxiliary classifiers, which never trained and never affected a prediction.
    private protected override bool IsUnusedSavedLayerGroup(string stableId) =>
        stableId.IndexOf("_auxiliaryClassifier", StringComparison.Ordinal) >= 0;

    /// <summary>
    /// Initializes the neural network layers based on the provided architecture or default configuration.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the neural network layers for the Residual Neural Network. If the architecture
    /// provides specific layers, those are used. Otherwise, a default configuration optimized for ResNets
    /// is created. In a typical ResNet, this involves creating residual blocks that combine a main path
    /// with a shortcut path, allowing information to either pass through layers or bypass them.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up the building blocks of the neural network.
    /// 
    /// When initializing layers:
    /// - If the user provided specific layers, those are used
    /// - Otherwise, default layers suitable for ResNets are created automatically
    /// - The system checks that any custom layers will work properly with the ResNet
    /// 
    /// A typical ResNet has specialized building blocks called "residual blocks" that contain:
    /// - Convolutional layers that process the input
    /// - Batch normalization layers that stabilize learning
    /// - Activation layers that introduce non-linearity
    /// - Shortcut connections that allow information to bypass these layers
    /// 
    /// These blocks are then stacked together, often with increasing complexity as you go deeper into the network.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        InitializeResidualLayers();
    }

    private void InitializeResidualLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersInternal(Layers);
        }
        else
        {
            // Use default layer configuration if no layers are provided
            Layers.AddRange(LayerHelper<T>.CreateDefaultResNetLayers(Architecture, _options.NumResidualBlocks, blockSize: 2, LossFunction));
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    private protected override bool PromotesSinglePictures => Architecture.InputType == InputType.ThreeDimensional;

    /// <summary>
    /// Makes a prediction using the Residual Neural Network.
    /// </summary>
    /// <param name="input">The input tensor to make a prediction for.</param>
    /// <returns>The predicted output tensor.</returns>
    /// <remarks>
    /// <para>
    /// This method performs a forward pass through the network to generate a prediction based on the input tensor.
    /// The input flows through all layers sequentially, with residual connections allowing information to bypass
    /// certain layers where applicable. The output represents the network's prediction, which depends on the task
    /// (e.g., class probabilities for classification or continuous values for regression).
    /// </para>
    /// <para><b>For Beginners:</b> This method uses the network to make a prediction based on input data.
    /// 
    /// The prediction process works like this:
    /// - Input data enters the network at the first layer
    /// - The data passes through each layer in sequence
    /// - At residual blocks, there are two paths:
    ///   * A main path through multiple processing layers
    ///   * A shortcut path that bypasses these layers
    /// - The outputs from both paths are combined at the end of each block
    /// - The final layer produces the prediction result
    /// 
    /// For example, in an image recognition task:
    /// - The input might be an image
    /// - Each layer detects increasingly complex patterns
    /// - The shortcuts help information flow through the entire network
    /// - The output tells you what the image contains
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        // CPU path: perform forward pass through all layers sequentially (wrapped in the #1622
        // verify-then-trust compiled gate; no-op unless acceleration is engaged).
        return ForwardPictures(input, pictures => Accelerate(pictures, () =>
        {
            var current = pictures;
            foreach (var layer in Layers)
            {
                current = layer.Forward(current);
            }

            return current;
        }));
    }

    /// <summary>
    /// Gets metadata about the Residual Neural Network model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata that describes the Residual Neural Network, including its type,
    /// architecture details, and training parameters. This information can be useful for model
    /// management, documentation, and versioning.
    /// </para>
    /// <para><b>For Beginners:</b> This provides a summary of your network's configuration.
    /// 
    /// The metadata includes:
    /// - The type of model (Residual Neural Network)
    /// - The number of layers in the network
    /// - Information about the network's structure
    /// - Training parameters like learning rate and epochs
    /// 
    /// This is useful for:
    /// - Documenting your model
    /// - Comparing different model configurations
    /// - Reproducing your model setup later
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        // Resolve from the architecture's declared input shape first. Describing a model is a
        // reasonable thing to do before running it, but on a network that has never seen an input
        // every lazy layer still reports [?], and RequireConcrete threw rather than answering:
        //
        //     InvalidOperationException : Recording concrete layer geometry requires a fully
        //     concrete shape, but this layer's shape is [?]
        //
        // The shape was available the whole time -- the base already knows how to walk the chain
        // from Architecture without allocating weights or consuming RNG -- and this method simply
        // never asked.
        ProbeLazyLayerShapes();

        // A layer whose shape is genuinely input-dependent still exists after the walk (the walk
        // stops rather than guess past a layer it cannot follow). That is a fact about the model,
        // not a failure to describe it, so it is reported as Dynamic instead of thrown over.
        var layerSizes = Layers
            .Select(layer => layer.GetOutputLayerShape().TryGetConcrete(out var concrete) && (concrete ?? throw new InvalidOperationException("concrete is null where it is required.")).Length > 0
                ? concrete[0]
                : LayerShape.Dynamic)
            .ToList();

        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumberOfLayers", Layers.Count },
                { "LayerSizes", layerSizes },
                { "LearningRate", Convert.ToDouble(_learningRate) },
                { "InputSize", Architecture.CalculatedInputSize },
                { "OutputSize", Architecture.CalculateOutputSize() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Serializes network-specific data for the Residual Neural Network.
    /// </summary>
    /// <param name="writer">The BinaryWriter to write the data to.</param>
    /// <remarks>
    /// <para>
    /// This method writes the training parameters specific to the Residual Neural Network to the provided BinaryWriter.
    /// These parameters include the number of epochs, learning rate, and batch size, which are crucial for
    /// reconstructing the network's training configuration during deserialization.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves the special settings for training this ResNet.
    /// 
    /// It writes:
    /// - The number of times to train on the entire dataset (epochs)
    /// - How quickly the network learns from its mistakes (learning rate)
    /// - How many examples the network looks at before updating (batch size)
    /// 
    /// These settings are important because they affect how the network learns and performs.
    /// Saving them allows you to recreate the exact same training setup later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes network-specific data for the Residual Neural Network.
    /// </summary>
    /// <param name="reader">The BinaryReader to read the data from.</param>
    /// <remarks>
    /// <para>
    /// This method reads the training parameters specific to the Residual Neural Network from the provided BinaryReader.
    /// It restores the number of epochs, learning rate, and batch size, ensuring that the network's training
    /// configuration is accurately reconstructed during deserialization.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads the special settings for training this ResNet.
    /// 
    /// It reads:
    /// - The number of times to train on the entire dataset (epochs)
    /// - How quickly the network learns from its mistakes (learning rate)
    /// - How many examples the network looks at before updating (batch size)
    /// 
    /// Loading these settings ensures that you can continue training or use the network
    /// with the exact same configuration it had when it was saved.
    /// </para>
    /// </remarks>

}
