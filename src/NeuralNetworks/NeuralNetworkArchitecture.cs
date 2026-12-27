namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Defines the structure and configuration of a neural network, including its layers, input/output dimensions, and task-specific properties.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// The NeuralNetworkArchitecture class serves as a blueprint for constructing neural networks with specific configurations.
/// It handles the validation of input dimensions, layer compatibility, and provides methods for retrieving information about
/// the network's structure. This architecture can be used to create various types of neural networks with different input 
/// dimensionalities and layer arrangements.
/// </para>
/// <para><b>For Beginners:</b> Think of NeuralNetworkArchitecture as the blueprint for building a neural network.
/// 
/// Just like an architect's blueprint for a building specifies:
/// - How many floors the building will have
/// - The size and purpose of each room
/// - How rooms connect to each other
/// 
/// The NeuralNetworkArchitecture defines:
/// - What kind of data your network will process (like images or text)
/// - How many layers your network will have
/// - How many neurons are in each layer
/// - How the layers connect to process your data
/// 
/// Before you can build a neural network, you need this blueprint to ensure all the parts
/// will fit together correctly. It helps prevent errors like trying to feed image data into
/// a network designed for text, or having layers that don't match up in size.
/// </para>
/// </remarks>
public class NeuralNetworkArchitecture<T> : IConfigurationCloneable, IArchitectureDescriptor
{
    /// <inheritdoc />
    void IArchitectureDescriptor.WriteDescriptor(BinaryWriter writer) => WriteDescriptor(writer);

    /// <inheritdoc />
    void IArchitectureDescriptor.ReadAndRestoreDescriptor(BinaryReader reader) => ReadAndRestoreDescriptor(reader);

    /// <summary>
    /// Gets the optional list of predefined layers for the neural network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property allows you to explicitly define the layers that will make up the neural network.
    /// If not provided, default layers will be created based on other architecture parameters when
    /// the neural network is initialized.
    /// </para>
    /// <para><b>For Beginners:</b> This is where you can specify exact layers for your network.
    /// 
    /// Think of this as customizing the rooms in your building:
    /// - Instead of using standard room designs, you specify exactly what you want
    /// - You control the exact size, type, and connections of each layer
    /// - This gives you precise control over how your network processes data
    /// 
    /// If you leave this empty (null), the system will create standard layers
    /// based on your other settings, like creating standard rooms based on
    /// the overall building design.
    /// </para>
    /// </remarks>
    public List<ILayer<T>> Layers { get; } = new List<ILayer<T>>();

    /// <summary>
    /// Optional seed for reproducible weight initialization across all
    /// layers in this architecture. When set, model constructors that
    /// build their layer chain via <see cref="LayerHelper{T}"/> wire each
    /// layer's <see cref="Layers.LayerBase{T}.RandomSeed"/> off this base
    /// seed (per-layer seeds are derived deterministically from this
    /// value so each layer still gets a distinct RNG stream). When unset
    /// (the default), layer init falls back to the process-wide
    /// <see cref="Helpers.RandomHelper.ThreadSafeRandom"/> counter — which
    /// is per-process-deterministic but advances based on construction
    /// order, so a network whose layers are built after some other RNG
    /// consumer will see different init weights than the same network
    /// built in a fresh process.
    /// </summary>
    public int? RandomSeed
    {
        get => _randomSeed ?? DefaultRandomSeedOverride;
        set => _randomSeed = value;
    }
    private int? _randomSeed;

    /// <summary>
    /// Whether this architecture carries its own seed, as opposed to reporting the process-wide
    /// <see cref="DefaultRandomSeedOverride"/> fallback through <see cref="RandomSeed"/>.
    /// </summary>
    internal bool HasExplicitRandomSeed => _randomSeed is not null;

    /// <summary>
    /// Process-wide fallback for <see cref="RandomSeed"/> when no explicit per-architecture seed
    /// was set. Null in production (so weight init stays entropy-seeded and repeated
    /// default-constructed models differ). Test harnesses set this so model invariants that depend
    /// on the initial weights — e.g. the "more training never degrades loss" comparison — are
    /// reproducible run-to-run instead of flaking on an unlucky random init. An explicit
    /// <see cref="RandomSeed"/> on a given architecture always wins over this fallback.
    /// </summary>
    public static int? DefaultRandomSeedOverride { get; set; }

    /// <summary>
    /// Gets the type of input the neural network is designed to handle.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property defines the dimensionality of the input data that the neural network is designed to process.
    /// Options include OneDimensional (for vector data), TwoDimensional (for matrix data like images),
    /// and ThreeDimensional (for volumetric data like color images or video).
    /// </para>
    /// <para><b>For Beginners:</b> This specifies what shape of data your network will process.
    /// 
    /// Neural networks can handle different types of data:
    /// - OneDimensional: Simple lists of values (like a customer's age, income, etc.)
    /// - TwoDimensional: Grid-like data (like a grayscale image)
    /// - ThreeDimensional: Cube-like data (like a color image with red, green, blue channels)
    /// 
    /// This is important because the network needs to know how to interpret the input.
    /// For example, in a color image, pixels that are next to each other horizontally,
    /// vertically, or across color channels have different kinds of relationships.
    /// </para>
    /// </remarks>
    public InputType InputType { get; }

    /// <summary>
    /// Gets or sets the size of the input vector.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For one-dimensional inputs, this specifies the number of input features.
    /// For multi-dimensional inputs, this represents the total number of input elements
    /// (calculated as InputHeight * InputWidth * InputDepth).
    /// </para>
    /// <para><b>For Beginners:</b> This is the total number of input values your network receives.
    /// 
    /// For example:
    /// - For a list of 10 customer attributes: InputSize = 10
    /// - For a 28×28 grayscale image: InputSize = 784 (28×28)
    /// - For a 32×32 color image: InputSize = 3072 (32×32×3 color channels)
    /// 
    /// This tells the network how many "inputs" to expect. Think of it like how many
    /// separate pieces of information your network will consider at once.
    /// </para>
    /// </remarks>
    public int InputSize { get; private set; }

    /// <summary>
    /// Gets the size of the output vector.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property specifies the dimensionality of the network's output. It represents the number of
    /// output neurons in the final layer. For classification tasks, this typically equals the number of classes.
    /// For regression tasks, this equals the number of values to predict.
    /// </para>
    /// <para><b>For Beginners:</b> This is how many values your network will output.
    /// 
    /// For example:
    /// - For classifying 10 digits (0-9): OutputSize = 10
    /// - For predicting a single value (like house price): OutputSize = 1
    /// - For predicting multiple values (like x,y coordinates): OutputSize = 2
    /// 
    /// Think of this as how many answers your network gives at once.
    /// </para>
    /// </remarks>
    public int OutputSize { get; }

    /// <summary>
    /// Gets the height dimension for 2D or 3D inputs.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For two-dimensional or three-dimensional inputs, this property specifies the height of the input.
    /// For example, for image data, this would be the height in pixels.
    /// </para>
    /// <para><b>For Beginners:</b> For grid-like data (like images), this is the number of rows.
    /// 
    /// For example:
    /// - For a 28×28 image: InputHeight = 28
    /// 
    /// This is only used when working with multi-dimensional data like images.
    /// For simple lists of values, you'd use InputSize instead.
    /// </para>
    /// </remarks>
    public int InputHeight { get; private set; }

    /// <summary>
    /// Gets the width dimension for 2D or 3D inputs.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For two-dimensional or three-dimensional inputs, this property specifies the width of the input.
    /// For example, for image data, this would be the width in pixels.
    /// </para>
    /// <para><b>For Beginners:</b> For grid-like data (like images), this is the number of columns.
    /// 
    /// For example:
    /// - For a 28×28 image: InputWidth = 28
    /// 
    /// This is only used when working with multi-dimensional data like images.
    /// For simple lists of values, you'd use InputSize instead.
    /// </para>
    /// </remarks>
    public int InputWidth { get; private set; }

    /// <summary>
    /// Gets the depth dimension for 3D inputs.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For three-dimensional inputs, this property specifies the depth of the input.
    /// For example, for color image data, this would typically be 3 (for RGB channels).
    /// </para>
    /// <para><b>For Beginners:</b> For 3D data (like color images), this is the number of channels or layers.
    /// 
    /// For example:
    /// - For a color RGB image: InputDepth = 3 (red, green, blue channels)
    /// - For a grayscale image: InputDepth = 1
    /// 
    /// This is only used when working with three-dimensional data.
    /// For simpler data types, it's usually set to 1 and doesn't affect the network.
    /// </para>
    /// </remarks>
    public int InputDepth { get; }

    /// <summary>
    /// Gets the frame-count dimension for 4D (temporal video) inputs.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For <see cref="Enums.InputType.FourDimensional"/> inputs, this property specifies
    /// the number of frames in the video clip fed as a single sample. The full input shape
    /// is <c>[InputFrames, InputDepth, InputHeight, InputWidth]</c>.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The frame count — how many video frames the model looks at in
    /// one go. Typical short-clip defaults for frame-interpolation / video-denoising /
    /// video-super-resolution models are 4–16 frames.
    /// </para>
    /// </remarks>
    public int InputFrames { get; private set; }

    /// <summary>
    /// Gets the dimensionality of image embeddings for multimodal networks.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property specifies the output dimension of the image encoder in multimodal architectures
    /// like CLIP. Common values are 768 (ViT-B/32) or 1024 (ViT-L/14). This dimension represents
    /// the size of the feature vector produced by the vision transformer or CNN backbone.
    /// </para>
    /// <para><b>For Beginners:</b> This is the size of the "description" vector that represents an image.
    ///
    /// When a multimodal model (like CLIP) processes an image:
    /// - The image encoder converts the image into a vector of numbers
    /// - This vector captures the "meaning" or "content" of the image
    /// - ImageEmbeddingDim specifies how many numbers are in this vector
    ///
    /// For example:
    /// - ImageEmbeddingDim = 768 means images become 768-dimensional vectors
    /// - Larger dimensions can capture more detail but need more computation
    ///
    /// This is only used for multimodal networks that process both images and text.
    /// For standard image classifiers, use InputHeight/InputWidth instead.
    /// </para>
    /// </remarks>
    public int ImageEmbeddingDim { get; }

    /// <summary>
    /// Gets the dimensionality of text embeddings for multimodal networks.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property specifies the output dimension of the text encoder in multimodal architectures
    /// like CLIP. Common values are 512 or 768. This dimension represents the size of the feature
    /// vector produced by the text transformer.
    /// </para>
    /// <para><b>For Beginners:</b> This is the size of the "description" vector that represents text.
    ///
    /// When a multimodal model (like CLIP) processes text:
    /// - The text encoder converts words/sentences into a vector of numbers
    /// - This vector captures the "meaning" or "semantics" of the text
    /// - TextEmbeddingDim specifies how many numbers are in this vector
    ///
    /// For example:
    /// - TextEmbeddingDim = 512 means text becomes 512-dimensional vectors
    /// - This vector can then be compared with image embeddings
    ///
    /// For CLIP-style models, text and image embeddings are projected to the same space,
    /// allowing direct comparison between text descriptions and images.
    /// </para>
    /// </remarks>
    public int TextEmbeddingDim { get; }

    /// <summary>
    /// Gets the type of task the neural network is designed to perform.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property specifies the type of task that the neural network is intended to solve,
    /// such as classification (assigning inputs to discrete categories) or regression (predicting continuous values).
    /// The task type affects the default network configuration, particularly the output layer and activation functions.
    /// </para>
    /// <para><b>For Beginners:</b> This defines what kind of problem your network is solving.
    /// 
    /// Common task types include:
    /// - Classification: Sorting inputs into categories (like "dog" or "cat" for images)
    /// - Regression: Predicting a number value (like house prices)
    /// - Sequence Generation: Creating sequences (like text or music)
    /// 
    /// The task type helps determine how your network should be structured and trained.
    /// For example, a classification network typically ends with a Softmax activation
    /// to output probabilities for each category, while a regression network
    /// might end with a linear activation to output any numerical value.
    /// </para>
    /// </remarks>
    public NeuralNetworkTaskType TaskType { get; }

    /// <summary>
    /// Gets the complexity level of the neural network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property defines the general complexity of the network architecture, which affects the default number of layers
    /// and neurons when automatically generating the network structure. Options typically include Simple, Medium, and Complex.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how powerful and complex your network will be.
    /// 
    /// Think of this like choosing a building size:
    /// - Simple: A small network with few layers and neurons (fast but less powerful)
    /// - Medium: A balanced network (good for many common tasks)
    /// - Complex: A large network with many layers and neurons (powerful but slower to train)
    /// 
    /// Simpler networks train faster and need less data, but may not learn very complex patterns.
    /// Complex networks can learn sophisticated patterns but need more data and computing power.
    /// 
    /// When starting out, Medium complexity is often a good choice.
    /// </para>
    /// </remarks>
    public NetworkComplexity Complexity { get; }

    /// <summary>
    /// Gets or sets a value indicating whether all layers in this architecture should use automatic differentiation by default.
    /// </summary>
    /// <value>
    /// <c>true</c> if layers should use autodiff by default; <c>false</c> for manual backward implementations. Default is <c>false</c>.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property sets the default autodiff mode for all layers created with this architecture.
    /// Individual layers can still override this setting via their <c>UseAutodiff</c> property.
    /// Manual backward passes are typically faster but require explicit gradient code, while autodiff
    /// is more flexible for custom or experimental layers.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how gradient computation works for all layers in the network.
    ///
    /// When building a network from this architecture:
    /// - <b>false (default):</b> All layers use fast, hand-optimized gradient code
    /// - <b>true:</b> All layers use automatic differentiation for gradients
    ///
    /// Most users should leave this as false (default) for best performance. Set to true only for:
    /// - Research and experimentation with novel architectures
    /// - Networks with many custom layers that have complex gradients
    /// - When you want to verify gradient correctness during development
    ///
    /// <b>Note:</b> Individual layers can override this setting. This just sets the default.
    /// </para>
    /// </remarks>
    public bool UseAutodiff { get; set; } = false;

    /// <summary>
    /// Gets the dimensionality of the input (1, 2, or 3).
    /// </summary>
    /// <remarks>
    /// <para>
    /// This computed property returns the number of dimensions in the input data based on the InputType.
    /// It returns 1 for OneDimensional, 2 for TwoDimensional, and 3 for ThreeDimensional.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you how many dimensions your input data has.
    /// 
    /// It's calculated automatically based on your InputType:
    /// - 1: For simple lists of values (like customer attributes)
    /// - 2: For grid data (like grayscale images)
    /// - 3: For volumetric data (like color images)
    /// 
    /// This information helps the network properly process the structure of your data.
    /// </para>
    /// </remarks>
    public int InputDimension =>
        InputType switch
        {
            InputType.OneDimensional => 1,
            InputType.TwoDimensional => 2,
            InputType.ThreeDimensional => 3,
            InputType.FourDimensional => 4,
            // Fail fast on invalid / deserialized-garbage enum values
            // instead of silently coercing to 3D — a wrong dimensionality
            // propagates into every downstream layer's shape arithmetic
            // and is nearly impossible to diagnose after the fact.
            _ => throw new InvalidOperationException(
                $"Invalid InputType enum value '{InputType}' in InputDimension. " +
                "Expected One/Two/Three/FourDimensional.")
        };

    /// <summary>
    /// Gets the calculated total size of the input based on dimensions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This computed property calculates the total number of input elements based on the input dimensions.
    /// For one-dimensional inputs, it returns InputSize. For multi-dimensional inputs, it calculates
    /// the product of the dimensions (InputHeight * InputWidth * InputDepth).
    /// </para>
    /// <para><b>For Beginners:</b> This calculates the total number of input values based on your dimensions.
    /// 
    /// It's automatically calculated depending on your input type:
    /// - For 1D data: Just returns your InputSize
    /// - For 2D data: Calculates InputHeight × InputWidth
    /// - For 3D data: Calculates InputHeight × InputWidth × InputDepth
    ///
    /// For example, a 28×28 image has 784 total pixels, so CalculatedInputSize would be 784.
    /// 
    /// This helps ensure all your dimension settings are consistent with each other.
    /// </para>
    /// </remarks>
    public int CalculatedInputSize =>
        InputType switch
        {
            InputType.OneDimensional => InputSize > 0 ? InputSize : throw new InvalidOperationException("InputSize must be set for OneDimensional input."),
            InputType.TwoDimensional => InputHeight * InputWidth,
            InputType.ThreeDimensional => InputHeight * InputWidth * InputDepth,
            InputType.FourDimensional => InputFrames * InputHeight * InputWidth * InputDepth,
            _ => throw new InvalidOperationException("Invalid InputDimensionality"),
        };

    /// <summary>
    /// Determines whether the network should return the full sequence or just the final output.
    /// </summary>
    /// <returns>True if full sequence should be returned; otherwise, false.</returns>
    public bool ShouldReturnFullSequence { get; }

    /// <summary>
    /// Gets a value indicating whether the architecture has been initialized.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property tracks whether the neural network architecture has been properly initialized
    /// with all necessary data and configurations. An uninitialized architecture may need to load
    /// cached data or perform other initialization steps before the network can be used.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you if the network architecture is ready to use.
    ///
    /// Think of this like a checklist before starting:
    /// - false: The architecture is created but not fully set up yet
    /// - true: Everything is ready and the network can be used
    ///
    /// This is useful because sometimes a network needs to load previously saved data
    /// or perform setup steps before it can start training or making predictions.
    /// </para>
    /// </remarks>
    public bool IsInitialized { get; private set; }

    /// <summary>
    /// Initializes a new instance of the <see cref="NeuralNetworkArchitecture{T}"/> class with the specified parameters.
    /// </summary>
    /// <param name="inputType">The type of input data (one-dimensional, two-dimensional, or three-dimensional).</param>
    /// <param name="taskType">The type of task the neural network will perform (classification, regression, etc.).</param>
    /// <param name="complexity">The complexity level of the neural network. Default is Medium.</param>
    /// <param name="inputSize">The size of the input vector (for one-dimensional input). Default is 0.</param>
    /// <param name="inputHeight">The height of the input (for two/three-dimensional input). Default is 0.</param>
    /// <param name="inputWidth">The width of the input (for two/three-dimensional input). Default is 0.</param>
    /// <param name="inputDepth">The depth of the input (for three-dimensional input). Default is 1.</param>
    /// <param name="outputSize">The size of the output vector. Default is 0.</param>
    /// <param name="layers">Optional predefined layers for the neural network. Default is null.</param>
    /// <param name="rbmLayers">Optional RBM layers for pre-training. Default is null.</param>
    /// <param name="imageEmbeddingDim">The dimensionality of image embeddings for multimodal networks. Default is 0 (not multimodal).</param>
    /// <param name="textEmbeddingDim">The dimensionality of text embeddings for multimodal networks. Default is 0 (not multimodal).</param>
    /// <exception cref="ArgumentException">Thrown when the input dimensions are invalid or inconsistent.</exception>
    /// <remarks>
    /// <para>
    /// This constructor initializes a neural network architecture with the specified parameters and validates
    /// that the input dimensions are consistent and appropriate for the selected input type. It also checks
    /// that any provided layers are compatible with the input and output dimensions.
    /// </para>
    /// <para><b>For Beginners:</b> This creates the blueprint for your neural network with your chosen settings.
    /// 
    /// When creating a neural network architecture, you specify:
    /// 
    /// 1. What kind of input data you're using:
    ///    - One-dimensional for lists of values
    ///    - Two-dimensional for grid data like grayscale images
    ///    - Three-dimensional for volumetric data like color images
    /// 
    /// 2. What task you're solving:
    ///    - Classification (sorting into categories)
    ///    - Regression (predicting numerical values)
    ///    - Other specialized tasks
    /// 
    /// 3. Other settings like:
    ///    - Complexity (how powerful the network should be)
    ///    - Input dimensions (size, height, width, depth)
    ///    - Output size (how many values to predict)
    ///    - Optional custom layers
    /// 
    /// The constructor checks that all your settings make sense together.
    /// For example, it will catch errors like trying to use both InputSize=100
    /// and InputHeight=10, InputWidth=20 (which would imply InputSize=200).
    /// </para>
    /// </remarks>
    [JsonConstructor]
    public NeuralNetworkArchitecture(
        InputType inputType,
        NeuralNetworkTaskType taskType,
        NetworkComplexity complexity = NetworkComplexity.Medium,
        int inputSize = 0,
        int inputHeight = 0,
        int inputWidth = 0,
        int inputDepth = 1,
        int outputSize = 0,
        List<ILayer<T>>? layers = null,
        bool shouldReturnFullSequence = false,
        int imageEmbeddingDim = 0,
        int textEmbeddingDim = 0,
        int inputFrames = 0)
    {
        InputType = inputType;
        TaskType = taskType;
        Complexity = complexity;
        InputSize = inputSize;
        InputHeight = inputHeight;
        InputWidth = inputWidth;
        InputDepth = inputDepth;
        InputFrames = inputFrames;
        ShouldReturnFullSequence = shouldReturnFullSequence;
        if (layers != null)
        {
            Layers.AddRange(layers);
        }
        ImageEmbeddingDim = imageEmbeddingDim;
        TextEmbeddingDim = textEmbeddingDim;
        OutputSize = outputSize;

        ValidateInputDimensions();
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="NeuralNetworkArchitecture{T}"/> class for regression tasks.
    /// </summary>
    /// <param name="inputFeatures">The number of input features (columns in the input matrix).</param>
    /// <param name="outputSize">The number of output values to predict (typically 1 for simple regression).</param>
    /// <param name="complexity">The complexity level of the neural network. Default is Medium.</param>
    /// <remarks>
    /// <para>
    /// This constructor provides a simplified way to create a neural network architecture specifically for regression tasks.
    /// It automatically sets the appropriate input type to TwoDimensional (for a matrix of samples × features) and
    /// sets the task type to Regression.
    /// </para>
    /// <para><b>For Beginners:</b> This is a simpler way to create a neural network for predicting numerical values.
    /// 
    /// Use this constructor when:
    /// - Your input is a matrix where each row is a sample and each column is a feature
    ///   (like house size, number of bedrooms, etc. for multiple houses)
    /// - You want to predict one or more numerical values (like house prices)
    /// 
    /// For example, to create a network that predicts house prices based on 5 features:
    /// 
    /// ```csharp
    /// var architecture = new NeuralNetworkArchitecture&lt;double>(
    ///     inputFeatures: 5,  // 5 features (size, bedrooms, etc.)
    ///     outputSize: 1      // 1 output (price)
    /// );
    /// ```
    /// 
    /// The network will automatically create appropriate layers based on the complexity setting.
    /// You don't need to specify the number of samples - the network will handle any number of samples.
    /// </para>
    /// </remarks>
    public NeuralNetworkArchitecture(
        int inputFeatures,
        int outputSize,
        NetworkComplexity complexity = NetworkComplexity.Medium)
        : this(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: complexity,
            inputHeight: 0,  // This will be determined by the number of samples at runtime
            inputWidth: inputFeatures,
            outputSize: outputSize)
    {
        // The base constructor handles validation and setup
        // We don't need to create custom layers here as the neural network will create
        // appropriate default layers based on the architecture parameters
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="NeuralNetworkArchitecture{T}"/> class for classification tasks.
    /// </summary>
    /// <param name="inputFeatures">The number of input features (columns in the input matrix).</param>
    /// <param name="numClasses">The number of classes to classify into.</param>
    /// <param name="isMultiClass">Whether this is a multi-class classification (true) or binary classification (false). Default is true.</param>
    /// <param name="complexity">The complexity level of the neural network. Default is Medium.</param>
    /// <remarks>
    /// <para>
    /// This constructor provides a simplified way to create a neural network architecture specifically for classification tasks.
    /// It automatically sets the appropriate input type to TwoDimensional (for a matrix of samples × features) and
    /// sets the task type to either MultiClassClassification or BinaryClassification based on the isMultiClass parameter.
    /// </para>
    /// <para><b>For Beginners:</b> This is a simpler way to create a neural network for classifying data into categories.
    /// 
    /// Use this constructor when:
    /// - Your input is a matrix where each row is a sample and each column is a feature
    ///   (like petal length, petal width, etc. for multiple flowers)
    /// - You want to classify each sample into one of several categories (like flower species)
    /// 
    /// For example, to create a network that classifies flowers into 3 species based on 4 features:
    /// 
    /// ```csharp
    /// var architecture = new NeuralNetworkArchitecture&lt;double>(
    ///     inputFeatures: 4,  // 4 features (petal length, width, etc.)
    ///     numClasses: 3      // 3 classes (setosa, versicolor, virginica)
    /// );
    /// ```
    /// 
    /// The network will automatically create appropriate layers based on the complexity setting.
    /// You don't need to specify the number of samples - the network will handle any number of samples.
    /// </para>
    /// </remarks>
    public NeuralNetworkArchitecture(
        int inputFeatures,
        int numClasses,
        bool isMultiClass = true,
        NetworkComplexity complexity = NetworkComplexity.Medium)
        : this(
            inputType: InputType.TwoDimensional,
            taskType: isMultiClass ? NeuralNetworkTaskType.MultiClassClassification : NeuralNetworkTaskType.BinaryClassification,
            complexity: complexity,
            inputHeight: 0,  // This will be determined by the number of samples at runtime
            inputWidth: inputFeatures,
            outputSize: isMultiClass ? numClasses : 1)  // For binary classification, we only need 1 output (probability)
    {
        // The base constructor handles validation and setup
    }

    /// <summary>
    /// Gets the sizes of the hidden layers in the neural network.
    /// </summary>
    /// <returns>An array containing the size of each hidden layer.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates and returns the number of neurons in each hidden layer of the neural network.
    /// A hidden layer is any layer between the input and output layers. If no layers are defined or if there
    /// are fewer than 3 layers (meaning no hidden layers), an empty array is returned.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you how many neurons are in each hidden layer.
    /// 
    /// Hidden layers are the middle layers in your network:
    /// - They sit between the input layer (which receives your data)
    /// - And the output layer (which produces the final prediction)
    /// - They're where most of the pattern recognition happens
    /// 
    /// For example, if your network has structure [784, 128, 64, 10]:
    /// - Input layer: 784 neurons
    /// - First hidden layer: 128 neurons
    /// - Second hidden layer: 64 neurons
    /// - Output layer: 10 neurons
    /// 
    /// This method would return [128, 64], the sizes of just the hidden layers.
    /// 
    /// This is useful for understanding or visualizing your network's structure.
    /// </para>
    /// </remarks>
    public int[] GetHiddenLayerSizes()
    {
        if (Layers == null || Layers.Count <= 1)
        {
            return Array.Empty<int>();
        }

        var hiddenLayerSizes = new List<int>();
        for (int i = 1; i < Layers.Count - 1; i++)
        {
            var outputShape = Layers[i].GetOutputShape();
            hiddenLayerSizes.Add(outputShape.Aggregate(1, (a, b) => a * b));
        }

        return [.. hiddenLayerSizes];
    }

    /// <summary>
    /// Gets the shape of the input as an array of dimensions.
    /// </summary>
    /// <returns>An array representing the input shape.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the shape of the input data as an array of dimensions. The format depends on the InputType:
    /// - For OneDimensional: [InputSize]
    /// - For TwoDimensional: [InputHeight, InputWidth]
    /// - For ThreeDimensional: [InputDepth, InputHeight, InputWidth]
    /// </para>
    /// <para><b>For Beginners:</b> This tells you the exact shape of your input data.
    /// 
    /// Different types of data have different shapes:
    /// - 1D data: Returns [size] - like [10] for 10 features
    /// - 2D data: Returns [height, width] - like [28, 28] for a 28×28 image
    /// - 3D data: Returns [depth, height, width] - like [3, 32, 32] for a color image
    /// 
    /// This shape information is important when:
    /// - Preparing your data for the network
    /// - Designing compatible layers
    /// - Debugging shape-related errors
    /// 
    /// Many neural network errors happen because data shapes don't match up correctly,
    /// so this method helps ensure your network is properly configured.
    /// </para>
    /// </remarks>
    public int[] GetInputShape()
    {
        return InputType switch
        {
            InputType.OneDimensional => [InputSize],
            InputType.TwoDimensional => [InputHeight, InputWidth],
            InputType.ThreeDimensional => [InputDepth, InputHeight, InputWidth],
            InputType.FourDimensional => [InputFrames, InputDepth, InputHeight, InputWidth],
            _ => throw new InvalidOperationException("Invalid InputDimensionality"),
        };
    }

    /// <summary>
    /// Gets the shape of the output as an array of dimensions.
    /// </summary>
    /// <returns>An array representing the output shape.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the shape of the output from the neural network. If layers are defined,
    /// it returns the output shape of the final layer. If no layers are defined, it returns the same
    /// shape as the input, since the output would be unchanged.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you the shape of your network's output.
    /// 
    /// For most common networks:
    /// - Classification networks: Returns [number_of_classes]
    /// - Regression networks: Returns [number_of_values_to_predict]
    /// 
    /// For example:
    /// - A network classifying digits 0-9 would have output shape [10]
    /// - A network predicting x,y coordinates would have output shape [2]
    /// 
    /// If you haven't defined any layers yet, this returns the same shape as
    /// your input (since with no layers, input flows straight to output).
    /// 
    /// This helps you understand what shape of data to expect from your network.
    /// </para>
    /// </remarks>
    public int[] GetOutputShape()
    {
        if (Layers == null || Layers.Count == 0)
        {
            // Use OutputSize, not InputShape — they differ for most networks
            return [OutputSize];
        }

        return Layers[Layers.Count - 1].GetOutputShape();
    }

    /// <summary>
    /// Calculates the total size of the output.
    /// </summary>
    /// <returns>The total number of output elements.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the total number of elements in the output by multiplying all dimensions
    /// of the output shape. For example, if the output shape is [10, 10], the total output size would be 100.
    /// </para>
    /// <para><b>For Beginners:</b> This calculates the total number of values in your network's output.
    /// 
    /// It multiplies all the dimensions of your output shape:
    /// - For a shape [10] (like 10 classes): Total is 10
    /// - For a shape [5, 5] (like a 5×5 grid): Total is 25
    /// 
    /// Most common networks have simple outputs:
    /// - Classification: Equal to the number of categories
    /// - Regression: Equal to the number of values being predicted
    /// 
    /// But some specialized networks might output matrices or tensors,
    /// in which case this method helps calculate the total number of output values.
    /// </para>
    /// </remarks>
    public int CalculateOutputSize()
    {
        var outputShape = GetOutputShape();
        int result = 1;

        for (int i = 0; i < outputShape.Length; i++)
        {
            result *= outputShape[i];
        }

        return result;
    }

    /// <summary>
    /// Gets the size of each layer in the neural network.
    /// </summary>
    /// <returns>An array containing the size of each layer, including input and output layers.</returns>
    /// <remarks>
    /// <para>
    /// This method returns an array containing the number of neurons in each layer of the neural network,
    /// starting with the input layer and ending with the output layer. The size of each layer is calculated
    /// as the product of all dimensions in the layer's output shape.
    /// </para>
    /// <para><b>For Beginners:</b> This gives you the number of neurons in each layer of your network.
    /// 
    /// It returns a list of sizes for all layers, including:
    /// - The input layer (first value)
    /// - All hidden layers (middle values)
    /// - The output layer (last value)
    /// 
    /// For example, a network for classifying 28×28 images into 10 categories
    /// might return: [784, 128, 64, 10]
    /// - 784: Input layer (28×28 pixels)
    /// - 128: First hidden layer
    /// - 64: Second hidden layer
    /// - 10: Output layer (10 categories)
    /// 
    /// This is useful for visualizing your network structure or debugging
    /// to make sure your layers are the sizes you expect.
    /// </para>
    /// </remarks>
    public int[] GetLayerSizes()
    {
        if (Layers == null || Layers.Count == 0)
        {
            return [CalculatedInputSize];
        }

        var layerSizes = new List<int> { CalculatedInputSize };
        foreach (var layer in Layers)
        {
            layerSizes.Add(layer.GetOutputShape().Aggregate(1, (a, b) => a * b));
        }

        return [.. layerSizes];
    }

    /// <summary>
    /// Initializes the architecture from cached data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method initializes the neural network architecture using previously cached or saved data.
    /// It marks the architecture as initialized once the process is complete. This is useful when
    /// loading a pre-trained network or resuming training from a checkpoint.
    /// </para>
    /// <para><b>For Beginners:</b> This method prepares the architecture to use saved information.
    ///
    /// Think of this like:
    /// - Loading a saved game - you want to continue from where you left off
    /// - Restoring a workspace - bringing back your previous setup
    /// - Rehydrating freeze-dried food - adding back what was removed to make it usable again
    ///
    /// When you train a neural network, you might save its state and come back to it later.
    /// This method helps restore that saved state so the network can continue working.
    ///
    /// After calling this method, IsInitialized will be set to true, indicating the
    /// architecture is ready for use.
    /// </para>
    /// </remarks>
    public void InitializeFromCachedData()
    {
        // Mark the architecture as initialized
        // In a more complete implementation, this would load cached configuration data
        // such as layer weights, biases, and other parameters from storage
        IsInitialized = true;
    }

    /// <summary>
    /// Validates the input dimensions to ensure they are consistent and appropriate for the selected input type.
    /// </summary>
    /// <exception cref="ArgumentException">Thrown when input dimensions are invalid or inconsistent.</exception>
    /// <exception cref="InvalidOperationException">Thrown when an invalid input dimension is specified.</exception>
    /// <remarks>
    /// <para>
    /// This method validates that the input dimensions provided are consistent with the specified InputType.
    /// It checks that appropriate dimensions are provided for each input type and that any calculated sizes
    /// match the explicitly provided InputSize. It also validates that any provided layers are compatible with
    /// the input dimensions.
    /// </para>
    /// <para><b>For Beginners:</b> This makes sure all your dimension settings make sense together.
    ///
    /// This method performs important checks like:
    /// - For 1D data: Ensuring InputSize is provided and positive
    /// - For 2D data: Ensuring InputHeight and InputWidth are positive
    /// - For 3D data: Ensuring InputHeight, InputWidth, and InputDepth are all positive
    ///
    /// It also checks that if you provide both InputSize and other dimension parameters,
    /// they're consistent with each other. For example, if you set:
    /// - InputSize = 25
    /// - InputHeight = 5
    /// - InputWidth = 5
    ///
    /// These are consistent because 5×5=25. But if you set InputSize=30, it would
    /// throw an error because 5×5≠30.
    ///
    /// This prevents many common errors when setting up neural networks.
    /// </para>
    /// </remarks>
    private void ValidateInputDimensions()
    {
        // Track whether InputSize was originally provided by the user (before any inference)
        // This is used later to distinguish between "user provided InputSize" vs "computed InputSize"
        bool inputSizeWasProvided = InputSize > 0;

        // First, validate and infer dimensions based on InputType
        switch (InputType)
        {
            case InputType.OneDimensional:
                if (InputSize <= 0)
                {
                    throw new ArgumentException("InputSize must be greater than 0 for OneDimensional input.");
                }
                if (InputHeight != 0 || InputWidth != 0 || InputDepth != 1)
                {
                    throw new ArgumentException("InputHeight, InputWidth, and InputDepth should not be set for OneDimensional input.");
                }
                break;

            case InputType.TwoDimensional:
                // Support both explicit dimensions and inferred dimensions from InputSize
                // Also support variable batch size (InputHeight=0 with InputWidth>0) for tabular data
                if (InputHeight <= 0 && InputWidth <= 0)
                {
                    // Both dimensions missing - try to infer from InputSize
                    if (InputSize > 0)
                    {
                        // Try to infer square dimensions (e.g., 784 = 28x28)
                        int sqrtSize = (int)Math.Sqrt(InputSize);
                        if (sqrtSize * sqrtSize == InputSize)
                        {
                            InputHeight = sqrtSize;
                            InputWidth = sqrtSize;
                        }
                        else
                        {
                            // For non-square sizes, use 1 x InputSize (flattened representation)
                            InputHeight = 1;
                            InputWidth = InputSize;
                        }
                    }
                    else
                    {
                        throw new ArgumentException("For TwoDimensional input, provide either (InputHeight and InputWidth) or InputSize. At least one dimension specification is required.");
                    }
                }
                else if (InputHeight <= 0 && InputWidth > 0)
                {
                    // InputHeight=0 with InputWidth>0 is valid for tabular data where:
                    // - InputWidth = number of features (known at architecture time)
                    // - InputHeight = batch/sample size (variable, determined at runtime)
                    // Try to infer from InputSize if provided, otherwise default to 1
                    if (InputSize > 0 && InputSize % InputWidth == 0)
                    {
                        InputHeight = InputSize / InputWidth;
                    }
                    else if (InputSize == 0)
                    {
                        // No InputSize or InputHeight provided: assume a 1 x InputWidth 2D input
                        // Configure a single-row input shape; batching is handled separately from these dimensions
                        InputHeight = 1;
                        InputSize = InputWidth;
                    }
                    else
                    {
                        // Default InputHeight=1 for single-sample or variable batch processing
                        // The network will handle batches dynamically at runtime
                        InputHeight = 1;
                        if (InputSize <= 0)
                        {
                            // Set InputSize to InputWidth for single-sample case
                            InputSize = InputWidth;
                        }
                    }
                }
                else if (InputWidth <= 0 && InputHeight > 0)
                {
                    // Only InputWidth missing - infer from InputSize and InputHeight
                    if (InputSize > 0 && InputSize % InputHeight == 0)
                    {
                        InputWidth = InputSize / InputHeight;
                    }
                    else
                    {
                        throw new ArgumentException($"Cannot infer InputWidth: InputSize ({InputSize}) must be divisible by InputHeight ({InputHeight}).");
                    }
                }
                if (InputDepth != 1)
                {
                    throw new ArgumentException("InputDepth should be 1 for TwoDimensional input.");
                }
                break;

            case InputType.ThreeDimensional:
                // Spatial dims may be -1 (sentinel) for PyTorch-LazyConv2d-style models
                // that resolve H/W on the first Forward call. Channels (InputDepth) must
                // still be a concrete positive int because lazy convolution allocates
                // weights with shape [outChannels, inChannels, k, k] on first forward.
                if (InputDepth <= 0)
                {
                    throw new ArgumentException("InputDepth must be greater than 0 for ThreeDimensional input.");
                }
                // Normalize the unsupplied default (H = 0 AND W = 0) into the lazy
                // sentinel (-1, -1). The pre-#1209 contract required positive H/W;
                // post-#1209 users routinely construct architectures without
                // spatial dims and rely on the first Forward to resolve them. A
                // single dimension at zero is still half-dynamic and rejected.
                if (InputHeight == 0 && InputWidth == 0)
                {
                    InputHeight = -1;
                    InputWidth = -1;
                }
                if ((InputHeight <= 0 && InputHeight != -1) || (InputWidth <= 0 && InputWidth != -1))
                {
                    throw new ArgumentException("InputHeight and InputWidth must be greater than 0 (or -1 for dynamic spatial dims) for ThreeDimensional input.");
                }
                if ((InputHeight == -1) != (InputWidth == -1))
                {
                    throw new ArgumentException("Half-dynamic spatial dims are not supported. Set both InputHeight and InputWidth to -1 for dynamic input, or provide concrete values for both.");
                }
                break;

            case InputType.FourDimensional:
                // Same lazy-spatial convention as ThreeDimensional, with InputFrames also required.
                if (InputFrames <= 0 || InputDepth <= 0)
                {
                    throw new ArgumentException("InputFrames and InputDepth must be greater than 0 for FourDimensional (temporal video) input.");
                }
                if (InputHeight == 0 && InputWidth == 0)
                {
                    InputHeight = -1;
                    InputWidth = -1;
                }
                if ((InputHeight <= 0 && InputHeight != -1) || (InputWidth <= 0 && InputWidth != -1))
                {
                    throw new ArgumentException("InputHeight and InputWidth must be greater than 0 (or -1 for dynamic spatial dims) for FourDimensional input.");
                }
                if ((InputHeight == -1) != (InputWidth == -1))
                {
                    throw new ArgumentException("Half-dynamic spatial dims are not supported. Set both InputHeight and InputWidth to -1 for dynamic input, or provide concrete values for both.");
                }
                break;

            default:
                throw new ArgumentException("Invalid InputDimensionality specified.");
        }

        // Calculate size AFTER dimension inference (important for TwoDimensional with inferred dimensions).
        // When spatial dims are dynamic (sentinel -1), InputSize cannot be precomputed and the
        // size validation / layer-shape check are skipped; the lazy first-forward path resolves them.
        if (HasDynamicSpatialDims)
        {
            // Don't overwrite InputSize when dynamic; leave whatever the user provided (typically 0).
            return;
        }

        int calculatedSize = InputType switch
        {
            InputType.OneDimensional => InputSize,
            InputType.TwoDimensional => InputHeight * InputWidth,
            InputType.ThreeDimensional => InputHeight * InputWidth * InputDepth,
            InputType.FourDimensional => InputFrames * InputHeight * InputWidth * InputDepth,
            _ => throw new InvalidOperationException("Invalid InputDimensionality"),
        };

        // Only validate if InputSize was explicitly provided by the user (not inferred/computed)
        // This prevents false positives when InputSize was set during dimension inference
        if (inputSizeWasProvided && InputSize != calculatedSize)
        {
            throw new ArgumentException($"Provided InputSize ({InputSize}) does not match the calculated size based on dimensions ({calculatedSize}). For {InputType} input, use either InputSize or the appropriate dimension parameters, not both.");
        }

        // If InputSize wasn't provided, set it to the calculated size
        if (InputSize == 0)
        {
            InputSize = calculatedSize;
        }

        // Validate layers if provided
        if (Layers != null && Layers.Count > 0)
        {
            var firstLayer = Layers[0];
            var firstShape = firstLayer.GetInputShape();
            // Lazy layers carry -1 placeholders until first Forward; skip the strict
            // size check and let runtime shape resolution validate the dimensions.
            bool firstIsLazy = firstShape.Length == 0 || firstShape.Any(d => d <= 0);
            // Embedding-category first layers (EmbeddingLayer, positional encodings, custom
            // subclasses) consume a SEQUENCE OF TOKEN INDICES and declare a per-token broadcast
            // input shape of [1] — their flattened "input size" (1) intentionally differs from the
            // architecture InputSize (the sequence length). Recognise them and skip the strict
            // size check (#1321); runtime shape resolution validates the real dimensions.
            if (!firstIsLazy && !IsEmbeddingCategoryLayer(firstLayer))
            {
                int firstLayerInputSize = firstShape.Aggregate(1, (a, b) => a * b);
                if (firstLayerInputSize != InputSize)
                {
                    throw new ArgumentException($"The first layer's input size ({firstLayerInputSize}) must match the input size ({InputSize}).");
                }
            }
        }
    }

    /// <summary>
    /// True when <paramref name="layer"/> is an embedding-category layer (EmbeddingLayer,
    /// positional encoding, or a custom subclass). Such layers consume token INDICES and declare a
    /// per-token broadcast input shape, so the architecture-level and inter-layer input-size checks
    /// must not be applied to them (#1321/#1323). Recognised via <c>LayerBase.GetLayerCategory()</c>
    /// (which name-matches "Embedding"/"Positional") with a type-name fallback for layers that do
    /// not derive from <c>LayerBase</c>.
    /// </summary>
    internal static bool IsEmbeddingCategoryLayer(ILayer<T> layer)
    {
        if (layer is null) return false;
        // Category path: a LayerBase subclass that reports LayerCategory.Embedding.
        if (layer is Layers.LayerBase<T> lb && lb.GetLayerCategory() == Interfaces.LayerCategory.Embedding)
            return true;
        // Name-based fallback (always checked, even for LayerBase subclasses): recognises custom
        // embedding/positional layers whose GetLayerCategory() does NOT report Embedding, and true
        // ILayer implementations that don't derive from LayerBase and can't report a category.
        var name = layer.GetType().Name;
        return name.IndexOf("Embedding", StringComparison.OrdinalIgnoreCase) >= 0
            || name.IndexOf("Positional", StringComparison.OrdinalIgnoreCase) >= 0;
    }

    /// <summary>
    /// Indicates whether this architecture declares dynamic (lazy) spatial dimensions —
    /// <see cref="InputHeight"/> and <see cref="InputWidth"/> set to <c>-1</c> as PyTorch-style
    /// sentinels, meaning the network resolves H/W from the actual input on the first forward.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Channel (<see cref="InputDepth"/>) and frame (<see cref="InputFrames"/>) dimensions remain
    /// required positive integers even when spatial dims are dynamic, because lazy convolution
    /// still needs the channel count at construction to size its kernel weights.
    /// </para>
    /// </remarks>
    public bool HasDynamicSpatialDims => InputHeight == -1 || InputWidth == -1;

    /// <summary>
    /// Creates an architecture for a network whose spatial dimensions are resolved on the first
    /// forward pass (PyTorch <c>LazyConv2d</c>-style). Suitable for detection backbones and any
    /// model that must process variable-size images in the same run.
    /// </summary>
    /// <param name="inputType">
    /// Either <see cref="InputType.ThreeDimensional"/> (image: <c>[C, H, W]</c>) or
    /// <see cref="InputType.FourDimensional"/> (temporal video: <c>[F, C, H, W]</c>).
    /// </param>
    /// <param name="taskType">The task this network performs.</param>
    /// <param name="channels">The channel count (<see cref="InputDepth"/>); required.</param>
    /// <param name="outputSize">The flattened output size (e.g. number of classes).</param>
    /// <param name="frames">For <see cref="InputType.FourDimensional"/>, the temporal frame count; ignored otherwise.</param>
    /// <returns>A new architecture with <see cref="HasDynamicSpatialDims"/> set to <c>true</c>.</returns>
    /// <exception cref="ArgumentException">Thrown when <paramref name="inputType"/> is not 3D or 4D.</exception>
    public static NeuralNetworkArchitecture<T> CreateDynamicSpatial(
        InputType inputType,
        NeuralNetworkTaskType taskType,
        int channels,
        int outputSize,
        int frames = 0)
    {
        if (inputType != InputType.ThreeDimensional && inputType != InputType.FourDimensional)
        {
            throw new ArgumentException(
                $"Dynamic spatial dims are only meaningful for ThreeDimensional or FourDimensional input; got {inputType}.",
                nameof(inputType));
        }

        return new NeuralNetworkArchitecture<T>(
            inputType: inputType,
            taskType: taskType,
            inputDepth: channels,
            inputHeight: -1,
            inputWidth: -1,
            inputFrames: frames,
            outputSize: outputSize);
    }

    /// <summary>
    /// True when this architecture is a <see cref="CreateLayerOnly"/> stub — a
    /// placeholder used by sub-modules / lazy backbones that don't carry a
    /// semantic input contract. <see cref="NeuralNetworkBase{T}"/> uses this
    /// flag to skip cached-data hydration and shape validation that would
    /// otherwise fire on the all-sentinel dims.
    /// </summary>
    public bool IsLayerOnly { get; private set; }

    /// <summary>
    /// Gets whether this architecture is an internal snapshot of a layer graph that was already
    /// validated when the source network was constructed.
    /// </summary>
    /// <remarks>
    /// Runtime shape reconciliation may change a layer's reported shape from its original
    /// per-sample declaration to a batched forward shape. Re-validating those runtime snapshots as
    /// if they were a newly authored architecture can reject a valid graph. This flag is set only by
    /// <see cref="IConfigurationCloneable.CloneConfiguration"/>; user-created architectures still
    /// receive the normal validation.
    /// </remarks>
    internal bool IsValidatedCloneSnapshot { get; private set; }

    /// <summary>
    /// Creates a "layer-only" architecture stub for sub-modules and detection
    /// backbones whose input contract is owned by a parent network. Every
    /// dimension is sentinel <c>-1</c>; <see cref="IsLayerOnly"/> returns
    /// <c>true</c> so the network base falls back to layer-derived shape
    /// resolution instead of reading <c>InputHeight</c> / <c>InputSize</c>.
    /// </summary>
    /// <returns>A stub architecture flagged as layer-only.</returns>
    /// <remarks>
    /// This is the API surface that satisfies #1214 — "make
    /// NeuralNetworkArchitecture optional in NeuralNetworkBase" — without
    /// disrupting the 100+ existing models that read <c>Architecture.X</c>
    /// from the base class. New layer-only models pass the stub; old models
    /// keep passing real architectures.
    /// </remarks>
    public static NeuralNetworkArchitecture<T> CreateLayerOnly()
    {
        // Build through the dynamic-spatial path with sentinel dims so
        // ValidateInputDimensions accepts -1 axes; flag IsLayerOnly =
        // true afterward. We can't construct via the OneDimensional ctor
        // because it rejects InputSize <= 0; ThreeDimensional with
        // dynamic spatial dims is the only branch that legally accepts
        // sentinels.
        var stub = CreateDynamicSpatial(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            channels: 1,
            outputSize: 0,
            frames: 0);
        stub.IsLayerOnly = true;
        return stub;
    }

    /// <summary>
    /// Rebuilds this blueprint with independent layer objects and no copied runtime parameters.
    /// </summary>
    /// <remarks>
    /// A <see cref="NeuralNetwork{T}"/> stores the architecture supplied to its constructor and uses
    /// the architecture's layer objects directly. The generic clone engine therefore cannot pass the
    /// same architecture to a new network: that would make both networks own the same mutable layers.
    /// Layer construction metadata is already the generated, central contract used by serialization,
    /// so use it here as well instead of adding per-layer clone overrides.
    /// </remarks>
    object IConfigurationCloneable.CloneConfiguration() => CloneForModelConstruction();

    /// <summary>
    /// The model that has taken ownership of this architecture's layer objects, if any.
    /// </summary>
    /// <remarks>
    /// Weak so an architecture can never keep a model alive. A collected owner leaves the architecture
    /// claimable again, which is correct: the layers it holds are no longer reachable through a live model.
    /// </remarks>
    private WeakReference<object>? _owner;

    /// <summary>
    /// Serializes ownership decisions for the mutable layer graph.
    /// </summary>
    private readonly object _ownerSync = new();

    /// <summary>
    /// Records that <paramref name="model"/> is about to use this architecture's layer objects, and refuses a
    /// SECOND model trying to do the same.
    /// </summary>
    /// <remarks>
    /// <para>Models built on this architecture take its layers BY REFERENCE - <c>InitializeLayers</c> does
    /// <c>Layers.AddRange(Architecture.Layers)</c>, in 800-odd model types. Two models constructed from one
    /// architecture instance therefore do not merely start from the same weights, they own the same mutable
    /// layer objects, and training either one trains both.</para>
    ///
    /// <para>That is silent, and its worst case is a reinforcement-learning target network: the target IS the
    /// online network, so the temporal-difference target is read from the network being updated in the same
    /// batch, and a twin-critic minimum reduces to <c>min(Q, Q)</c>. Nothing throws, nothing warns, and the
    /// resulting training curves look entirely ordinary. <see cref="CloneForModelConstruction"/> is the
    /// remedy and the finance agents already call it - but nothing made the mistake impossible to repeat, and
    /// the next model with a target network would repeat it exactly as quietly.</para>
    ///
    /// <para>Only architectures that CARRY layers are claimed. When <see cref="Layers"/> is empty each model
    /// builds its own from the default factory, so there is nothing to share and reuse is perfectly safe -
    /// that is the common case and it stays unaffected.</para>
    /// </remarks>
    internal void ClaimForModel(object model)
    {
        lock (_ownerSync)
        {
            if (Layers.Count == 0)
            {
                return;
            }

            if (_owner is null)
            {
                _owner = new WeakReference<object>(model);
                return;
            }

            // The same model re-initialising itself - deserialization and lazy shape resolution both re-enter
            // InitializeLayers on an existing instance - is not a second owner.
            if (!_owner.TryGetTarget(out var existing) || ReferenceEquals(existing, model))
            {
                _owner.SetTarget(model);
                return;
            }

            throw new InvalidOperationException(
                $"This {nameof(NeuralNetworkArchitecture<T>)} already belongs to a {existing.GetType().Name} and "
                + "carries explicit layers, which models take BY REFERENCE. Constructing a second model from it "
                + "would give both models the same mutable layers, so training either would train both - the "
                + "failure that makes a reinforcement-learning target network silently equal to its online "
                + $"network. Build the second model from {nameof(CloneForModelConstruction)}() so it gets "
                + "independent layers.");
        }
    }

    /// <summary>
    /// Whether a live model other than <paramref name="model"/> has claimed this architecture's layer objects.
    /// </summary>
    internal bool IsClaimedByAnotherModel(object model)
    {
        lock (_ownerSync)
        {
            return _owner is not null
                && _owner.TryGetTarget(out var existing)
                && !ReferenceEquals(existing, model);
        }
    }

    /// <summary>
    /// Releases a provisional layer-graph claim after the claiming model rejects the graph.
    /// </summary>
    /// <param name="model">The model whose claim should be released.</param>
    /// <remarks>
    /// Reference identity prevents a failed or stale constructor from releasing a newer model's claim.
    /// The same lock as <see cref="ClaimForModel"/> makes release-versus-claim ordering atomic.
    /// </remarks>
    internal void ReleaseForModel(object model)
    {
        lock (_ownerSync)
        {
            if (_owner is not null && _owner.TryGetTarget(out var existing) && ReferenceEquals(existing, model))
            {
                _owner = null;
            }
        }
    }

    /// <summary>
    /// Creates an independent architecture for another model that must not share this instance's
    /// mutable layer objects.
    /// </summary>
    internal NeuralNetworkArchitecture<T> CloneForModelConstruction()
    {
        if (IsLayerOnly)
        {
            var layerOnly = CreateLayerOnly();
            layerOnly._randomSeed = _randomSeed;
            layerOnly.UseAutodiff = UseAutodiff;
            layerOnly.IsInitialized = IsInitialized;
            return layerOnly;
        }

        var layerCopies = new List<ILayer<T>>(Layers.Count);
        foreach (var layer in Layers)
        {
            if (layer is not LayerBase<T> layerBase)
            {
                throw new NotSupportedException(
                    $"Layer '{layer.GetType().FullName}' does not derive from LayerBase and cannot "
                    + "publish generated construction metadata.");
            }

            Type runtimeLayerType = layer.GetType();

            // A layer from a CONSUMER assembly cannot be rebuilt through DeserializationHelper. That
            // helper resolves a layer from a NAME-keyed table populated by scanning AiDotNet's own
            // assembly, so an external type name is never in it and the lookup throws "Layer type X
            // is not supported for deserialization" before any of the tiers written to serve
            // consumer layers (generated factories, LayerFactoryRegistry, the reflection matcher)
            // can run. A string cannot name a type this assembly cannot reference, so the fix is to
            // stop going through a string at all for these layers.
            //
            // LayerBase already publishes exactly the right contract: its
            // IConfigurationCloneable.CloneConfiguration() rebuilds a layer's constructor-owned
            // structure BY TYPE -- generated factory, then the registry that discovers a consumer
            // assembly's own generated table, then reflection over recorded constructor state -- and
            // is documented for precisely this "layer held inside a constructor container" case.
            // Only external layers are routed to it; every AiDotNet layer keeps the existing path,
            // so this stays a fix rather than a re-plumbing of the 800-odd models that clone today.
            if (LayerCloning.IsDeclaredOutsideAiDotNet(runtimeLayerType))
            {
                if (((IConfigurationCloneable)layerBase).CloneConfiguration() is not ILayer<T> externalCopy)
                {
                    throw new NotSupportedException(
                        $"Layer '{runtimeLayerType.FullName}' produced a configuration clone that is "
                        + $"not an ILayer<{typeof(T).Name}>.");
                }

                layerCopies.Add(externalCopy);
                continue;
            }

            var metadata = layerBase.GetMetadata().ToDictionary(
                pair => pair.Key,
                pair => (object)pair.Value,
                StringComparer.Ordinal);
            Type registryLayerType = runtimeLayerType.IsGenericType
                ? runtimeLayerType.GetGenericTypeDefinition()
                : runtimeLayerType;
            string layerType = registryLayerType.FullName ?? registryLayerType.Name;
            layerCopies.Add(DeserializationHelper.CreateLayerFromType<T>(
                layerType,
                layer.GetInputShape(),
                layer.GetOutputShape(),
                metadata));
        }

        NeuralNetworkArchitecture<T> copy;
        if (GetType() == typeof(NeuralNetworkArchitecture<T>))
        {
            copy = new NeuralNetworkArchitecture<T>(
                inputType: InputType,
                taskType: TaskType,
                complexity: Complexity,
                inputSize: InputSize,
                inputHeight: InputHeight,
                inputWidth: InputWidth,
                inputDepth: InputDepth,
                outputSize: OutputSize,
                layers: layerCopies,
                shouldReturnFullSequence: ShouldReturnFullSequence,
                imageEmbeddingDim: ImageEmbeddingDim,
                textEmbeddingDim: TextEmbeddingDim,
                inputFrames: InputFrames);
        }
        else
        {
            // Preserve a derived architecture's semantic configuration. Rebuilding every blueprint as
            // NeuralNetworkArchitecture erased subtype-only values (for example CodeSynthesisArchitecture's
            // dimensions and UseDataFlow), so constructor replay rejected the result and silently selected
            // a model's parameterless/default constructor. The generated clone plan already knows how to
            // reconstruct the runtime subtype; replace only its initially carried layer references with the
            // independently rebuilt graph above.
            copy = (NeuralNetworkArchitecture<T>)CloneEngine.CopyConfiguration(this);
            copy.Layers.Clear();
            copy.Layers.AddRange(layerCopies);
        }

        copy._randomSeed = _randomSeed;
        copy.UseAutodiff = UseAutodiff;
        copy.IsInitialized = IsInitialized;
        copy.IsValidatedCloneSnapshot = true;

        return copy;
    }

    // ── Persistence of the descriptor ────────────────────────────────────────────────────────────────────
    //
    // A network's saved payload carries its layers and weights, and until format v10 it carried nothing of
    // the architecture that described them. Restoring into an instance built with some OTHER architecture --
    // which is exactly what AiModelResult.Deserialize does, because the model it restores into is a skeleton
    // the JSON layer constructed with that type's defaults (FeedForwardNeuralNetwork's parameterless
    // constructor declares a 128-wide input) -- left the restored layers paired with the skeleton's
    // descriptor, and every shape decision made from Architecture (input validation, batch-dimension
    // detection, lazy-layer resolution) then rejected the very inputs the model was trained on.
    //
    // The descriptor is every scalar instance field of the runtime architecture type, keyed by declaring
    // type and field name, so a subtype's own configuration (TransformerArchitecture's heads and widths,
    // CodeSynthesisArchitecture's language) travels without each subtype hand-writing a serializer, and a
    // field added next year travels too. Layer lists are not descriptor state -- the network payload owns
    // the layer objects -- and neither are the ownership claim nor the clone-snapshot marker, which describe
    // this instance's runtime history rather than the model.

    private const string DescriptorMagic = "NNARCH1";

    private static readonly HashSet<string> NonDescriptorFields = new(StringComparer.Ordinal)
    {
        nameof(_owner),
        nameof(_ownerSync),
        "<" + nameof(IsValidatedCloneSnapshot) + ">k__BackingField",
    };

    private static IEnumerable<System.Reflection.FieldInfo> DescriptorFields(Type runtimeType)
    {
        const System.Reflection.BindingFlags Flags = System.Reflection.BindingFlags.Instance
            | System.Reflection.BindingFlags.Public
            | System.Reflection.BindingFlags.NonPublic
            | System.Reflection.BindingFlags.DeclaredOnly;
        for (Type? type = runtimeType; type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var field in type.GetFields(Flags).OrderBy(f => f.Name, StringComparer.Ordinal))
            {
                if (NonDescriptorFields.Contains(field.Name)) continue;
                if (!IsDescriptorScalar(field.FieldType)) continue;
                yield return field;
            }
        }
    }

    /// <summary>Whether <paramref name="other"/> has the same settings. Whether a model was already built from one is none.</summary>
    internal bool HasSameSettings(NeuralNetworkArchitecture<T> other)
        => GetType() == other.GetType() && DescriptorFields(GetType())
            .Where(field => field.Name != "<" + nameof(IsInitialized) + ">k__BackingField")
            .All(field => Equals(field.GetValue(this), field.GetValue(other)));

    private static bool IsDescriptorScalar(Type type)
    {
        var underlying = Nullable.GetUnderlyingType(type) ?? type;
        return underlying.IsEnum
            || underlying == typeof(bool) || underlying == typeof(int) || underlying == typeof(long)
            || underlying == typeof(float) || underlying == typeof(double) || underlying == typeof(string);
    }

    private static string DescriptorKey(System.Reflection.FieldInfo field)
    {
        // A field reached through Type.GetFields always has a declaring type; the reflected type is the same one here.
        var declaring = field.DeclaringType ?? field.ReflectedType ?? typeof(object);
        var definition = declaring.IsGenericType ? declaring.GetGenericTypeDefinition() : declaring;
        return (definition.FullName ?? definition.Name) + "::" + field.Name;
    }

    /// <summary>
    /// Writes this architecture's descriptor: its runtime type and every scalar configuration value.
    /// </summary>
    internal void WriteDescriptor(BinaryWriter writer)
    {
        writer.Write(DescriptorMagic);
        var runtimeType = GetType();
        var definition = runtimeType.IsGenericType ? runtimeType.GetGenericTypeDefinition() : runtimeType;
        writer.Write(definition.FullName ?? definition.Name);

        var fields = DescriptorFields(runtimeType).ToList();
        writer.Write(fields.Count);
        foreach (var field in fields)
        {
            writer.Write(DescriptorKey(field));
            WriteDescriptorValue(writer, field.GetValue(this));
        }
    }

    /// <summary>
    /// Reads a descriptor written by <see cref="WriteDescriptor"/> and restores it into this instance.
    /// </summary>
    /// <remarks>
    /// Restores IN PLACE rather than replacing the object, because a network's subclass may alias its
    /// architecture in a field of its own and those views must keep describing the same model. Values whose
    /// field this runtime type does not have (a payload written by a different architecture subtype, or by a
    /// later version that added a field) are skipped; every field this type shares with the writer is
    /// restored, which always includes the whole base descriptor.
    /// </remarks>
    internal void ReadAndRestoreDescriptor(BinaryReader reader, bool apply = true)
    {
        string magic = reader.ReadString();
        if (!string.Equals(magic, DescriptorMagic, StringComparison.Ordinal))
            throw new InvalidDataException($"Serialized network carries an unrecognized architecture descriptor '{magic}'.");
        _ = reader.ReadString(); // writer's runtime architecture type, informational

        var fieldsByKey = DescriptorFields(GetType()).ToDictionary(DescriptorKey, StringComparer.Ordinal);
        int count = reader.ReadInt32();
        if (count < 0)
            throw new InvalidDataException($"Serialized network declares a negative architecture field count ({count}).");
        for (int i = 0; i < count; i++)
        {
            string key = reader.ReadString();
            object? value = ReadDescriptorValue(reader);
            if (!apply || !fieldsByKey.TryGetValue(key, out var field)) continue;

            var targetType = Nullable.GetUnderlyingType(field.FieldType) ?? field.FieldType;
            if (value is null)
            {
                if ((!field.FieldType.IsValueType || Nullable.GetUnderlyingType(field.FieldType) is not null)
                    && field.GetValue(this) is not null)
                    field.SetValue(this, null);
                continue;
            }

            object converted;
            try
            {
                converted = targetType.IsEnum
                    ? Enum.ToObject(targetType, value)
                    : Convert.ChangeType(value, targetType, System.Globalization.CultureInfo.InvariantCulture);
            }
            catch (Exception ex) when (ex is InvalidCastException or FormatException or OverflowException or ArgumentException)
            {
                // A corrupt or hand-edited payload: a value of the wrong kind, or one the field's type cannot hold.
                // Report it as the bad data it is, like every other malformed part of the network payload.
                throw new InvalidDataException(
                    $"Serialized architecture descriptor value for '{key}' ({value.GetType().Name} {value}) "
                    + $"does not fit the field's type {targetType.Name}.", ex);
            }
            // Write only what differs: a clone restores into an architecture that already matches, and
            // must not touch an instance another model may be reading.
            if (!Equals(field.GetValue(this), converted)) field.SetValue(this, converted);
        }
    }

    private enum DescriptorValueKind : byte
    {
        Null = 0,
        Boolean = 1,
        Int64 = 2,
        Double = 3,
        String = 4,
    }

    private static void WriteDescriptorValue(BinaryWriter writer, object? value)
    {
        switch (value)
        {
            case null:
                writer.Write((byte)DescriptorValueKind.Null);
                break;
            case bool b:
                writer.Write((byte)DescriptorValueKind.Boolean);
                writer.Write(b);
                break;
            case string s:
                writer.Write((byte)DescriptorValueKind.String);
                writer.Write(s);
                break;
            case float f:
                writer.Write((byte)DescriptorValueKind.Double);
                writer.Write((double)f);
                break;
            case double d:
                writer.Write((byte)DescriptorValueKind.Double);
                writer.Write(d);
                break;
            case Enum e:
                writer.Write((byte)DescriptorValueKind.Int64);
                writer.Write(Convert.ToInt64(e, System.Globalization.CultureInfo.InvariantCulture));
                break;
            default:
                writer.Write((byte)DescriptorValueKind.Int64);
                writer.Write(Convert.ToInt64(value, System.Globalization.CultureInfo.InvariantCulture));
                break;
        }
    }

    private static object? ReadDescriptorValue(BinaryReader reader)
    {
        var kind = (DescriptorValueKind)reader.ReadByte();
        return kind switch
        {
            DescriptorValueKind.Null => null,
            DescriptorValueKind.Boolean => reader.ReadBoolean(),
            DescriptorValueKind.Int64 => reader.ReadInt64(),
            DescriptorValueKind.Double => reader.ReadDouble(),
            DescriptorValueKind.String => reader.ReadString(),
            _ => throw new InvalidDataException($"Serialized architecture descriptor has unknown value kind {(byte)kind}."),
        };
    }
}

/// <summary>An architecture's scalar settings as bytes, reachable where the numeric type is not known.</summary>
internal interface IArchitectureDescriptor
{
    /// <summary>Writes every scalar setting.</summary>
    void WriteDescriptor(BinaryWriter writer);

    /// <summary>Replaces every scalar setting with the written one.</summary>
    void ReadAndRestoreDescriptor(BinaryReader reader);
}
