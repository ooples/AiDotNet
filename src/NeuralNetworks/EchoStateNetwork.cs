using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents an Echo State Network (ESN), a type of recurrent neural network with a sparsely connected hidden layer called a reservoir.
/// </summary>
/// <remarks>
/// <para>
/// An Echo State Network is a unique type of recurrent neural network where the connections between neurons in
/// the hidden layer (called the reservoir) are randomly generated and remain fixed during training. Only the
/// output connections from the reservoir to the output layer are trained. The reservoir acts as a dynamic
/// memory that transforms inputs into high-dimensional representations, enabling the network to process
/// temporal patterns effectively. The key characteristic of ESNs is the "echo state property" which ensures
/// that the effect of initial conditions gradually fades away.
/// </para>
/// <para><b>For Beginners:</b> An Echo State Network is like a pool of water that creates ripples from your input.
/// 
/// Think of it this way:
/// - You drop a stone into a pool of water (your input)
/// - The stone creates ripples that bounce around and interact in complex ways (the reservoir)
/// - Someone watches the pattern of ripples and learns to predict what comes next (the output layer)
/// - Only the person watching and predicting is trained - the water itself doesn't change how it ripples
/// 
/// This approach is particularly good for processing sequences, like speech or time series data,
/// because the ripples in the reservoir naturally capture patterns over time without needing
/// complex training procedures.
/// </para>
/// <para>
/// Input is one sequence, [time, features], or a batch, [batch, time, features]; the output has one row per time step.
/// Every sequence starts from an empty reservoir. Training is one ridge regression of the targets on the reservoir
/// states, over everything <c>Train</c> has seen since the last <see cref="FinalizeTraining"/>, so one pass over the
/// data is enough; more passes only weaken the regularization.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // One series of 500 steps with 1 value each; the target is the next value of every step.
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);
/// var network = new EchoStateNetwork&lt;double&gt;(architecture, reservoirSize: 100,
///     reservoirScalarActivation: new TanhActivation&lt;double&gt;());
/// network.Train(series, nextValues);          // [500, 1] and [500, 1]
/// var predictions = network.Predict(series);  // [500, 1]
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.General)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("The 'echo state' approach to analysing and training recurrent neural networks", "https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf", Year = 2001, Authors = "Herbert Jaeger")]
public partial class EchoStateNetwork<T> : SequenceModelLayoutBase<T>
{
    private readonly EchoStateNetworkOptions _options;

    /// <summary>
    /// Gets the size of the reservoir (number of neurons in the hidden layer).
    /// </summary>
    /// <value>An integer representing the number of reservoir neurons.</value>
    /// <remarks>
    /// <para>
    /// The reservoir size determines the dimensionality of the internal state space. A larger reservoir can
    /// capture more complex dynamics but requires more computational resources. The optimal size depends
    /// on the complexity of the task and the available data.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the size of the pool of water.
    /// 
    /// Think of ReservoirSize as:
    /// - How big your pool of water is
    /// - A larger reservoir (pool) can create more complex ripple patterns
    /// - This allows the network to remember and process more complex sequences
    /// - But a larger reservoir also needs more computing power
    /// 
    /// For example, a reservoir size of 100 means the network has 100 interconnected neurons
    /// that collectively form the network's dynamic memory.
    /// </para>
    /// </remarks>
    private int _reservoirSize;

    /// <summary>
    /// Gets the spectral radius that controls the dynamics of the reservoir.
    /// </summary>
    /// <value>A double between 0 and 1 representing the spectral radius.</value>
    /// <remarks>
    /// <para>
    /// The spectral radius is the largest absolute eigenvalue of the reservoir weight matrix. It controls the
    /// long-term behavior of the reservoir dynamics. A value less than 1.0 ensures the echo state property,
    /// which means that the effect of initial conditions and inputs will gradually fade away over time.
    /// Values closer to 1.0 allow the network to remember inputs for longer periods but may lead to instability.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how long ripples last in the pool.
    /// 
    /// Think of SpectralRadius as:
    /// - How quickly or slowly ripples fade away in your pool
    /// - Values closer to 1.0 make ripples last longer (better long-term memory)
    /// - Values closer to 0.0 make ripples fade quickly (better for rapidly changing patterns)
    /// - It's typically set between 0.7 and 0.99
    /// 
    /// This parameter helps balance between remembering past inputs long enough to be useful
    /// while still being responsive to new inputs.
    /// </para>
    /// </remarks>
    private T _spectralRadius;

    /// <summary>
    /// Gets the sparsity level of connections in the reservoir.
    /// </summary>
    /// <value>A double between 0 and 1 representing the connection sparsity.</value>
    /// <remarks>
    /// <para>
    /// The sparsity parameter determines what fraction of the possible connections between reservoir neurons
    /// are actually present. A value of 0.1 means that only about 10% of all possible connections exist.
    /// Sparse connectivity is a key feature of ESNs, making them computationally efficient and helping to
    /// create rich, diverse dynamics within the reservoir.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how interconnected the pool is.
    /// 
    /// Think of Sparsity as:
    /// - How many invisible barriers or channels exist in your pool
    /// - A higher sparsity value (like 0.9) means very few connections between areas
    /// - A lower value (like 0.1) means many connections between different areas
    /// - Lower sparsity creates richer dynamics but uses more computing power
    /// 
    /// Most Echo State Networks use sparse connections (values around 0.1 or 0.2)
    /// to create complex dynamics while keeping computation manageable.
    /// </para>
    /// </remarks>
    private T _sparsity;

    /// <summary>
    /// Always zero. Saved files hold this buffer, so it stays for files of earlier releases to load.
    /// </summary>
    [AiDotNet.Attributes.Buffer]
    private Vector<T> _reservoirState;

    /// <summary>
    /// Gets or sets the vector activation function applied to the input-to-reservoir connections.
    /// </summary>
    /// <value>The vector activation function for input-to-reservoir transformations, or null if using scalar activation.</value>
    /// <remarks>
    /// <para>
    /// This activation function is applied to the transformation from the input layer to the reservoir.
    /// It processes entire vectors at once rather than individual elements. This can allow for more
    /// complex transformations and is optional in the Echo State Network.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how input signals are transformed before entering the pool.
    /// 
    /// Think of this activation function as:
    /// - A special filter that processes your input before it creates ripples
    /// - It can transform the input in complex ways, working on the entire input at once
    /// - This is an advanced option that allows for more sophisticated input processing
    /// - Most simple ESNs don't need this and use element-wise (scalar) activation instead
    /// 
    /// If this is null, the network will use the scalar activation function instead.
    /// </para>
    /// </remarks>
    private IVectorActivationFunction<T>? _reservoirInputVectorActivation { get; set; }

    /// <summary>
    /// Gets or sets the vector activation function applied to the reservoir-to-output connections.
    /// </summary>
    /// <value>The vector activation function for reservoir-to-output transformations, or null if using scalar activation.</value>
    /// <remarks>
    /// <para>
    /// This activation function is applied to the transformation from the reservoir to the output layer.
    /// It processes entire vectors at once rather than individual elements. This can allow for more
    /// complex transformations and is optional in the Echo State Network.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how reservoir signals are transformed before producing output.
    /// 
    /// Think of this activation function as:
    /// - A filter that processes the reservoir state before generating predictions
    /// - It works on the entire reservoir state at once, allowing complex transformations
    /// - This is an advanced option for sophisticated ESN configurations
    /// - Most simple ESNs don't need this and use element-wise (scalar) activation instead
    /// 
    /// If this is null, the network will use the scalar activation function instead.
    /// </para>
    /// </remarks>
    private IVectorActivationFunction<T>? _reservoirOutputVectorActivation { get; set; }

    /// <summary>
    /// Gets or sets the vector activation function applied within the reservoir.
    /// </summary>
    /// <value>The vector activation function for internal reservoir dynamics, or null if using scalar activation.</value>
    /// <remarks>
    /// <para>
    /// This activation function is applied to the internal processing within the reservoir itself.
    /// It processes entire vectors at once rather than individual elements. This can allow for more
    /// complex transformations and is optional in the Echo State Network.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how signals propagate within the pool itself.
    /// 
    /// Think of this activation function as:
    /// - Rules for how ripples interact with each other inside the reservoir
    /// - It works on the entire state at once, allowing complex interactions
    /// - This is an advanced option for sophisticated ESN configurations
    /// - Most simple ESNs don't need this and use element-wise (scalar) activation instead
    /// 
    /// If this is null, the network will use the scalar activation function instead.
    /// </para>
    /// </remarks>
    private IVectorActivationFunction<T>? _reservoirVectorActivation { get; set; }

    /// <summary>
    /// Gets or sets the vector activation function applied to the output layer.
    /// </summary>
    /// <value>The vector activation function for the output layer, or null if using scalar activation.</value>
    /// <remarks>
    /// <para>
    /// This activation function is applied to the output layer of the network. It processes entire vectors
    /// at once rather than individual elements. This can allow for more complex transformations and is
    /// optional in the Echo State Network.
    /// </para>
    /// <para><b>For Beginners:</b> This determines the final transformation of your predictions.
    /// 
    /// Think of this activation function as:
    /// - A final filter that shapes the network's predictions
    /// - It works on the entire output at once, allowing complex transformations
    /// - This is an advanced option for sophisticated ESN configurations
    /// - Most simple ESNs don't need this and use element-wise (scalar) activation instead
    /// 
    /// If this is null, the network will use the scalar activation function instead.
    /// </para>
    /// </remarks>
    private IVectorActivationFunction<T>? _outputVectorActivation { get; set; }

    /// <summary>
    /// Gets or sets the scalar activation function applied to individual elements in the input-to-reservoir connections.
    /// </summary>
    /// <value>The scalar activation function for input-to-reservoir transformations, or null if using vector activation.</value>
    /// <remarks>
    /// <para>
    /// This activation function is applied to each individual element in the transformation from the input layer
    /// to the reservoir. Common choices include hyperbolic tangent (tanh) or sigmoid functions that introduce
    /// non-linearity into the network.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how each input value affects the pool.
    /// 
    /// Think of this activation function as:
    /// - A rule for how strongly each input value creates ripples
    /// - It works on each value separately (unlike vector activation)
    /// - Common choices limit values to certain ranges (like -1 to 1)
    /// - This non-linearity is crucial for the network to learn complex patterns
    /// 
    /// For example, a tanh activation squeezes values between -1 and 1, which keeps
    /// the reservoir dynamics stable and prevents values from growing too large.
    /// </para>
    /// </remarks>
    private IActivationFunction<T>? _reservoirInputScalarActivation { get; set; }

    /// <summary>
    /// Gets or sets the scalar activation function applied to individual elements in the reservoir-to-output connections.
    /// </summary>
    /// <value>The scalar activation function for reservoir-to-output transformations, or null if using vector activation.</value>
    /// <remarks>
    /// <para>
    /// This activation function is applied to each individual element in the transformation from the reservoir
    /// to the output layer. Common choices include hyperbolic tangent (tanh), sigmoid, or linear functions
    /// depending on the type of output required.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how each reservoir value affects the output.
    /// 
    /// Think of this activation function as:
    /// - A rule for how each reservoir neuron's state contributes to the prediction
    /// - It works on each value separately (unlike vector activation)
    /// - The choice depends on what kind of output you need
    /// - For instance, linear activation for regression, sigmoid for binary classification
    /// 
    /// This function shapes how the network translates the complex reservoir state
    /// into useful predictions.
    /// </para>
    /// </remarks>
    private IActivationFunction<T>? _reservoirOutputScalarActivation { get; set; }

    /// <summary>
    /// Gets or sets the scalar activation function applied to individual elements within the reservoir.
    /// </summary>
    /// <value>The scalar activation function for internal reservoir dynamics, or null if using vector activation.</value>
    /// <remarks>
    /// <para>
    /// This activation function is applied to each individual element in the internal processing within the reservoir.
    /// Common choices include hyperbolic tangent (tanh) or sigmoid functions that help maintain the stability
    /// of the reservoir dynamics.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how each neuron in the pool responds to signals.
    /// 
    /// Think of this activation function as:
    /// - A rule for how each individual neuron in the reservoir responds to input
    /// - It works on each neuron separately (unlike vector activation)
    /// - Usually non-linear functions like tanh that keep values within bounds
    /// - This helps create the rich, complex dynamics in the reservoir
    /// 
    /// Typically, a tanh function is used here to ensure the reservoir dynamics remain
    /// stable and the echo state property is maintained.
    /// </para>
    /// </remarks>
    private IActivationFunction<T>? _reservoirScalarActivation { get; set; }

    /// <summary>
    /// Gets or sets the scalar activation function applied to individual elements in the output layer.
    /// </summary>
    /// <value>The scalar activation function for the output layer, or null if using vector activation.</value>
    /// <remarks>
    /// <para>
    /// This activation function is applied to each individual element in the output layer. The choice depends
    /// on the task: linear for regression, sigmoid for binary classification, softmax for multi-class classification, etc.
    /// </para>
    /// <para><b>For Beginners:</b> This determines the form of your final predictions.
    /// 
    /// Think of this activation function as:
    /// - A rule for shaping the final output values of the network
    /// - It works on each output value separately (unlike vector activation)
    /// - The choice depends on what you're trying to predict:
    ///   - Linear for continuous values (like temperature prediction)
    ///   - Sigmoid for yes/no predictions (between 0 and 1)
    ///   - Tanh for values between -1 and 1
    /// 
    /// This final activation ensures the network's output is in the proper form for your specific problem.
    /// </para>
    /// </remarks>
    private IActivationFunction<T>? _outputScalarActivation { get; set; }

    /// <summary>
    /// The weight matrix for input-to-reservoir connections.
    /// </summary>
    [AiDotNet.Attributes.FrozenParameter]
    private Matrix<T> _inputWeights;

    /// <summary>
    /// The weight matrix for reservoir-to-reservoir connections.
    /// </summary>
    [AiDotNet.Attributes.FrozenParameter]
    private Matrix<T> _reservoirWeights;

    /// <summary>
    /// The weight matrix for reservoir-to-output connections.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _outputWeights;

    /// <summary>
    /// The bias vector for the reservoir.
    /// </summary>
    [AiDotNet.Attributes.FrozenParameter]
    private Vector<T> _reservoirBias;

    /// <summary>
    /// The bias vector for the output layer.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _outputBias;

    /// <summary>
    /// The current state of the reservoir.
    /// </summary>
    [AiDotNet.Attributes.Buffer]
    private Vector<T> _currentState;

    /// <summary>
    /// Leaking rate for controlling the update speed of reservoir neurons.
    /// Value between 0 and 1, default is 1.0 (no leaking).
    /// </summary>
    private T _leakingRate;

    /// <summary>
    /// Regularization parameter for ridge regression during training.
    /// </summary>
    private T _regularization;

    /// <summary>
    /// Random number generator for initialization: seeded from the options' <c>Seed</c>, else from the
    /// architecture's <c>RandomSeed</c>, else nondeterministic.
    /// </summary>
    private readonly Random _random;

    /// <summary>
    /// Input dimension size.
    /// </summary>
    private int _inputSize;

    /// <summary>
    /// Output dimension size.
    /// </summary>
    private int _outputSize;

    /// <summary>
    /// Warmup period for discarding initial transient reservoir states during training.
    /// </summary>
    private int _warmupPeriod;

    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Initializes a new instance of the <see cref="EchoStateNetwork{T}"/> class with vector activation functions.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="reservoirSize">The number of neurons in the reservoir.</param>
    /// <param name="spectralRadius">The spectral radius that controls the dynamics of the reservoir. Default is 0.9.</param>
    /// <param name="sparsity">The sparsity level of connections in the reservoir. Default is 0.1.</param>
    /// <param name="reservoirInputVectorActivation">The vector activation function for input-to-reservoir connections.</param>
    /// <param name="reservoirOutputVectorActivation">The vector activation function for reservoir-to-output connections.</param>
    /// <param name="reservoirVectorActivation">The vector activation function for internal reservoir dynamics.</param>
    /// <param name="outputVectorActivation">The vector activation function for the output layer.</param>
    /// <remarks>
    /// <para>
    /// This constructor initializes an Echo State Network with vector activation functions, which process entire
    /// vectors at once rather than individual elements. This allows for more complex transformations and is an
    /// advanced configuration option for the ESN.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up an Echo State Network with advanced vector-based processing.
    /// 
    /// When creating an ESN with this constructor:
    /// - You're choosing to use vector activation functions that process entire groups of values at once
    /// - This is a more advanced configuration that allows for more complex transformations
    /// - These vector activations can capture relationships between different elements in vectors
    /// - Most simple applications use the scalar constructor instead
    /// 
    /// Think of this as setting up a pool with sophisticated rules for how groups of
    /// ripples interact, rather than simple rules for individual ripples.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public EchoStateNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 1),
            reservoirSize: 100,
            reservoirInputVectorActivation: (IVectorActivationFunction<T>?)null,
            // The default instance deliberately skips warm-up; the published default is 10.
            options: new EchoStateNetworkOptions { WarmupPeriod = 0 })
    {
    }

    public EchoStateNetwork(
        NeuralNetworkArchitecture<T> architecture,
        int reservoirSize,
        ILossFunction<T>? lossFunction = null,
        IVectorActivationFunction<T>? reservoirInputVectorActivation = null,
        IVectorActivationFunction<T>? reservoirOutputVectorActivation = null,
        IVectorActivationFunction<T>? reservoirVectorActivation = null,
        IVectorActivationFunction<T>? outputVectorActivation = null,
        EchoStateNetworkOptions? options = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType))
    {
        _options = options ?? new EchoStateNetworkOptions();
        options ??= _options;
        _options.Validate();
        Options = _options;
        _random = CreateInitializationRandom(_options, architecture);
        _reservoirSize = reservoirSize;
        _spectralRadius = NumOps.FromDouble(options.SpectralRadius);
        _sparsity = NumOps.FromDouble(options.Sparsity);
        _inputSize = architecture.GetInputShape()[^1];
        _outputSize = architecture.OutputSize;
        _leakingRate = NumOps.FromDouble(options.LeakingRate);
        _regularization = NumOps.FromDouble(options.Regularization);
        _warmupPeriod = options.WarmupPeriod;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);

        // Initialize the reservoir state and other vectors/matrices
        _reservoirState = new Vector<T>(_reservoirSize);
        _inputWeights = new Matrix<T>(_inputSize, _reservoirSize);
        _reservoirWeights = new Matrix<T>(_reservoirSize, _reservoirSize);
        _outputWeights = new Tensor<T>([_reservoirSize, _outputSize]);
        _reservoirBias = new Vector<T>(_reservoirSize);
        _outputBias = new Vector<T>(_outputSize);
        _currentState = new Vector<T>(_reservoirSize); // Must match reservoir size, not input size

        // Initialize activation functions
        _reservoirInputVectorActivation = reservoirInputVectorActivation;
        _reservoirOutputVectorActivation = reservoirOutputVectorActivation;
        _reservoirVectorActivation = reservoirVectorActivation;
        _outputVectorActivation = outputVectorActivation;

        // Initialize weights with random values
        InitializeWeights();

        // Initialize layers
        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="EchoStateNetwork{T}"/> class with scalar activation functions.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="reservoirSize">The number of neurons in the reservoir.</param>
    /// <param name="spectralRadius">The spectral radius that controls the dynamics of the reservoir. Default is 0.9.</param>
    /// <param name="sparsity">The sparsity level of connections in the reservoir. Default is 0.1.</param>
    /// <param name="reservoirInputScalarActivation">The scalar activation function for input-to-reservoir connections.</param>
    /// <param name="reservoirOutputScalarActivation">The scalar activation function for reservoir-to-output connections.</param>
    /// <param name="reservoirScalarActivation">The scalar activation function for internal reservoir dynamics.</param>
    /// <param name="outputScalarActivation">The scalar activation function for the output layer.</param>
    /// <remarks>
    /// <para>
    /// This constructor initializes an Echo State Network with scalar activation functions, which process individual
    /// elements one at a time. This is the more common configuration for ESNs and is simpler than using vector
    /// activation functions.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up a standard Echo State Network with element-by-element processing.
    /// 
    /// When creating an ESN with this constructor:
    /// - You're using scalar activation functions that process each value individually
    /// - This is the more common and straightforward way to configure an ESN
    /// - Typical choices include tanh functions that keep values between -1 and 1
    /// - This approach is sufficient for most applications
    /// 
    /// Think of this as setting up a pool with simple rules for how individual
    /// water molecules behave, which collectively create complex ripple patterns.
    /// </para>
    /// </remarks>
    public EchoStateNetwork(
        NeuralNetworkArchitecture<T> architecture,
        int reservoirSize,
        ILossFunction<T>? lossFunction = null,
        IActivationFunction<T>? reservoirInputScalarActivation = null,
        IActivationFunction<T>? reservoirOutputScalarActivation = null,
        IActivationFunction<T>? reservoirScalarActivation = null,
        IActivationFunction<T>? outputScalarActivation = null,
        EchoStateNetworkOptions? options = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType))
    {
        _options = options ?? new EchoStateNetworkOptions();
        options ??= _options;
        _options.Validate();
        Options = _options;
        _random = CreateInitializationRandom(_options, architecture);
        _reservoirSize = reservoirSize;
        _spectralRadius = NumOps.FromDouble(options.SpectralRadius);
        _sparsity = NumOps.FromDouble(options.Sparsity);
        _inputSize = architecture.GetInputShape()[^1];
        _outputSize = architecture.OutputSize;
        _leakingRate = NumOps.FromDouble(options.LeakingRate);
        _regularization = NumOps.FromDouble(options.Regularization);
        _warmupPeriod = options.WarmupPeriod;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);

        // Initialize the reservoir state and other vectors/matrices
        _reservoirState = new Vector<T>(_reservoirSize);
        _inputWeights = new Matrix<T>(_inputSize, _reservoirSize);
        _reservoirWeights = new Matrix<T>(_reservoirSize, _reservoirSize);
        _outputWeights = new Tensor<T>([_reservoirSize, _outputSize]);
        _reservoirBias = new Vector<T>(_reservoirSize);
        _outputBias = new Vector<T>(_outputSize);
        _currentState = new Vector<T>(_reservoirSize); // Must match reservoir size, not input size

        // Initialize activation functions
        _reservoirInputScalarActivation = reservoirInputScalarActivation;
        _reservoirOutputScalarActivation = reservoirOutputScalarActivation;
        _reservoirScalarActivation = reservoirScalarActivation;
        _outputScalarActivation = outputScalarActivation;

        // Initialize weights with random values
        InitializeWeights();

        // Initialize layers
        InitializeLayers();
    }

    /// <summary>
    /// Initializes the weights and reservoir state.
    /// </summary>
    private void InitializeWeights()
    {
        // Initialize weights with small random values
        _inputWeights = new Matrix<T>(_inputSize, _reservoirSize);
        _reservoirWeights = new Matrix<T>(_reservoirSize, _reservoirSize);
        _outputWeights = new Tensor<T>([_reservoirSize, _outputSize]);
        _reservoirBias = new Vector<T>(_reservoirSize);
        _outputBias = new Vector<T>(_outputSize);
        _currentState = new Vector<T>(_reservoirSize); // Start with zero state

        // Initialize input weights and reservoir bias
        var inputRaw = new double[_inputSize * _reservoirSize];
        for (int i = 0; i < inputRaw.Length; i++)
        {
            inputRaw[i] = (_random.NextDouble() * 2 - 1) * 0.1;
        }
        Array.ConvertAll(inputRaw, NumOps.FromDouble).AsSpan().CopyTo(_inputWeights.AsWritableSpan());

        // Initialize reservoir weights with sparse connections based on sparsity
        double sparsity = NumOps.ToDouble(_sparsity);
        var resRaw = new double[_reservoirSize * _reservoirSize];
        var biasRaw = new double[_reservoirSize];
        for (int i = 0; i < _reservoirSize; i++)
        {
            int rowOffset = i * _reservoirSize;
            for (int j = 0; j < _reservoirSize; j++)
            {
                if (_random.NextDouble() < sparsity)
                {
                    resRaw[rowOffset + j] = (_random.NextDouble() * 2 - 1) * 0.1;
                }
            }

            biasRaw[i] = (_random.NextDouble() * 2 - 1) * 0.1;
        }
        Array.ConvertAll(resRaw, NumOps.FromDouble).AsSpan().CopyTo(_reservoirWeights.AsWritableSpan());
        Array.ConvertAll(biasRaw, NumOps.FromDouble).AsSpan().CopyTo(_reservoirBias.AsWritableSpan());

        // Scale reservoir weights to achieve desired spectral radius
        _reservoirWeights = ScaleToSpectralRadius(_reservoirWeights, NumOps.ToDouble(_spectralRadius));

        // Initialize output weights with small random values (Xavier-like initialization).
        // Zero initialization causes Predict to always return zero before training,
        // which makes DifferentInputs/ScaledInput tests fail.
        double scale = 1.0 / Math.Sqrt(_reservoirSize);
        var outRaw = new double[_reservoirSize * _outputSize];
        for (int i = 0; i < outRaw.Length; i++)
        {
            outRaw[i] = (_random.NextDouble() * 2 - 1) * scale;
        }
        Array.ConvertAll(outRaw, NumOps.FromDouble).AsSpan().CopyTo(_outputWeights.AsWritableSpan());
        _outputWeights.MarkModified();

        _outputBias.AsWritableSpan().Fill(NumOps.Zero);
    }

    /// <summary>
    /// The random source for the reservoir draw: the options' <c>Seed</c> first, then the architecture's
    /// <c>RandomSeed</c>, so a seeded network draws the same reservoir every time.
    /// </summary>
    private static Random CreateInitializationRandom(EchoStateNetworkOptions options, NeuralNetworkArchitecture<T> architecture)
    {
        int? seed = options.Seed ?? architecture.RandomSeed;
        return seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Scales a matrix so its spectral radius (largest eigenvalue modulus) equals <paramref name="targetRadius"/>.
    /// </summary>
    /// <param name="matrix">The matrix to scale.</param>
    /// <param name="targetRadius">The target spectral radius.</param>
    /// <returns>The scaled matrix; an all-zero matrix is returned unchanged.</returns>
    /// <remarks>
    /// The radius is max_i |lambda_i| over the complex eigenvalues of the non-symmetric reservoir (Jaeger 2001;
    /// numpy.linalg.eigvals), computed exactly by the shared Hessenberg / Francis QR routine of
    /// <see cref="AiDotNet.NeuralNetworks.Layers.ReservoirLayer{T}"/>. A power-iteration Rayleigh quotient misses a dominant complex pair
    /// and left reservoirs with radius 4.6 for a 0.9 target, breaking the echo state property.
    /// </remarks>
    private Matrix<T> ScaleToSpectralRadius(Matrix<T> matrix, double targetRadius)
    {
        double currentRadius = AiDotNet.NeuralNetworks.Layers.ReservoirLayer<T>.SpectralRadius(Engine, Tensor<T>.FromMatrix(matrix).Cast<double>());

        // A sparse reservoir can come out all zero; there is nothing to scale then.
        if (!(currentRadius > 0) || double.IsInfinity(currentRadius))
            return matrix;

        return Engine.MatrixMultiplyScalar(matrix, NumOps.FromDouble(targetRadius / currentRadius));
    }

    // The sums X'X and X'Y of the states (with a constant 1) and targets seen in this training run, in double: forming
    // X'X squares the condition number.
    // They are saved, so a loaded or cloned model continues the run.
    // Absent until a run has seen samples; the readout works without them.
    [Scratch]
    private double[]? _stateProducts;

    [Scratch]
    private double[]? _targetProducts;

    // True for a model of release 0.237.1 or earlier, whose readout was fitted on a state that had settled on one input.
    private bool _readoutUsesSettledState;

    /// <summary>
    /// Clears the state that <see cref="PredictSequence"/> carries from one call to the next.
    /// </summary>
    public void ResetReservoirState()
    {
        _currentState = new Vector<T>(_reservoirSize);
    }

    /// <summary>
    /// Sets how much of the new activation enters the state at each step; 1 replaces the state.
    /// </summary>
    /// <param name="leakingRate">A value above 0 and at most 1.</param>
    public void SetLeakingRate(double leakingRate)
    {
        if (!(leakingRate > 0 && leakingRate <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(leakingRate), "Leaking rate must be above 0 and at most 1.");
        }

        _leakingRate = NumOps.FromDouble(leakingRate);
    }

    /// <summary>
    /// Sets the ridge regularization strength of the readout.
    /// </summary>
    /// <param name="regularization">A value of 0 or more.</param>
    public void SetRegularization(double regularization)
    {
        if (!(regularization >= 0))
        {
            throw new ArgumentOutOfRangeException(nameof(regularization), "Regularization must be non-negative.");
        }

        _regularization = NumOps.FromDouble(regularization);
    }

    /// <summary>
    /// Sets how many steps at the start of every training sequence are left out of the readout's fit.
    /// </summary>
    /// <param name="warmupPeriod">The number of steps, 0 or more.</param>
    public void SetWarmupPeriod(int warmupPeriod)
    {
        if (warmupPeriod < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(warmupPeriod), "Warmup period must be non-negative.");
        }

        _warmupPeriod = warmupPeriod;
    }

    /// <inheritdoc />
    /// <remarks>The network computes from its own fixed matrices and readout, not from a layer chain.</remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is { Count: > 0 })
        {
            throw new NotSupportedException(
                "An echo state network builds its own reservoir and readout and does not run custom layers. " +
                "Leave the architecture's layers empty, or use a NeuralNetwork with a ReservoirLayer.");
        }
    }

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareExact("EchoStateNetwork._stateProducts", () => _stateProducts, v => _stateProducts = v);
        state.DeclareExact("EchoStateNetwork._targetProducts", () => _targetProducts, v => _targetProducts = v);
        // Earlier releases did not save the sums, so their files start a new run.
        state.ResetWhenAbsent("EchoStateNetwork._stateProducts", () => _stateProducts = null);
        state.ResetWhenAbsent("EchoStateNetwork._targetProducts", () => _targetProducts = null);
        state.DeclareLayoutVersion("EchoStateNetwork.Readout", 1, saved =>
        {
            if (saved == 0) _readoutUsesSettledState = true;
        });
    }

    /// <inheritdoc />
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        // Earlier releases saved a layer chain next to the matrices; nothing read it.
        if (Layers.Count > 0) ClearLayers();
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    /// <remarks>One output row per time step. Each sequence starts from an empty reservoir.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var (sequences, batch, steps) = ToSequences(input);
        return ShapeOutput(Readout(States(sequences, batch, steps)), input, batch, steps, _outputSize);
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var (sequences, batch, steps) = ToSequences(input);
        var states = States(sequences, batch, steps);
        return new Dictionary<string, Tensor<T>>
        {
            ["Reservoir"] = ShapeOutput(states, input, batch, steps, _reservoirSize),
            ["Readout"] = ShapeOutput(Readout(states), input, batch, steps, _outputSize),
        };
    }

    /// <summary>
    /// Predicts one sequence given in parts, carrying the reservoir's state from part to part.
    /// </summary>
    /// <param name="inputSequence">The parts in order, each one step or [time, features].</param>
    /// <param name="resetState">Whether to start from an empty reservoir instead of where the last call ended.</param>
    /// <returns>The predictions for each part.</returns>
    public List<Tensor<T>> PredictSequence(List<Tensor<T>> inputSequence, bool resetState = true)
    {
        if (inputSequence is null) throw new ArgumentNullException(nameof(inputSequence));
        if (_readoutUsesSettledState)
        {
            throw new NotSupportedException(
                "This model was saved by release 0.237.1 or earlier, whose readout does not follow a sequence. Train it again.");
        }

        if (resetState) ResetReservoirState();

        var outputs = new List<Tensor<T>>(inputSequence.Count);
        foreach (var input in inputSequence)
        {
            var (sequences, batch, steps) = ToSequences(input);
            if (batch != 1)
                throw new ArgumentException("Each part must belong to one sequence, not to a batch.", nameof(inputSequence));

            var states = RunReservoir(sequences, 1, steps, new Tensor<T>(new[] { 1, _reservoirSize }, _currentState.Clone()));
            _currentState = new Vector<T>(states.AsSpan().Slice((steps - 1) * _reservoirSize, _reservoirSize).ToArray());
            outputs.Add(ShapeOutput(Readout(states), input, 1, steps, _outputSize));
        }

        return outputs;
    }

    /// <inheritdoc />
    public override Vector<T> GetParameterGradients() =>
        throw new NotSupportedException(
            $"{nameof(EchoStateNetwork<T>)} is trained by ridge regression on the linear readout, not gradient "
            + "descent, so it has no parameter gradients to report.");

    /// <inheritdoc />
    /// <remarks>
    /// Jaeger 2001: run the fixed reservoir over the sequence, drop the first steps, and regress the targets on the
    /// states. The states of every call since the last <see cref="FinalizeTraining"/> count.
    /// </remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        var (sequences, batch, steps) = ToSequences(input);
        int rows = batch * steps;
        if (expectedOutput.Length != rows * _outputSize)
        {
            throw new ArgumentException(
                $"Expected one target of {_outputSize} value(s) for each of the {rows} time step(s), got [{string.Join(", ", expectedOutput._shape)}].",
                nameof(expectedOutput));
        }

        int kept = steps - _warmupPeriod;
        if (kept < 1)
        {
            throw new ArgumentException(
                $"The sequence has {steps} time step(s) and the warm-up drops the first {_warmupPeriod}, so nothing is left to train on. " +
                $"Pass a longer sequence, [time, {_inputSize}], or a smaller {nameof(EchoStateNetworkOptions.WarmupPeriod)}.",
                nameof(input));
        }

        RidgeReadout.RequireFinite(input, nameof(input));

        // Fit a fresh sequence readout without changing a loaded settled-state model if validation or solving fails.
        var allStates = RunReservoir(sequences, batch, steps, new Tensor<T>(new[] { batch, _reservoirSize }));
        var states = DropWarmup(allStates, batch, steps, _reservoirSize);
        var targets = DropWarmup(expectedOutput, batch, steps, _outputSize);
        RidgeReadout.RequireFinite(targets, nameof(expectedOutput));

        // Each row is the state followed by a constant 1 for the bias.
        var wideStates = ReservoirOutput(states).Cast<double>();
        RidgeReadout.RequireFinite(wideStates, nameof(input));
        var ones = new Tensor<double>(new[] { batch * kept, 1 });
        ones.Fill(1.0);
        var design = Engine.TensorConcatenate(new[] { wideStates, ones }, axis: 1);
        var transposed = Engine.TensorTranspose(design);
        var stateProducts = Engine.TensorMatMul(transposed, design);
        var targetProducts = Engine.TensorMatMul(transposed, BeforeOutputActivation(targets.Cast<double>()));

        if (!_readoutUsesSettledState)
        {
            stateProducts = RidgeReadout.Add(Engine, Products(_stateProducts, _reservoirSize + 1), stateProducts);
            targetProducts = RidgeReadout.Add(Engine, Products(_targetProducts, _outputSize), targetProducts);
        }
        SolveReadout(stateProducts, targetProducts);
        _readoutUsesSettledState = false;
        _stateProducts = stateProducts.ToArray();
        _targetProducts = targetProducts.ToArray();

        LastLoss = _lossFunction.CalculateLoss(Readout(states).ToVector(), targets.ToVector());
        return true;
    }

    // One row per reservoir unit, and one for the bias.
    private Tensor<double>? Products(double[]? values, int columns)
        => values is null ? null : new Tensor<double>(values, [_reservoirSize + 1, columns]);

    /// <summary>
    /// Ends a training run: the readout stays, and the next <c>Train</c> call starts a new fit.
    /// </summary>
    /// <exception cref="InvalidOperationException">Nothing was trained since the last call.</exception>
    public void FinalizeTraining()
    {
        if (_stateProducts is null)
        {
            throw new InvalidOperationException("No training data collected. Call Train first.");
        }

        _stateProducts = null;
        _targetProducts = null;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ReservoirSize", _reservoirSize },
                { "SpectralRadius", NumOps.ToDouble(_spectralRadius) },
                { "Sparsity", NumOps.ToDouble(_sparsity) },
                { "InputSize", _inputSize },
                { "OutputSize", _outputSize },
                { "LeakingRate", NumOps.ToDouble(_leakingRate) },
                { "Regularization", NumOps.ToDouble(_regularization) },
                { "WarmupPeriod", _warmupPeriod }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    // [features] is one step, [time, features] one sequence, [batch, time, features] several.
    private (Tensor<T> Sequences, int Batch, int Steps) ToSequences(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 1 || input.Rank > 3 || input.Length == 0 || input.Shape[input.Rank - 1] != _inputSize)
        {
            throw new ArgumentException(
                $"Expected [time, {_inputSize}] or [batch, time, {_inputSize}], got [{string.Join(", ", input._shape)}].", nameof(input));
        }

        int batch = input.Rank == 3 ? input.Shape[0] : 1;
        int steps = input.Rank == 1 ? 1 : input.Shape[input.Rank - 2];
        return (Engine.Reshape(input, new[] { batch * steps, _inputSize }), batch, steps);
    }

    private Tensor<T> ShapeOutput(Tensor<T> rows, Tensor<T> input, int batch, int steps, int width)
        => input.Rank == 3 ? Engine.Reshape(rows, new[] { batch, steps, width }) : rows;

    // The reservoir's state after every step, [batch * time, reservoir].
    private Tensor<T> States(Tensor<T> sequences, int batch, int steps)
    {
        if (!_readoutUsesSettledState)
            return RunReservoir(sequences, batch, steps, new Tensor<T>(new[] { batch, _reservoirSize }));
        if (batch * steps != 1)
        {
            throw new NotSupportedException(
                "This model was saved by release 0.237.1 or earlier, whose readout takes one input at a time. " +
                "Pass a single step, or train the model again to use sequences.");
        }

        return SettledState(sequences);
    }

    private Tensor<T> RunReservoir(Tensor<T> sequences, int batch, int steps, Tensor<T> state)
    {
        var drive = Drive(sequences);
        var weights = Tensor<T>.FromMatrix(_reservoirWeights);
        if (steps == 1)
        {
            return Step(state, drive, weights);
        }

        int width = _reservoirSize;
        var drive3d = Engine.Reshape(drive, new[] { batch, steps, width });
        var stepStates = new Tensor<T>[steps];
        for (int t = 0; t < steps; t++)
        {
            var now = Engine.Reshape(
                Engine.TensorSlice(drive3d, new[] { 0, t, 0 }, new[] { batch, 1, width }),
                new[] { batch, width });
            state = Step(state, now, weights);
            stepStates[t] = Engine.Reshape(state, new[] { batch, 1, width });
        }

        return Engine.Reshape(Engine.TensorConcatenate(stepStates, axis: 1), new[] { batch * steps, width });
    }

    // What the input and the bias add to every step: f_in(u W_in) + b.
    private Tensor<T> Drive(Tensor<T> sequences)
    {
        var drive = Engine.TensorMatMul(sequences, Tensor<T>.FromMatrix(_inputWeights));
        drive = Activate(drive, _reservoirInputScalarActivation, _reservoirInputVectorActivation);
        return AddBias(drive, _reservoirBias);
    }

    // Broadcast the same row across every batch and, for sequence inputs, every time step.
    private Tensor<T> AddBias(Tensor<T> values, Vector<T> bias)
    {
        var row = new Tensor<T>(new[] { 1, bias.Length }, bias);
        return Engine.TensorAdd(values, Engine.TensorBroadcastTo(row, values._shape));
    }

    // x(t) = (1 - a) x(t-1) + a f(drive + x(t-1) W)
    private Tensor<T> Step(Tensor<T> state, Tensor<T> drive, Tensor<T> weights)
    {
        var total = Engine.TensorAdd(drive, Engine.TensorMatMul(state, weights));
        var activated = _reservoirScalarActivation is null && _reservoirVectorActivation is null
            ? Engine.TensorTanh(total)
            : Activate(total, _reservoirScalarActivation, _reservoirVectorActivation);
        if (MathHelper.AlmostEqual(_leakingRate, NumOps.One)) return activated;

        return Engine.TensorAdd(
            Engine.TensorMultiplyScalar(state, NumOps.Subtract(NumOps.One, _leakingRate)),
            Engine.TensorMultiplyScalar(activated, _leakingRate));
    }

    // The state earlier releases fitted their readout on: one input repeated until the state stops moving.
    private Tensor<T> SettledState(Tensor<T> input)
    {
        const int maxSteps = 200;
        // Released readouts were fitted without the input projection activation.
        var drive = AddBias(Engine.TensorMatMul(input, Tensor<T>.FromMatrix(_inputWeights)), _reservoirBias);
        var weights = Tensor<T>.FromMatrix(_reservoirWeights);
        var state = new Tensor<T>(new[] { 1, _reservoirSize });
        T tolerance = NumOps.FromDouble(1e-6);
        for (int step = 1; step <= maxSteps; step++)
        {
            var next = Step(state, drive, weights);
            T moved = Engine.TensorMaxValue(Engine.TensorAbs(Engine.TensorSubtract(next, state)));
            state = next;
            if (step >= _warmupPeriod && NumOps.LessThan(moved, tolerance)) break;
        }

        return state;
    }

    private Tensor<T> ReservoirOutput(Tensor<T> states)
        => Activate(states, _reservoirOutputScalarActivation, _reservoirOutputVectorActivation);

    private Tensor<T> Readout(Tensor<T> states)
    {
        // Earlier releases fitted W_out directly on the settled state.
        var features = _readoutUsesSettledState ? states : ReservoirOutput(states);
        var linear = AddBias(Engine.TensorMatMul(features, _outputWeights), _outputBias);
        return Activate(linear, _outputScalarActivation, _outputVectorActivation);
    }

    private static Tensor<T> Activate(Tensor<T> values, IActivationFunction<T>? scalar, IVectorActivationFunction<T>? vector)
        => scalar is not null ? scalar.Activate(values) : vector is not null ? vector.Activate(values) : values;

    // The readout is fitted linearly, so the targets are taken back through the output activation first (Jaeger 2001).
    private Tensor<double> BeforeOutputActivation(Tensor<double> targets)
    {
        object? activation = (object?)_outputScalarActivation ?? _outputVectorActivation;
        if (activation is null or IdentityActivation<T>) return targets;

        bool tanh = activation is TanhActivation<T>;
        if (!tanh && activation is not SigmoidActivation<T>)
        {
            throw new NotSupportedException(
                $"The readout is solved in closed form, which needs an output activation that can be inverted: identity, tanh or sigmoid, not {activation.GetType().Name}.");
        }

        double lowest = tanh ? -1.0 : 0.0;
        if (!(Engine.TensorMinValue(targets) > lowest && Engine.TensorMaxValue(targets) < 1.0))
        {
            throw new ArgumentException(
                $"Targets must lie strictly between {lowest} and 1 with this output activation: it never reaches those values.");
        }

        // atanh(y) = log((1 + y) / (1 - y)) / 2 and logit(y) = log(y / (1 - y)).
        var odds = Engine.TensorDivide(Engine.TensorSubtractScalar(targets, lowest), Engine.ScalarMinusTensor(1.0, targets));
        var log = Engine.TensorLog(odds);
        return tanh ? Engine.TensorMultiplyScalar(log, 0.5) : log;
    }

    private Tensor<T> DropWarmup(Tensor<T> values, int batch, int steps, int width)
    {
        int kept = steps - _warmupPeriod;
        var result = new Tensor<T>(new[] { batch * kept, width });
        for (int b = 0; b < batch; b++)
        {
            values.AsSpan().Slice((b * steps + _warmupPeriod) * width, kept * width)
                .CopyTo(result.AsWritableSpan().Slice(b * kept * width, kept * width));
        }

        return result;
    }

    // W = (X'X + lambda I)^-1 X'Y, with the bias as the last row of W.
    private void SolveReadout(Tensor<double> stateProducts, Tensor<double> targetProducts)
    {
        var solution = RidgeReadout.Solve(
            Engine, stateProducts, targetProducts, NumOps.ToDouble(_regularization), nameof(EchoStateNetworkOptions.Regularization)).Cast<T>();
        solution.AsSpan().Slice(0, _reservoirSize * _outputSize).CopyTo(_outputWeights.AsWritableSpan());
        solution.AsSpan().Slice(_reservoirSize * _outputSize, _outputSize).CopyTo(_outputBias.AsWritableSpan());
    }
}
