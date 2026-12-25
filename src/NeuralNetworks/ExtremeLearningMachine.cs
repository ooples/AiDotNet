using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Options;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents an Extreme Learning Machine (ELM), a type of feedforward neural network with a unique training approach.
/// </summary>
/// <remarks>
/// <para>
/// An Extreme Learning Machine is a special type of single-hidden-layer feedforward neural network that uses a
/// non-iterative training approach. Unlike traditional neural networks that use backpropagation to adjust all weights,
/// ELMs randomly assign the weights between the input and hidden layer and only train the weights between the hidden
/// and output layer. This is done analytically using a pseudo-inverse operation rather than through iterative
/// optimization, resulting in extremely fast training times while maintaining good generalization performance.
/// </para>
/// <para><b>For Beginners:</b> An Extreme Learning Machine is like a neural network on fast-forward.
/// 
/// Think of it like building a bridge:
/// - Traditional neural networks carefully adjust every piece of the bridge (slow but thorough)
/// - ELMs randomly set up most of the bridge, then only carefully adjust the final section
/// - This approach is much faster but can still create a surprisingly strong bridge
/// 
/// The "extreme" part refers to its extremely fast training time. While traditional networks
/// might take hours or days to train, ELMs can often be trained in seconds or minutes, making
/// them useful for applications where training speed is critical.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 10 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ExtremeLearningMachine&lt;float&gt;())
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.General)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Extreme Learning Machine: Theory and Applications", "https://doi.org/10.1016/j.neucom.2005.12.126", Year = 2006, Authors = "Guang-Bin Huang, Qin-Yu Zhu, Chee-Kheong Siew")]
public partial class ExtremeLearningMachine<T> : VectorModelLayoutBase<T>
{
    private readonly ExtremeLearningMachineOptions _options;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the size of the hidden layer (number of neurons).
    /// </summary>
    /// <value>An integer representing the number of neurons in the hidden layer.</value>
    /// <remarks>
    /// <para>
    /// The hidden layer size determines the dimensionality of the feature space that the ELM projects the input data into.
    /// A larger hidden layer can capture more complex patterns but may lead to overfitting with small datasets.
    /// This is a key hyperparameter that significantly affects the ELM's performance and capacity.
    /// </para>
    /// <para><b>For Beginners:</b> This is how many "pattern detectors" the network has.
    /// 
    /// Think of HiddenLayerSize as:
    /// - The number of different patterns the network can recognize
    /// - Like having a team of people each looking for specific features
    /// - More neurons (larger size) means more patterns can be detected
    /// - But too many neurons might make the network "memorize" rather than "learn"
    /// 
    /// For example, a hidden layer size of 100 means the network has 100 different
    /// pattern detectors that work together to analyze the input data.
    /// </para>
    /// </remarks>
    private readonly int _hiddenLayerSize;

    /// <summary>
    /// Initializes a new instance of the <see cref="ExtremeLearningMachine{T}"/> class with the specified architecture and hidden layer size.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="hiddenLayerSize">The number of neurons in the hidden layer.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Extreme Learning Machine with the specified architecture and hidden layer size.
    /// The hidden layer size is a key parameter that determines the capacity and learning ability of the ELM.
    /// After setting this parameter, the constructor initializes the network layers.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up a new ELM with a specific number of pattern detectors.
    /// 
    /// When creating a new ELM:
    /// - The architecture defines the overall structure (input and output sizes)
    /// - The hiddenLayerSize determines how many pattern detectors the network will have
    /// - The constructor sets up the initial structure, but doesn't train the network yet
    /// 
    /// Think of it like assembling a team of a specific size to look for patterns,
    /// where each team member will be randomly assigned what to look for.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ExtremeLearningMachine()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 1),
            hiddenLayerSize: 100)
    {
    }

    public ExtremeLearningMachine(NeuralNetworkArchitecture<T> architecture, int hiddenLayerSize, ILossFunction<T>? lossFunction = null, ExtremeLearningMachineOptions? options = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType))
    {
        _options = options ?? new ExtremeLearningMachineOptions();
        _options.Validate();
        Options = _options;
        _hiddenLayerSize = hiddenLayerSize;

        InitializeLayers();
    }

    /// <summary>
    /// Initializes the layers of the Extreme Learning Machine based on the architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the layers of the Extreme Learning Machine. If custom layers are provided in the architecture,
    /// those layers are used. Otherwise, default layers are created based on the architecture's specifications and
    /// the specified hidden layer size. A typical ELM consists of an input layer, a hidden layer with random weights,
    /// and an output layer.
    /// </para>
    /// <para><b>For Beginners:</b> This builds the structure of the neural network.
    /// 
    /// When initializing the layers:
    /// - If you've specified your own custom layers, the network will use those
    /// - If not, the network will create a standard set of layers suitable for an ELM:
    ///   1. A random input-to-hidden layer with fixed weights
    ///   2. A non-linear activation function (typically sigmoid or tanh)
    ///   3. A trainable hidden-to-output layer
    /// 
    /// The most important part is that only the final layer (hidden-to-output)
    /// will be trained - the other layers will keep their random weights.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            // Use default layer configuration if no layers are provided
            Layers.AddRange(LayerHelper<T>.CreateDefaultELMLayers(Architecture, _hiddenLayerSize));
        }
    }

    /// <summary>
    /// An ELM's parameters cannot be written: the input-to-hidden weights are randomly initialized
    /// and stay fixed by construction, and the output weights are solved analytically by Train.
    /// </summary>
    /// <remarks>
    /// Stated as the capability rather than as a throw inside one method. The base refuses every
    /// mutating entry point from this one declaration, so the refusal cannot be applied to
    /// UpdateParameters and forgotten on SetParameters -- and reading, ParameterCount and
    /// GetParameters, keeps working, which a throw in the setter never distinguished.
    /// </remarks>
    protected override bool SupportsParameterMutation => false;
    /// <summary>
    /// Makes a prediction using the Extreme Learning Machine.
    /// </summary>
    /// <param name="input">The input tensor to process.</param>
    /// <returns>The output tensor containing the prediction.</returns>
    /// <remarks>
    /// <para>
    /// This method passes the input data through the Extreme Learning Machine network to make a prediction.
    /// It sequentially processes the input through all layers of the network, which typically includes a fixed
    /// random projection from the input layer to the hidden layer, followed by a nonlinear activation function,
    /// and finally the analytically trained weights from the hidden layer to the output layer.
    /// </para>
    /// <para><b>For Beginners:</b> This is how the ELM processes new data to make predictions.
    /// 
    /// The prediction process works in three stages:
    /// 1. Input data is projected through random weights to the hidden layer
    /// 2. A nonlinear activation function (like sigmoid) is applied to these projections
    /// 3. The resulting hidden layer activations are multiplied by the trained output weights
    /// 
    /// Unlike traditional neural networks, the first step uses fixed random weights that were never trained,
    /// which is part of what makes ELMs so unique and fast.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        // Process the input through each layer sequentially
        Tensor<T> current = input;

        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
        }

        return current;
    }

    /// <summary>
    /// Trains the Extreme Learning Machine on a single batch of data.
    /// </summary>
    /// <param name="input">The input tensor for training.</param>
    /// <param name="expectedOutput">The expected output tensor for the given input.</param>
    /// <remarks>
    /// <para>
    /// This method implements the ELM training algorithm, which is fundamentally different from traditional
    /// neural network training. Instead of using iterative optimization with backpropagation, ELM fixes the
    /// weights from input to hidden layer with random values and analytically calculates the optimal weights
    /// from hidden to output layer using a Moore-Penrose pseudo-inverse operation. This allows for extremely
    /// fast training compared to traditional neural networks.
    /// </para>
    /// <para><b>For Beginners:</b> This trains the ELM in one single step, which is much faster than traditional neural networks.
    /// 
    /// The ELM training process is unique:
    /// 1. The weights from input to hidden layer stay fixed at their random initial values
    /// 2. The input data is projected through these fixed random weights to get hidden layer activations
    /// 3. The optimal output weights are calculated using linear algebra (pseudo-inverse) in one step
    /// 
    /// This is like solving a system of equations directly rather than making many small adjustments,
    /// which is why ELMs can train thousands of times faster than traditional neural networks.
    /// </para>
    /// </remarks>
    /// <summary>
    /// This model has no parameter gradients: it is trained by a Moore-Penrose pseudoinverse solve,
    /// not by gradient descent.
    /// </summary>
    /// <remarks>
    /// Saying so explicitly is the honest answer, and the one the gradient-accessor contract asks
    /// for -- populate the surface from the tape, or state that it cannot be populated. Returning
    /// zeros here would claim every parameter had a vanishing gradient, which is a different and
    /// false statement. Huang et al. 2006: hidden weights stay random and frozen; output weights are solved directly.
    /// </remarks>
    /// <exception cref="NotSupportedException">Always, by design.</exception>
    public override Vector<T> GetParameterGradients() =>
        throw new NotSupportedException(
            $"{nameof(ExtremeLearningMachine<T>)} is trained by a Moore-Penrose pseudoinverse solve, not gradient "
            + "descent, so it has no parameter gradients to report.");

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        TrainWithRegularization(input, expectedOutput, _options.Regularization);

        return true;
    }

    /// <summary>
    /// Gets metadata about the Extreme Learning Machine model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the ELM, including its model type, hidden layer size,
    /// and additional configuration information. This metadata is useful for model management
    /// and for generating reports about the model's structure and configuration.
    /// </para>
    /// <para><b>For Beginners:</b> This provides a summary of your ELM's configuration.
    /// 
    /// The metadata includes:
    /// - The type of model (Extreme Learning Machine)
    /// - The size of the hidden layer
    /// - Information about the layers and their configurations
    /// - Serialized data that can be used to save and reload the model
    /// 
    /// Think of it like a label that describes the specific type and characteristics
    /// of your neural network. This is useful for organizing and managing multiple models.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "HiddenLayerSize", _hiddenLayerSize },
                { "InputSize", Architecture.InputSize },
                { "OutputSize", Architecture.OutputSize },
                { "LayerCount", Layers.Count },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <summary>
    /// Trains the ELM using regularized least squares for improved generalization.
    /// </summary>
    /// <param name="input">The input tensor for training.</param>
    /// <param name="expectedOutput">The expected output tensor for the given input.</param>
    /// <param name="regularizationFactor">The regularization factor (lambda) to use. Default is 0.01.</param>
    /// <remarks>
    /// <para>
    /// This method implements a regularized version of the ELM training algorithm. It adds a regularization term
    /// to the pseudoinverse calculation, which helps prevent overfitting. The formula becomes:
    /// OutputWeights = (H^T * H + λI)^(-1) * H^T * T, where λ is the regularization factor, I is the identity matrix,
    /// H is the hidden layer activations, and T is the target output.
    /// </para>
    /// <para><b>For Beginners:</b> This is a more robust training method that helps prevent overfitting.
    /// 
    /// Regularization is like adding a penalty for overly complex solutions:
    /// - It keeps the weights from becoming too large or specialized to the training data
    /// - It helps the model generalize better to new, unseen data
    /// - The regularization factor controls how strong this penalty is
    /// 
    /// Training again adds the new data to what was seen before, so the batches of a data set give the same weights as
    /// all of it at once. Going over the same data several times counts it several times, which weakens the penalty.
    ///
    /// This method still trains in one fast step (unlike traditional neural networks),
    /// but produces weights that typically work better on new data.
    /// </para>
    /// </remarks>
    public void TrainWithRegularization(Tensor<T> input, Tensor<T> expectedOutput, double regularizationFactor = 0.01)
    {
        // Check if the network structure matches the ELM requirements
        if (Layers.Count < 3)
        {
            throw new InvalidOperationException("ELM requires at least 3 layers: input projection, activation, and output.");
        }

        if (double.IsNaN(regularizationFactor) || double.IsInfinity(regularizationFactor) || regularizationFactor < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(regularizationFactor), regularizationFactor,
                "The regularization factor must be a finite number of at least 0.");
        }

        RidgeReadout.RequireFinite(input, nameof(input));
        RidgeReadout.RequireFinite(expectedOutput, nameof(expectedOutput));

        // The fixed random projection and its activation; the last two layers are the readout and its activation.
        int encoderEnd = Layers.Count - 2;
        var hidden = input;
        for (int i = 0; i < encoderEnd; i++)
        {
            hidden = Layers[i].Forward(hidden);
        }

        int units = hidden.Shape[hidden.Rank - 1];
        int rows = hidden.Length / units;
        RidgeReadout.RequireFinite(hidden, nameof(input));

        // The dense readout stores its weights and then its biases; the method has no output bias, so those stay zero.
        var readout = Layers[Layers.Count - 1].ParameterCount > 0 ? Layers[Layers.Count - 1] : Layers[Layers.Count - 2];
        // Custom layers may leave the architecture's output size unset.
        int outputs = Architecture.OutputSize > 0 ? Architecture.OutputSize : readout.GetOutputShape()[^1];
        if (outputs < 1)
            throw new InvalidOperationException("The readout layer does not state its width. Set the architecture's output size.");
        if (expectedOutput.Length != rows * outputs)
        {
            throw new ArgumentException(
                $"Expected {outputs} target value(s) for each of the {rows} sample(s), got [{string.Join(", ", expectedOutput.Shape.ToArray())}].",
                nameof(expectedOutput));
        }

        // Double, because forming H'H squares the condition number.
        var design = Engine.Reshape(hidden, new[] { rows, units }).Cast<double>();
        var targets = Engine.Reshape(expectedOutput, new[] { rows, outputs }).Cast<double>();
        var transposed = Engine.TensorTranspose(design);
        var previousHidden = _hiddenProducts is null ? null : new Tensor<double>(_hiddenProducts, [units, units]);
        var previousTarget = _targetProducts is null ? null : new Tensor<double>(_targetProducts, [units, outputs]);
        var hiddenProducts = RidgeReadout.Add(Engine, previousHidden, Engine.TensorMatMul(transposed, design));
        var targetProducts = RidgeReadout.Add(Engine, previousTarget, Engine.TensorMatMul(transposed, targets));
        var weights = (regularizationFactor > 0
            ? RidgeReadout.Solve(Engine, hiddenProducts, targetProducts, regularizationFactor, nameof(ExtremeLearningMachineOptions.Regularization))
            : RidgeReadout.SolveWithPseudoInverse(Engine, hiddenProducts, targetProducts, MatrixExtensions.MachineEpsilon<T>())).Cast<T>();

        readout.SetParameters(Vector<T>.Concatenate(weights.ToVector(), new Vector<T>(outputs)));
        _hiddenProducts = hiddenProducts.ToArray();
        _targetProducts = targetProducts.ToArray();

        var prediction = hidden;
        for (int i = encoderEnd; i < Layers.Count; i++)
        {
            prediction = Layers[i].Forward(prediction);
        }

        LastLoss = LossFunction.CalculateLoss(prediction.ToVector(), expectedOutput.ToVector());
    }

    // The state registry persists double arrays at native precision even for a float model.
    // H'H is [units, units] and H'T is [units, outputs].
    private double[]? _hiddenProducts;
    private double[]? _targetProducts;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Older files did not retain the sufficient statistics. Do not mix in batches from the destination.
        state.ResetWhenAbsent("ExtremeLearningMachine._hiddenProducts", () => _hiddenProducts = null);
        state.ResetWhenAbsent("ExtremeLearningMachine._targetProducts", () => _targetProducts = null);
        // Releases up to 0.237.1 always trained with 0.01, so a model they saved keeps training that way.
        state.DeclareLayoutVersion("ExtremeLearningMachine.Regularization", 1, saved =>
        {
            if (saved == 0) _options.Regularization = 0.01;
        });
    }
}
