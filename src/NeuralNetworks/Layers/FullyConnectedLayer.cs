using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Represents a fully connected layer in a neural network where every input neuron connects to every output neuron.
/// </summary>
/// <remarks>
/// <para>
/// A fully connected layer, also known as a dense layer, is a fundamental building block in neural networks.
/// It connects every input neuron to every output neuron with learnable weights. Each output neuron also has
/// a learnable bias term. The layer applies a linear transformation followed by an activation function to
/// produce its output. Fully connected layers are particularly useful for learning complex patterns and 
/// for classification tasks.
/// </para>
/// <para><b>For Beginners:</b> A fully connected layer connects every input to every output, like a complete web of connections.
/// 
/// Imagine you have inputs representing different features:
/// - Each feature (input) connects to every possible output
/// - Each connection has a strength (weight) that can be adjusted
/// - Each output also has a starting value (bias)
/// 
/// For example, in an image classification task:
/// - Inputs might be flattened features from convolutional layers
/// - Each output might represent a score for a different category
/// - The connections (weights) learn which features are important for each category
/// 
/// Fully connected layers are excellent at combining features to make final decisions.
/// They're often used toward the end of a neural network to interpret the features
/// extracted by earlier layers.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.Projection)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 4", TestConstructorArgs = "8, (AiDotNet.Interfaces.IActivationFunction<double>?)null")]
// ForwardTraced works in exactly two forms and says so: a rank-1 input is reshaped to [1, N] on the
// way in and back to rank 1 on the way out ("Preserve original rank: if input was 1D, output should
// be 1D"), and everything else goes through the matmul with the transposed weights,
// [batch, input] -> [batch, output]. One BatchOptional declaration covers both,
// which is exact rather than merely convenient here: the rank-1 case IS the batch axis being absent.
//
// Higher ranks are deliberately NOT declared. OnFirstForward accepts rank >= 1 and reads Shape[^1]
// as the feature size, so a rank-3 tensor does reach the matmul - but nothing in this layer's own
// shape code states what comes back out, and declaring a rank on a guess is the exact failure this
// contract exists to prevent.
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class FullyConnectedLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// HAND-WRITTEN because the output width is configuration, not input: it is the constructor's
    /// <c>outputSize</c>, which every constructor forwards to the base as the output shape and which
    /// OnFirstForward reads straight back as <c>int outputSize = OutputShape[0];</c> before allocating
    /// <c>_weights</c> as <c>[outputSize, inputSize]</c>. Reading it off <c>OutputShape</c> rather than
    /// restating a number keeps the relation true for whatever width the caller actually built.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        int outputSize = OutputShape.Length > 0 ? OutputShape[0] : -1;
        if (outputSize <= 0) return null;

        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(outputSize));

        return inputRank switch
        {
            1 => new[] { features },
            2 => new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                features,
            },
            _ => null,
        };
    }

    /// <summary>
    /// The weight matrix connecting input neurons to output neurons.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This matrix stores the learnable weights for the connections between input and output neurons.
    /// The shape is [outputSize, inputSize], where each element represents the strength of the connection
    /// between an input neuron and an output neuron.
    /// </para>
    /// <para><b>For Beginners:</b> These weights determine how strongly each input affects each output.
    /// 
    /// Think of weights like importance factors:
    /// - Positive weights mean "this input increases this output"
    /// - Negative weights mean "this input decreases this output"
    /// - Larger values (positive or negative) mean stronger influence
    /// - Values near zero mean weak influence
    /// 
    /// During training:
    /// - The network adjusts these weights to find the best relationships
    /// - Important connections get stronger weights
    /// - Unimportant connections get weights closer to zero
    /// 
    /// The matrix has one row per output neuron and one column per input neuron,
    /// so every input-output pair has exactly one weight value.
    /// </para>
    /// </remarks>
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _weights;

    /// <summary>
    /// The number of output neurons the constructor was given.
    /// </summary>
    /// <remarks>
    /// Backing store for the <c>[LayerState]</c> on <c>outputSize</c>, which the generated writer
    /// resolves through a member named after the parameter rather than off <c>OutputShape</c>.
    /// </remarks>
    private readonly int _outputSize;

    /// <summary>
    /// The bias values for each output neuron.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector stores the learnable bias terms for each output neuron. The biases are added
    /// to the weighted sum of inputs before applying the activation function.
    /// </para>
    /// <para><b>For Beginners:</b> Biases are like default or starting values for each output.
    /// 
    /// Biases serve several important purposes:
    /// - They allow outputs to be activated even when all inputs are zero
    /// - They act like an adjustable threshold for each neuron
    /// - They help the network learn more effectively
    /// 
    /// For example:
    /// - A neuron with a large negative bias is "reluctant" to activate
    /// - A neuron with a large positive bias "wants" to activate
    /// - During training, biases adjust to find the optimal activation threshold
    /// 
    /// Each output neuron has its own bias value that can be learned independently.
    /// </para>
    /// </remarks>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(UseBias))]

    private Tensor<T> _biases;

    /// <summary>What the caller asked for; <see cref="UseBias"/> is the resolved answer.</summary>
    private readonly BiasMode _biasMode;

    /// <summary>
    /// Whether this layer adds its own bias after the matrix product.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Gates <c>_biases</c> through <c>TrainableParameterAttribute.Condition</c>, as <see cref="DenseLayer{T}.UseBias"/>
    /// does. When false the bias is a zero-length placeholder and is absent from ParameterCount, GetParameters,
    /// gradients, checkpoints and clones alike: the layer computes <c>x W^T</c>, it does not carry a bias frozen at
    /// zero. This is PyTorch's <c>nn.Linear(bias=False)</c>.
    /// </para>
    /// <para>
    /// <c>BiasMode.Auto</c> resolves to true: a linear layer cannot see what consumes its output, and
    /// <c>nn.Linear</c> defaults to <c>bias=True</c>. <c>Unspecified</c> (a checkpoint written before this option)
    /// also reads as true.
    /// </para>
    /// </remarks>
    public bool UseBias => _biasMode != BiasMode.Never;

    /// <summary>The bias tensor for <paramref name="outputSize"/> outputs, or the zero-length placeholder.</summary>
    private Tensor<T> NewBiases(int outputSize) => new Tensor<T>([UseBias ? outputSize : 0]);

    /// <summary>
    /// Tracks whether the last forward pass input was rank-1, so backward can preserve rank.
    /// </summary>
    private bool _inputWas1D;

    /// <summary>
    /// The gradients for the weights, computed during backpropagation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This matrix stores the gradients of the loss with respect to each weight. These gradients are
    /// used to update the weights during training.
    /// </para>
    /// <para><b>For Beginners:</b> This stores information about how to adjust each weight value.
    /// 
    /// During training:
    /// - The network calculates how each weight contributed to errors
    /// - Gradients show both direction and amount to change each weight
    /// - Larger gradients mean bigger adjustments are needed
    /// 
    /// For example:
    /// - A positive gradient means "decrease this weight to reduce error"
    /// - A negative gradient means "increase this weight to reduce error"
    /// - The magnitude indicates how strongly the weight should change
    /// 
    /// These gradients are used in the UpdateParameters method to actually
    /// modify the weights.
    /// </para>
    /// </remarks>
    [Scratch]
    private Tensor<T>? _weightsGradient;

    /// <summary>
    /// The gradients for the biases, computed during backpropagation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector stores the gradients of the loss with respect to each bias. These gradients are
    /// used to update the biases during training.
    /// </para>
    /// <para><b>For Beginners:</b> This stores information about how to adjust each bias value.
    ///
    /// During training:
    /// - The network calculates how each bias contributed to errors
    /// - These gradients show how to adjust the "threshold" of each neuron
    /// - They work just like weight gradients, but for bias values
    ///
    /// For example:
    /// - If a neuron activates too easily, its bias gradient will be positive
    ///   (suggesting to decrease the bias)
    /// - If a neuron doesn't activate enough, its bias gradient will be negative
    ///   (suggesting to increase the bias)
    ///
    /// Each output neuron has its own bias gradient that guides its adjustment.
    /// </para>
    /// </remarks>
    [Scratch]
    private Tensor<T>? _biasesGradient;
    private int[] _gpuInputShape = [];

    /// <summary>
    /// Gets a value indicating whether this layer supports training.
    /// </summary>
    /// <value>
    /// Always <c>true</c> because fully connected layers have trainable parameters (weights and biases).
    /// </value>
    /// <remarks>
    /// <para>
    /// This property indicates that the fully connected layer supports training through backpropagation.
    /// The layer has trainable parameters (weights and biases) that are updated during the training process.
    /// </para>
    /// <para><b>For Beginners:</b> This property tells you that this layer can learn from data.
    /// 
    /// A value of true means:
    /// - The layer can adjust its weights and biases during training
    /// - It will improve its performance as it sees more data
    /// - It has parameters that are updated to make better predictions
    /// 
    /// Fully connected layers are primary learning components in neural networks,
    /// as they contain trainable parameters that adapt to recognize patterns in the data.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Initializes a new instance of the <see cref="FullyConnectedLayer{T}"/> class with a scalar activation function.
    /// </summary>
    /// <param name="inputSize">The number of input neurons.</param>
    /// <param name="outputSize">The number of output neurons.</param>
    /// <param name="activationFunction">The activation function to apply after the linear transformation. Null means none (identity), as in <see cref="DenseLayer{T}"/>; pass <c>new ReLUActivation&lt;T&gt;()</c> for a ReLU layer.</param>
    /// <param name="biasMode">Whether the layer carries an additive bias; <see cref="BiasMode.Never"/> makes it bias-free.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new fully connected layer with the specified input size, output size, and
    /// activation function. The weights are initialized with small random values using Xavier/Glorot initialization,
    /// and the biases are initialized to zero. The activation function operates on individual scalar values
    /// in the output tensor.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up the fully connected layer with the specific number of inputs and outputs you need.
    /// 
    /// When creating a fully connected layer, you need to specify:
    /// - Input size: How many values are coming into the layer
    /// - Output size: How many values you want the layer to produce
    /// - Activation function: How to introduce non-linearity (like ReLU or Sigmoid)
    /// 
    /// For example:
    /// ```csharp
    /// // Create a hidden layer with 784 inputs (e.g., from a 28×28 image), 
    /// // 128 outputs, and ReLU activation
    /// var hiddenLayer = new FullyConnectedLayer&lt;float>(128);
    /// 
    /// // Create an output layer with 128 inputs (from previous layer),
    /// // 10 outputs (e.g., for 10 classes), and Sigmoid activation
    /// var outputLayer = new FullyConnectedLayer&lt;float>(10, new SigmoidActivation&lt;float>());
    /// ```
    /// 
    /// The constructor automatically initializes weights with appropriate small random
    /// values that help training converge effectively.
    /// </para>
    /// </remarks>
    public FullyConnectedLayer(
        [LayerState] int outputSize,
        IActivationFunction<T>? activationFunction,
        [LayerState] BiasMode biasMode)
        : base(new[] { -1 }, new[] { outputSize }, activationFunction ?? new IdentityActivation<T>())
    {
        if (outputSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(outputSize));

        _outputSize = outputSize;
        _biasMode = biasMode;
        _weights = new Tensor<T>([0, 0]);
        _biases = NewBiases(outputSize);
    }

    /// <summary>Same as the overload taking a <see cref="BiasMode"/>, with <see cref="BiasMode.Auto"/> (a bias).</summary>
    /// <param name="outputSize">The number of output neurons.</param>
    /// <param name="activationFunction">Activation applied after the linear transform; null means identity.</param>
    public FullyConnectedLayer(int outputSize, IActivationFunction<T>? activationFunction)
        : this(outputSize, activationFunction, BiasMode.Auto)
    {
    }

    // The convenience overloads take no optional parameters: one overload set holding several members with optional
    // parameters breaks source compatibility as members are added (RS0026/RS0027), so each arity is spelled out.
    /// <summary>Same as the overload taking a <see cref="BiasMode"/>, with <see cref="BiasMode.Auto"/> (a bias).</summary>
    /// <param name="outputSize">The number of output neurons.</param>
    public FullyConnectedLayer(int outputSize)
        : this(outputSize, (IActivationFunction<T>?)null, BiasMode.Auto)
    {
    }

    /// <summary>Construction state: the 'inputSize' the layer was built with.</summary>
    private readonly int _inputSize;

    /// <summary>
    /// Eager constructor that allocates and initializes the weight/bias tensors
    /// immediately for a known input size — the PyTorch <c>nn.Linear(in_features,
    /// out_features)</c> convention. Use this when downstream consumers need
    /// shape-resolved state before the first forward (parameter-count
    /// introspection, LoRA wrapping, ONNX export). The other constructor stays
    /// lazy and resolves the input size from the first forward.
    /// </summary>
    /// <param name="inputSize">The number of input neurons. Must be positive.</param>
    /// <param name="outputSize">The number of output neurons. Must be positive.</param>
    /// <param name="activationFunction">Activation applied after the linear transform. Null means none (identity), as in <see cref="DenseLayer{T}"/>.</param>
    /// <param name="biasMode">Whether the layer carries an additive bias. <see cref="BiasMode.Never"/> gives the
    /// bias-free <c>nn.Linear(bias=False)</c>; the default keeps the bias.</param>
    public FullyConnectedLayer(
        int inputSize,
        int outputSize,
        IActivationFunction<T>? activationFunction,
        BiasMode biasMode)
        : base(new[] { inputSize }, new[] { outputSize }, activationFunction ?? new IdentityActivation<T>())
    {
        _inputSize = inputSize;
        if (inputSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(inputSize));
        if (outputSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(outputSize));

        _outputSize = outputSize;
        _biasMode = biasMode;
        _weights = new Tensor<T>([outputSize, inputSize]);
        _biases = NewBiases(outputSize);
        InitializeParameters();
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        if (UseBias) RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);
    }

    /// <summary>Same as the overload taking a <see cref="BiasMode"/>, with <see cref="BiasMode.Auto"/> (a bias).</summary>
    /// <param name="inputSize">The number of input neurons. Must be positive.</param>
    /// <param name="outputSize">The number of output neurons. Must be positive.</param>
    /// <param name="activationFunction">Activation applied after the linear transform; null means identity.</param>
    public FullyConnectedLayer(int inputSize, int outputSize, IActivationFunction<T>? activationFunction)
        : this(inputSize, outputSize, activationFunction, BiasMode.Auto)
    {
    }

    /// <summary>Same as the overload taking a <see cref="BiasMode"/>, with <see cref="BiasMode.Auto"/> (a bias).</summary>
    /// <param name="inputSize">The number of input neurons. Must be positive.</param>
    /// <param name="outputSize">The number of output neurons. Must be positive.</param>
    public FullyConnectedLayer(int inputSize, int outputSize)
        : this(inputSize, outputSize, (IActivationFunction<T>?)null, BiasMode.Auto)
    {
    }

    /// <summary>
    /// Resolves input feature size from input.Shape[^1] on first forward and allocates weights.
    /// </summary>
    protected override void OnFirstForward(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        if (rank < 1)
            throw new ArgumentException(
                $"FullyConnectedLayer requires rank>=1 input; got rank {rank}.", nameof(input));

        int inputSize = input.Shape[rank - 1];
        int outputSize = OutputShape[0];

        // A copy-on-write clone being built structure-only resolves its shapes without allocating: the source's
        // weights are shared into it next, so a fresh initialized set would only be replaced. Should a layer miss that
        // adoption, EnsureInitialized (run by the first real forward and every parameter-surface access) allocates
        // the weights then. Every other shape-only resolution allocates here as before, so parameter counts and
        // initialization order outside cloning are unchanged.
        if (!DefersWeightsForAdoption) AllocateWeightsIfMissing(inputSize, outputSize);

        ResolveShapes(new[] { inputSize }, new[] { outputSize });
    }

    /// <summary>
    /// Allocates the weights a shape-only resolution deferred, once the layer's sizes are known.
    /// </summary>
    protected override void EnsureInitialized()
    {
        if (DefersWeightsForAdoption || InputShape is not { Length: > 0 } inputShape || OutputShape is not { Length: > 0 })
            return;
        int inputSize = inputShape[inputShape.Length - 1];
        int outputSize = OutputShape[0];
        if (inputSize > 0 && outputSize > 0) AllocateWeightsIfMissing(inputSize, outputSize);
    }

    private bool DefersWeightsForAdoption => IsResolvingShapesOnly && Helpers.DeserializationHelper.IsBuildingStructureOnly;

    private void AllocateWeightsIfMissing(int inputSize, int outputSize)
    {
        // Idempotent allocation: skip re-allocation/re-init when correctly-shaped weights already
        // exist (installed by SetParameters/SetTrainableParameters on deserialize, or shared by a
        // copy-on-write clone) so a cloned model's first forward does not overwrite restored/shared
        // TRAINED weights with fresh random ones (#1221 Clone_AfterTraining). See Conv1DLayer.
        bool weightsAlreadyValid = _weights is { Rank: 2 } wt
            && wt.Shape[0] == outputSize && wt.Shape[1] == inputSize
            && _biases is { } b && b.Length == (UseBias ? outputSize : 0);
        if (weightsAlreadyValid) return;

        _weights = AllocateLazyWeight([outputSize, inputSize]);
        _biases = UseBias ? AllocateLazyWeight([outputSize]) : NewBiases(outputSize);
        InitializeParameters();
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        if (UseBias) RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);
    }

    /// <summary>
    /// Creates a layer with known input and output sizes and a vector activation function.
    /// </summary>
    /// <param name="inputSize">Number of inputs.</param>
    /// <param name="outputSize">Number of outputs.</param>
    /// <param name="vectorActivationFunction">
    /// Activation applied across the whole output vector rather than element by element.
    /// </param>
    /// <param name="biasMode">Whether the layer carries an additive bias; <see cref="BiasMode.Never"/> makes it bias-free.</param>
    /// <returns>A layer using the supplied vector activation.</returns>
    /// <remarks>
    /// A factory rather than a constructor overload, following the convention this class already
    /// documents for <c>DenseLayer</c>. An overload taking
    /// <c>IVectorActivationFunction&lt;T&gt;</c> alongside the existing
    /// <c>IActivationFunction&lt;T&gt;?</c> makes every <c>new FullyConnectedLayer&lt;T&gt;(a, b, null)</c>
    /// ambiguous, and the codebase has dozens of those.
    /// </remarks>
    public static FullyConnectedLayer<T> WithVectorActivation(
        int inputSize, int outputSize, IVectorActivationFunction<T> vectorActivationFunction, BiasMode biasMode)
    {
        if (vectorActivationFunction is null)
            throw new ArgumentNullException(nameof(vectorActivationFunction));

        return new FullyConnectedLayer<T>(vectorActivationFunction, inputSize, outputSize, biasMode);
    }

    /// <summary>Same as the overload taking a <see cref="BiasMode"/>, with <see cref="BiasMode.Auto"/> (a bias).</summary>
    /// <param name="inputSize">Number of inputs.</param>
    /// <param name="outputSize">Number of outputs.</param>
    /// <param name="vectorActivationFunction">Activation applied across the whole output vector.</param>
    /// <returns>A layer using the supplied vector activation.</returns>
    public static FullyConnectedLayer<T> WithVectorActivation(
        int inputSize, int outputSize, IVectorActivationFunction<T> vectorActivationFunction)
        => WithVectorActivation(inputSize, outputSize, vectorActivationFunction, BiasMode.Auto);

    /// <summary>
    /// Creates a layer with known input and output sizes and a vector activation function.
    /// </summary>
    /// <param name="vectorActivationFunction">Activation applied across the output vector.</param>
    /// <param name="inputSize">Number of inputs.</param>
    /// <param name="outputSize">Number of outputs.</param>
    /// <param name="biasMode">Whether the layer carries an additive bias; <see cref="BiasMode.Never"/> makes it bias-free.</param>
    /// <remarks>
    /// The activation comes FIRST so this cannot collide with
    /// <c>(int inputSize, int outputSize, IActivationFunction&lt;T&gt;?)</c>: with the vector type in
    /// third position every existing <c>new FullyConnectedLayer&lt;T&gt;(a, b, null)</c> becomes
    /// ambiguous, and the codebase has dozens of those. Public rather than private because
    /// LayerStateGenerator emits a clone factory for every constructor and cannot reach a
    /// private one; prefer <see cref="WithVectorActivation"/> at call sites, which reads in the
    /// conventional argument order.
    /// </remarks>
    public FullyConnectedLayer(
        IVectorActivationFunction<T> vectorActivationFunction,
        int inputSize,
        int outputSize,
        BiasMode biasMode)
        : base(new[] { inputSize }, new[] { outputSize }, vectorActivationFunction)
    {
        _inputSize = inputSize;
        if (inputSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(inputSize));
        if (outputSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(outputSize));

        _outputSize = outputSize;
        _biasMode = biasMode;
        _weights = new Tensor<T>([outputSize, inputSize]);
        _biases = NewBiases(outputSize);
        InitializeParameters();
        RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        if (UseBias) RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);
    }

    /// <summary>Same as the overload taking a <see cref="BiasMode"/>, with <see cref="BiasMode.Auto"/> (a bias).</summary>
    /// <param name="vectorActivationFunction">Activation applied across the output vector.</param>
    /// <param name="inputSize">Number of inputs.</param>
    /// <param name="outputSize">Number of outputs.</param>
    public FullyConnectedLayer(
        IVectorActivationFunction<T> vectorActivationFunction, int inputSize, int outputSize)
        : this(vectorActivationFunction, inputSize, outputSize, BiasMode.Auto)
    {
    }



    /// <summary>
    /// Initializes a new instance of the <see cref="FullyConnectedLayer{T}"/> class with a vector activation function.
    /// </summary>
    /// <param name="inputSize">The number of input neurons.</param>
    /// <param name="outputSize">The number of output neurons.</param>
    /// <param name="vectorActivationFunction">The vector activation function to apply after the linear transformation. Null means none (identity).</param>
    /// <param name="biasMode">Whether the layer carries an additive bias; <see cref="BiasMode.Never"/> makes it bias-free.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new fully connected layer with the specified input size, output size, and
    /// vector activation function. The weights are initialized with small random values using Xavier/Glorot initialization,
    /// and the biases are initialized to zero. Unlike the other constructor, this one accepts a vector activation
    /// function that operates on entire vectors rather than individual scalar values.
    /// </para>
    /// <para><b>For Beginners:</b> This is an alternative setup that uses a different kind of activation function.
    /// 
    /// This constructor is almost identical to the first one, but with one key difference:
    /// - Regular activation: processes each output value separately
    /// - Vector activation: processes the entire output vector together
    /// 
    /// Vector activation functions like Softmax are useful for:
    /// - Classification problems (choosing between multiple categories)
    /// - Problems where outputs need to sum to 1 (like probabilities)
    /// - Cases where output values should influence each other
    /// 
    /// For example:
    /// ```csharp
    /// // Create an output layer with Softmax activation for multi-class classification
    /// var outputLayer = new FullyConnectedLayer&lt;float>(10, new SoftmaxActivation&lt;float>());
    /// ```
    /// 
    /// Softmax makes sure that increasing one output decreases all others,
    /// which is perfect for classification tasks where outputs represent class probabilities.
    /// </para>
    /// </remarks>
    public FullyConnectedLayer(
        [LayerState] int outputSize,
        IVectorActivationFunction<T> vectorActivationFunction,
        [LayerState] BiasMode biasMode)
        : base(new[] { -1 }, new[] { outputSize }, vectorActivationFunction ?? new IdentityActivation<T>())
    {
        if (outputSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(outputSize));

        _outputSize = outputSize;
        _biasMode = biasMode;
        _weights = new Tensor<T>([0, 0]);
        _biases = NewBiases(outputSize);
    }

    /// <summary>Same as the overload taking a <see cref="BiasMode"/>, with <see cref="BiasMode.Auto"/> (a bias).</summary>
    /// <param name="outputSize">The number of output neurons.</param>
    /// <param name="vectorActivationFunction">The vector activation applied after the linear transformation.</param>
    public FullyConnectedLayer(int outputSize, IVectorActivationFunction<T> vectorActivationFunction)
        : this(outputSize, vectorActivationFunction, BiasMode.Auto)
    {
    }

    /// <inheritdoc />
    /// <remarks>
    /// Paired with <see cref="ParameterCount"/> and <see cref="GetParameters"/>, which both report
    /// nothing until the input width is known. Without this, a deferred layer said "I have no
    /// parameters" (count 0, empty vector) AND "nothing is pending" -- three surfaces agreeing on a
    /// statement that is false, since the layer certainly will have weights once it sees an input.
    /// Callers asking "does this model have learnable parameters?" got a flat no and had no way to
    /// tell it apart from a genuinely parameterless layer. Mirrors
    /// <see cref="ConvolutionalLayer{T}.HasUninitializedParameters"/> and PyTorch's
    /// <c>LazyModuleMixin.has_uninitialized_params()</c>.
    /// </remarks>
    public override bool HasUninitializedParameters => !IsShapeResolved;

    /// <summary>
    /// Initializes the weights and biases with appropriate values for effective training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method initializes the weights using Xavier/Glorot initialization, which helps with training
    /// convergence by setting initial values to a scale appropriate for the layer's dimensions.
    /// The biases are initialized to zero. This initialization strategy helps to prevent vanishing or
    /// exploding gradients at the start of training.
    /// </para>
    /// <para><b>For Beginners:</b> This sets up the initial values for the weights and biases before training.
    /// 
    /// For good training:
    /// - Weights need to start with small random values
    /// - These values are carefully scaled based on layer size
    /// - Too large or too small values can make training difficult
    /// 
    /// The method uses "Xavier initialization," which is a popular way to set
    /// initial weights that helps the network learn effectively:
    /// - It considers both input and output sizes
    /// - It scales the random values appropriately
    /// - It helps signals flow well through the network from the beginning
    /// 
    /// Biases are simply initialized to zero, as they'll adjust during training.
    /// </para>
    /// </remarks>
    private void InitializeParameters()
    {
        InitializeLayerWeights(_weights, _weights.Shape[0], _weights.Shape[1]);
        if (UseBias) InitializeLayerBiases(_biases);
    }

    /// <summary>
    /// Its forward writes no tensor into the layer (the tape holds what backward needs), so it keeps nothing between
    /// calls. Only this exact type has been checked: a derived layer may keep more, so it counts as keeping a result.
    /// </summary>
    protected internal override bool KeepsResultsBetweenCalls => GetType() != typeof(FullyConnectedLayer<T>);

    /// <summary>
    /// Performs the forward pass of the fully connected layer.
    /// </summary>
    /// <param name="input">The input tensor to process. Shape: [batchSize, inputSize].</param>
    /// <returns>The output tensor after the linear transformation and activation. Shape: [batchSize, outputSize].</returns>
    /// <remarks>
    /// <para>
    /// This method implements the forward pass of the fully connected layer. For each example in the batch,
    /// it performs a matrix multiplication between the input vector and the weight matrix, adds the bias vector,
    /// and applies the activation function to produce the final output. The input and output are cached for
    /// use during the backward pass.
    /// </para>
    /// <para><b>For Beginners:</b> This is where the layer processes input data to produce outputs.
    /// 
    /// The forward pass works in these steps for each example in the batch:
    /// 1. Extract the input vector for this example
    /// 2. Multiply the input vector by the weight matrix
    ///    - Each output neuron computes a weighted sum of all inputs
    /// 3. Add the bias vector to the result
    ///    - Each output gets its own bias value added
    /// 4. Apply the activation function
    ///    - This introduces non-linearity, helping the network learn complex patterns
    /// 5. Store the result in the output tensor
    /// 
    /// This process transforms the input data through the layer's learned parameters,
    /// producing output values that will either be passed to the next layer or
    /// used as the final network output.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);
        // Auto-reshape 1D input to [1, N] for matmul compatibility
        _inputWas1D = input.Shape.Length == 1;
        if (_inputWas1D)
        {
            input = Engine.Reshape(input, new[] { 1, input.Length });
        }

        // Compute output = input * weights^T + biases using Engine operations
        // input: [batchSize, inputSize]
        // weights: [outputSize, inputSize]

        // [batch, input] * weights^T -> [batch, output]. A rank-2 input takes the transposed-B matmul, which reads the
        // weights in their stored [output, input] layout: transposing them first materialised a weight-sized copy on
        // every forward. Higher ranks keep the explicit transpose and matmul.
        var linearOutput = input.Rank == 2
            ? Engine.TensorMatMulTransposed(input, _weights)
            : Engine.TensorMatMul(input, Engine.TensorTranspose(_weights));

        // Add biases (broadcast), unless the layer is bias-free
        var biasedOutput = UseBias
            ? Engine.TensorAdd(linearOutput, Engine.Reshape(_biases, new[] { 1, _biases.Shape[0] }))
            : linearOutput;

        var result = ApplyActivation(biasedOutput);

        // Preserve original rank: if input was 1D, output should be 1D
        if (_inputWas1D)
        {
            result = Engine.Reshape(result, new[] { result.Length });
        }

        return result;
    }

    /// <summary>
    /// Updates the weights and biases using the calculated gradients and the specified learning rate.
    /// </summary>
    /// <param name="learningRate">The learning rate to use for the parameter updates.</param>
    /// <exception cref="InvalidOperationException">Thrown when update is called before backward.</exception>
    /// <remarks>
    /// <para>
    /// This method updates the weights and biases based on the gradients calculated during the backward pass.
    /// The learning rate determines the size of the parameter updates. Smaller learning rates lead to more
    /// stable but slower training, while larger learning rates can lead to faster but potentially unstable training.
    /// </para>
    /// <para><b>For Beginners:</b> This method actually changes the weights and biases to improve future predictions.
    /// 
    /// After figuring out how each parameter should change:
    /// - Each weight and bias is adjusted in the direction that reduces errors
    /// - The learning rate controls how big these adjustments are
    /// 
    /// Think of it like adjusting a recipe after tasting:
    /// - Too salty? Reduce salt next time (adjust weights/biases)
    /// - But make small adjustments (learning rate), not drastic ones
    /// 
    /// For example, with a learning rate of 0.01:
    /// - A gradient of 0.5 would change the parameter by -0.005
    /// - A gradient of -2.0 would change the parameter by +0.02
    /// 
    /// The minus sign in the code is because we want to go in the opposite
    /// direction of the gradient to minimize error.
    /// </para>
    /// </remarks>
    public override void UpdateParameters(T learningRate)
    {
        if (_weightsGradient == null || (UseBias && _biasesGradient == null))
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");

        _weights = _weights.Subtract(_weightsGradient.Multiply(learningRate));
        if (UseBias && _biasesGradient is not null)
        {
            _biases = _biases.Subtract(_biasesGradient.Multiply(learningRate));
        }

        // Notify engine that parameters have changed (for GPU cache invalidation)
        Engine.InvalidatePersistentTensor(_weights);
        if (UseBias) Engine.InvalidatePersistentTensor(_biases);
    }

    /// <summary>
    /// Clears stored gradients for weights and biases.
    /// </summary>
    public override void ClearGradients()
    {
        if (_weightsGradient != null)
        {
            _weightsGradient.Fill(NumOps.Zero);
        }

        if (_biasesGradient != null)
        {
            _biasesGradient.Fill(NumOps.Zero);
        }

        base.ClearGradients();
    }

    /// <summary>
    /// Resets the internal state of the layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method resets the internal state of the layer by clearing all cached values from forward
    /// and backward passes. This is useful when starting to process a new batch of data.
    /// </para>
    /// <para><b>For Beginners:</b> This method clears the layer's memory to start fresh.
    /// 
    /// When resetting the state:
    /// - The saved input and output are cleared
    /// - The calculated gradients are cleared
    /// - The layer forgets previous calculations it performed
    /// 
    /// This is typically called:
    /// - Between training batches to free up memory
    /// - When switching from training to evaluation mode
    /// - When starting to process completely new data
    /// 
    /// It's like wiping a whiteboard clean before starting a new calculation.
    /// Note that this doesn't affect the learned weights and biases, just the
    /// temporary working data.
    /// </para>
    /// </remarks>
    public override void ResetState()
    {
        // Clear gradients from the backward pass
        _weightsGradient = null;
        _biasesGradient = null;
        _gpuInputShape = [];
    }

    /// <inheritdoc />
    public override Tensor<T>? GetWeights() => _weights;

    /// <inheritdoc />
    public override Tensor<T>? GetBiases() => UseBias ? _biases : null;

    /// <inheritdoc />
    internal override long EstimateStructuralParameterCount(int inputChannelsOrFeatures, out int outputChannelsOrFeatures)
    {
        long fIn = InputShape is { Length: > 0 } && InputShape[0] > 0 ? InputShape[0] : Math.Max(1, inputChannelsOrFeatures);
        int outDim = OutputShape is { Length: > 0 } && OutputShape[0] > 0 ? OutputShape[0] : 0;
        long fOut = Math.Max(0, outDim);
        outputChannelsOrFeatures = outDim > 0 ? outDim : inputChannelsOrFeatures;
        return fIn * fOut + (UseBias ? fOut : 0L);
    }

    /// <summary>
    /// Emits ONNX <c>Gemm</c> (<c>transB = 1</c>, because the weights are stored <c>[output, input]</c>) followed by
    /// the layer's activation.
    /// </summary>
    /// <param name="builder">Graph the layer writes its nodes into.</param>
    /// <param name="inputs">The <c>[batch, input]</c> tensor flowing into this layer.</param>
    /// <returns>The <c>[batch, output]</c> tensor after the activation.</returns>
    /// <exception cref="AiDotNet.Onnx.OnnxExportUnsupportedException">The activation has no ONNX mapping.</exception>
    internal override AiDotNet.Onnx.OnnxLayerOutputs? ConvertToOnnxCore(
        AiDotNet.Onnx.OnnxGraphBuilder builder,
        AiDotNet.Onnx.OnnxLayerInputs inputs)
    {
        if (_weights.Shape.Length != 2 || _weights.Shape[0] == 0 || _weights.Shape[1] == 0)
        {
            throw new InvalidOperationException(
                "Cannot export FullyConnectedLayer to ONNX before its weights are allocated; run a forward pass first.");
        }

        int outputSize = _weights.Shape[0];
        int inputSize = _weights.Shape[1];
        var weightsFlat = _weights.Contiguous().Cast<float>().ToVector().ToArray();
        var biasFlat = UseBias
            ? _biases.Contiguous().Cast<float>().ToVector().GetSubVector(0, outputSize).ToArray()
            : new float[outputSize];

        var weightsName = builder.AddFloatInitializer("fc_W", weightsFlat, new[] { outputSize, inputSize });
        var biasName = builder.AddFloatInitializer("fc_B", biasFlat, new[] { outputSize });

        var gemmOut = builder.NextTensorName("fc_out");
        var gemm = builder.AddOp("Gemm",
            inputs: new[] { inputs.Primary, weightsName, biasName },
            outputs: new[] { gemmOut });
        gemm.Attribute.Add(new AiDotNet.Onnx.Protobuf.AttributeProto
        {
            Name = "transB",
            Type = AiDotNet.Onnx.Protobuf.AttributeProto.Types.AttributeType.Int,
            I = 1,
        });
        builder.SetFeatureTensorShape(inputs.Primary, gemmOut, outputSize);

        var activated = AiDotNet.Onnx.OnnxLayerGraphExport.EmitActivation(
            builder, ActiveActivationForExport, gemmOut, "FullyConnectedLayer");
        return new AiDotNet.Onnx.OnnxLayerOutputs(activated);
    }
}
