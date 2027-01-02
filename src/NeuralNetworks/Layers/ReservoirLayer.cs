using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Represents a reservoir layer used in Echo State Networks (ESNs) for processing sequential data with fixed random weights.
/// </summary>
/// <remarks>
/// <para>
/// The ReservoirLayer implements the core component of an Echo State Network, a type of recurrent neural network
/// where the internal connections (reservoir weights) are randomly initialized and remain fixed during training.
/// This layer maintains a high-dimensional reservoir state that is updated based on the current input and the
/// previous state. The key characteristic of an ESN is that only the output layer is trained, while the reservoir
/// itself remains unchanged.
/// </para>
/// <para><b>For Beginners:</b> This layer works like a complex echo chamber for your data.
/// 
/// Think of the ReservoirLayer as a special room that creates rich echoes:
/// - When you speak a word into this room (input data), it creates complex echoes (reservoir state)
/// - These echoes depend both on what you just said and on the echoes of previous words
/// - The room's shape and materials (reservoir weights) determine how echoes form and persist
/// - Unlike other neural networks, the room's properties are fixed and don't change during training
/// 
/// For example, when processing a sentence word by word:
/// - Each word causes a unique pattern of echoes in the reservoir
/// - These echoes contain information about both the current word and previous words
/// - The patterns are rich enough that a simple output layer can be trained to extract useful information
/// 
/// This approach is powerful because:
/// - The random, fixed reservoir creates complex transformations of the input data
/// - Only the output layer needs to be trained, making learning faster and simpler
/// - It works especially well for time series prediction and certain sequence processing tasks
/// 
/// Echo State Networks are particularly effective when you need to model complex dynamical systems
/// with a simpler training process than traditional recurrent neural networks.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Recurrent)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(NormalizesInput = true, IsTrainable = false, IsStateful = true, ChangesShape = true, TestInputShape = "1, 4", TestConstructorArgs = "4, 16")]
// FEATURE-LAST. ForwardTraced flattens every leading axis into a step counter
// ("flatBatch *= input.Shape[d]" over d < rank-1), runs the reservoir update once per step, and then
// rebuilds the caller's shape with only the trailing axis replaced:
// "outputShape[d] = input.Shape[d]" for d < rank-1 and "outputShape[rank - 1] = _reservoirSize".
// So every axis but the last is carried through untouched at any rank.
//
// Batch is optional on the two-axis form because the rank-1 branch is real - "rank == 1 ? Reshape(input,
// [1, _inputSize])" and it returns [_reservoirSize] - and NOT on the three-axis form, because marking it
// there would make that declaration also accept rank 2 as [Time, Features], colliding with the
// [Batch, Features] the first one already claims at that rank.
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Each batch entry is a sequence of its own; a rank-2 input is one sequence of steps.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class ReservoirLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    internal override string? CompiledTrainingGraphBreakReason =>
        "ReservoirLayer carries mutable recurrent reservoir state across Forward calls.";

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// The trailing axis is <c>Fixed(_reservoirSize)</c>, straight off
    /// <c>outputShape[rank - 1] = _reservoirSize</c> in <c>ForwardTraced</c>. It is a constructor argument
    /// rather than anything read from the input - a reservoir's whole purpose is to project a narrow input
    /// into a much wider fixed state space, so the output width is deliberately independent of the input
    /// width, which the layer in fact pins to <c>_inputSize</c> and rejects otherwise.
    /// </para>
    /// <para>
    /// STATEFUL BUT NOT SHAPE-STATEFUL. <c>_reservoirState</c> carries across calls and makes the VALUES
    /// depend on call history; it has no effect on the shape, so the relation is still a pure function of
    /// the input shape.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (_reservoirSize <= 0) return null;

        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_reservoirSize));

        return inputRank switch
        {
            1 => new[] { features },
            2 => new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                features,
            },
            3 => new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                features,
            },
            _ => null,
        };
    }

    /// <summary>
    /// The size of the input vector at each time step.
    /// </summary>
    /// <remarks>
    /// This value determines how many features are in each input vector to the reservoir.
    /// It is set during initialization and cannot be changed afterward.
    /// </remarks>
    private readonly int _inputSize;

    /// <summary>
    /// The size of the reservoir, determining the dimensionality of the reservoir state.
    /// </summary>
    /// <remarks>
    /// This value determines how many neurons are in the reservoir. Larger reservoirs can model
    /// more complex dynamics but require more computation. It is set during initialization and
    /// cannot be changed afterward.
    /// </remarks>
    private readonly int _reservoirSize;

    /// <summary>
    /// The probability of connection between any two neurons in the reservoir.
    /// </summary>
    /// <remarks>
    /// This value controls the sparsity of the reservoir weight matrix. Lower values create a more
    /// sparse network, which is typically more computationally efficient and can help prevent
    /// overfitting. It is set during initialization and cannot be changed afterward.
    /// </remarks>
    private readonly double _connectionProbability;

    /// <summary>
    /// The spectral radius of the reservoir weight matrix, affecting the memory of the network.
    /// </summary>
    /// <remarks>
    /// This value determines the maximum absolute eigenvalue of the reservoir weight matrix.
    /// It affects how long information persists in the reservoir state. Values close to 1.0
    /// lead to longer memory, while smaller values cause the influence of inputs to fade faster.
    /// It is set during initialization and cannot be changed afterward.
    /// </remarks>
    private readonly double _spectralRadius;

    /// <summary>
    /// The scaling factor applied to input before it enters the reservoir.
    /// </summary>
    /// <remarks>
    /// This value controls how strongly the input affects the reservoir state. Higher values
    /// give more importance to the current input, while lower values prioritize the reservoir's
    /// internal dynamics. It is set during initialization and cannot be changed afterward.
    /// </remarks>
    private readonly double _inputScaling;

    /// <summary>
    /// The leaking rate determining how quickly the reservoir state updates.
    /// </summary>
    /// <remarks>
    /// This value controls how much the reservoir state is updated at each time step. Values
    /// close to 1.0 cause rapid updates, while smaller values create a smoother evolution of
    /// the reservoir state. It is set during initialization and cannot be changed afterward.
    /// </remarks>
    private readonly double _leakingRate;

    /// <summary>
    /// The weight tensor representing connections between neurons in the reservoir.
    /// </summary>
    /// <remarks>
    /// This tensor holds the fixed random weights of connections between reservoir neurons.
    /// Shape: [reservoirSize, reservoirSize].
    /// It is initialized randomly based on the connection probability and then scaled to
    /// achieve the desired spectral radius. These weights remain fixed during training.
    /// </remarks>
    // Echo State Network: the reservoir is randomly initialised and scaled to a target spectral radius, then held FIXED. Training only touches the readout, so this is persistent state, not a parameter.
    [Buffer]
    private Tensor<T> _reservoirWeights;

    /// <summary>
    /// The input weight tensor mapping inputs into the reservoir space.
    /// </summary>
    /// <remarks>
    /// Shape: [reservoirSize, inputSize]. These weights remain fixed during training.
    /// </remarks>
    // Fixed input projection, same ESN contract as the reservoir itself.
    [Buffer]
    private Tensor<T> _inputWeights;

    /// <summary>
    /// The current state of the reservoir, representing the activation of all neurons.
    /// </summary>
    /// <remarks>
    /// This tensor holds the current activation state of all neurons in the reservoir.
    /// Shape: [reservoirSize].
    /// It is updated during each forward pass based on the input and the previous state.
    /// The reservoir state is the output of this layer and contains the features that
    /// will be used by subsequent layers for prediction or classification.
    /// </remarks>
    // Per-sequence activation state, rebuilt on the next forward; nothing to save.
    [Scratch]
    [KeepsActivation("Stateful reservoir activation vector carried across sequential forward steps")]
    private Tensor<T> _reservoirState;

    /// <summary>
    /// Gets a value indicating whether this layer supports training.
    /// </summary>
    /// <value>
    /// Always <c>false</c> for ReservoirLayer, indicating that the layer cannot be trained through backpropagation.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property indicates that the ReservoirLayer does not support traditional training through backpropagation.
    /// In Echo State Networks, the reservoir weights are randomly initialized and remain fixed. Only the output layer
    /// (typically implemented as a separate layer after the reservoir) is trained using the reservoir states as input.
    /// </para>
    /// <para><b>For Beginners:</b> This property tells you that this layer's internal values don't change during training.
    /// 
    /// A value of false means:
    /// - The random connections inside the reservoir stay fixed
    /// - Error signals don't flow backward through this layer during training
    /// - No gradients are calculated for the reservoir weights
    /// 
    /// This is a key feature of Echo State Networks - the reservoir itself doesn't learn!
    /// Instead, only a readout layer (typically a simple linear layer placed after the reservoir)
    /// is trained to interpret the reservoir states. This makes training much faster and often
    /// more stable than training traditional recurrent neural networks.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => false;

    /// <summary>
    /// Initializes a new instance of the <see cref="ReservoirLayer{T}"/> class with specified dimensions and properties.
    /// </summary>
    /// <param name="inputSize">The size of the input to the layer at each time step.</param>
    /// <param name="reservoirSize">The size of the reservoir (number of neurons).</param>
    /// <param name="connectionProbability">The probability of connection between any two neurons in the reservoir. Defaults to 0.1.</param>
    /// <param name="spectralRadius">The spectral radius of the reservoir weight matrix, affecting the memory of the network. Defaults to 0.9.</param>
    /// <param name="inputScaling">The scaling factor applied to input before it enters the reservoir. Defaults to 1.0.</param>
    /// <param name="leakingRate">The leaking rate determining how quickly the reservoir state updates. Defaults to 1.0.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new ReservoirLayer with the specified dimensions and properties. The reservoir
    /// weights are initialized randomly based on the connection probability, and then scaled to achieve the desired
    /// spectral radius. The reservoir state is initialized to zero. These parameters control the dynamics of the
    /// reservoir and should be tuned based on the specific task.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new reservoir layer for your Echo State Network.
    /// 
    /// When you create this layer, you specify:
    /// - inputSize: How many features come into the layer at each time step
    /// - reservoirSize: How many neurons are in the reservoir (more neurons = more complex patterns)
    /// - connectionProbability: How dense the connections between neurons are (default: 10% chance of connection)
    /// - spectralRadius: How long information persists in the reservoir (default: 0.9, close to 1.0 = longer memory)
    /// - inputScaling: How strongly the input affects the reservoir (default: 1.0)
    /// - leakingRate: How quickly the reservoir state changes (default: 1.0, smaller = smoother changes)
    /// 
    /// These parameters control the "personality" of your reservoir:
    /// - A larger reservoir can capture more complex patterns but needs more computation
    /// - A higher connection probability makes a denser network, which might be more expressive but less efficient
    /// - A spectral radius close to 1.0 gives the network longer memory
    /// - Higher input scaling makes the network more responsive to new inputs
    /// - Lower leaking rates create smoother changes in the reservoir state
    /// 
    /// Tuning these parameters is more of an art than a science, and often requires experimentation
    /// for best results on a specific task.
    /// </para>
    /// </remarks>
    public ReservoirLayer(
        [LayerState] int inputSize,
        [LayerState] int reservoirSize,
        [LayerState] double connectionProbability = 0.1,
        [LayerState] double spectralRadius = 0.9,
        [LayerState] double inputScaling = 1.0,
        [LayerState] double leakingRate = 1.0,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base([inputSize], [reservoirSize], new TanhActivation<T>() as IActivationFunction<T>)
    {
        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;

        _inputSize = inputSize;
        _reservoirSize = reservoirSize;
        _connectionProbability = connectionProbability;
        _spectralRadius = spectralRadius;
        _inputScaling = inputScaling;
        _leakingRate = leakingRate;

        _reservoirWeights = new Tensor<T>([_reservoirSize, _reservoirSize]);
        _inputWeights = new Tensor<T>([_reservoirSize, _inputSize]);
        _reservoirState = new Tensor<T>([_reservoirSize]);

        InitializeReservoir();
    }

    /// <summary>
    /// Performs the forward pass of the reservoir layer.
    /// </summary>
    /// <param name="input">The input tensor to process. The last dimension must be inputSize; all leading dimensions are treated as sequential steps.</param>
    /// <returns>The output tensor with the same rank as input and last dimension reservoirSize.</returns>
    /// <exception cref="ArgumentException">Thrown when the input tensor has incorrect shape.</exception>
    /// <remarks>
    /// <para>
    /// This method implements the forward pass of the reservoir layer. It updates the reservoir state based on
    /// the current input and the previous state. The update follows the Echo State Network dynamics: the input
    /// is scaled, multiplied by the input weights, and added to the product of the reservoir weights and the
    /// previous state. The result is passed through an activation function and combined with the previous state
    /// according to the leaking rate.
    /// </para>
    /// <para><b>For Beginners:</b> This method processes your input data through the reservoir.
    /// 
    /// During the forward pass:
    /// 1. The layer scales your input by the input scaling factor
    /// 2. It combines this scaled input with the previous reservoir state through the reservoir weights
    /// 3. It applies an activation function (usually tanh) to introduce non-linearity
    /// 4. It updates the reservoir state by blending the old state with the new one based on the leaking rate
    /// 
    /// The formula is approximately:
    /// new_state = (1-leakingRate) * old_state + leakingRate * activation(input_scaling * input + reservoir_weights * old_state)
    /// 
    /// This process creates a rich representation of your input sequence in the high-dimensional reservoir state.
    /// The reservoir state is both the output of this layer and serves as memory for processing the next input.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Shape.Length < 1)
            throw new ArgumentException("Input must have at least one dimension.", nameof(input));

        int rank = input.Shape.Length;
        int inputDimension = input.Shape[^1];
        if (inputDimension != _inputSize)
            throw new ArgumentException($"Expected input feature size {_inputSize} but got {inputDimension}.", nameof(input));

        int flatBatch = 1;
        for (int d = 0; d < rank - 1; d++)
        {
            flatBatch *= input.Shape[d];
        }

        var input2D = rank == 1
            ? Engine.Reshape(input, [1, _inputSize])
            : Engine.Reshape(input, [flatBatch, _inputSize]);

        // EVERY STEP THROUGH THE ENGINE, ON PURPOSE. This body used to compute with NumOps scalar
        // loops -- element-by-element copies and hand-rolled matmuls over _inputWeights and
        // _reservoirWeights -- and finished by writing the state into the output with a raw
        // stateSpan.CopyTo. Only Engine operations are recorded on the autodiff tape, so the layer
        // was a tape DEAD END: nothing downstream connected to anything upstream.
        //
        // The symptom was a gradient that did not depend on the target at all.
        // LiquidStateMachineTests.TrainingStep_ShouldDependOnTheTarget mirrors the target about the
        // prediction, so the residual is exactly negated and the update must be ANTI-parallel. CI
        // reported cosine 1.000000 with a deficit of 2.22E-16 -- machine epsilon, meaning the two
        // gradient vectors were bitwise identical. A gradient that is bit-identical for opposite
        // errors never saw the loss.
        //
        // The recurrence still runs one step at a time, since each state depends on the last, but
        // each step is now tensor operations the tape can follow.
        T inputScale = NumOps.FromDouble(_inputScaling);
        var scaledInput = Engine.TensorMultiplyScalar(input2D, inputScale);
        var inputWeightsTransposed = Engine.TensorTranspose(_inputWeights);
        var reservoirWeightsTransposed = Engine.TensorTranspose(_reservoirWeights);

        // One matmul for every step's input contribution, rather than a scalar loop per step.
        var inputContributions = Engine.TensorMatMul(scaledInput, inputWeightsTransposed);

        T keepRate = NumOps.FromDouble(1 - _leakingRate);
        T leakRate = NumOps.FromDouble(_leakingRate);

        // The axis before the features is time and every axis before that indexes sequences of their own. The states of
        // all sequences advance together from the state the layer holds, so no sequence continues another one.
        int steps = rank == 1 ? 1 : input.Shape[rank - 2];
        int sequences = flatBatch / steps;
        inputContributions = Engine.Reshape(inputContributions, [sequences, steps, _reservoirSize]);
        var stateRow = Engine.Reshape(_reservoirState, [1, _reservoirSize]);
        if (sequences > 1) stateRow = Engine.TensorBroadcastTo(stateRow, [sequences, _reservoirSize]);

        var stepStates = new Tensor<T>[steps];
        for (int i = 0; i < steps; i++)
        {
            var inputContribution = Engine.TensorSliceAxis(inputContributions, 1, i);
            var weightedState = Engine.TensorMatMul(stateRow, reservoirWeightsTransposed);
            var reservoirInput = Engine.TensorAdd(weightedState, inputContribution);

            var activated = ApplyActivation(reservoirInput);
            var oldComponent = Engine.TensorMultiplyScalar(stateRow, keepRate);
            var newComponent = Engine.TensorMultiplyScalar(activated, leakRate);
            var nextState = Engine.TensorAdd(oldComponent, newComponent);

            stateRow = nextState;
            stepStates[i] = nextState;
        }

        // One sequence leaves its last state for the next call. Several leave none, for the layer holds one state. The
        // state is kept as a value: the next call runs under another gradient tape than the one that recorded this call.
        if (sequences == 1)
        {
            _reservoirState = Engine.StopGradient(Engine.Reshape(stateRow, [_reservoirSize]));
        }

        var outputs = Engine.TensorStack(stepStates, axis: 1);

        if (rank == 1)
        {
            return Engine.Reshape(outputs, [_reservoirSize]);
        }

        var outputShape = new int[rank];
        for (int d = 0; d < rank - 1; d++)
        {
            outputShape[d] = input.Shape[d];
        }
        outputShape[rank - 1] = _reservoirSize;

        return Engine.Reshape(outputs, outputShape);
    }

    /// <summary>
    /// Updates the parameters of the reservoir layer.
    /// </summary>
    /// <param name="learningRate">The learning rate to use for the parameter updates.</param>
    /// <exception cref="InvalidOperationException">Always thrown because parameter updates are not supported for ReservoirLayer.</exception>
    /// <remarks>
    /// <para>
    /// This method is not supported because Echo State Networks do not update the reservoir weights during training.
    /// In ESNs, only the output layer (typically a separate layer after the reservoir) is trained, while the
    /// reservoir weights remain fixed as initially set. Therefore, there is no need to update the reservoir parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This method throws an error because reservoir layers don't update their weights.
    ///
    /// In a standard neural network, this method would:
    /// - Update the weights based on the gradients calculated during backward pass
    /// - Adjust the network to better fit the training data
    ///
    /// But in Echo State Networks:
    /// - The reservoir weights are fixed and never change
    /// - No updates are applied to the weights after initialization
    /// - Only the output layer (after the reservoir) is trained
    ///
    /// If you try to call this method, you'll get an error. This is normal and expected
    /// because the core principle of Echo State Networks is that the reservoir itself
    /// remains unchanged during training.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Gets the total number of parameters (reservoir weights + input weights).
    /// </summary>
    /// <remarks>
    /// Although these parameters are fixed during training, the reservoir still has them.
    /// </remarks>
    // Both reservoir weights and input weights are serialized for Clone fidelity
    public override void UpdateParameters(T learningRate)
    {
        // In ESN, we don't update the reservoir weights
        throw new InvalidOperationException("Parameter update is not supported for ReservoirLayer in Echo State Networks as reservoir weights are typically fixed.");
    }

    /// <summary>
    /// Gets the current state of the reservoir.
    /// </summary>
    /// <returns>A vector representing the current activation of all neurons in the reservoir.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the current reservoir state, which represents the activation of all neurons in the
    /// reservoir after processing the input sequence up to the current time step. This state contains the features
    /// that are typically used by a readout layer to make predictions in an Echo State Network.
    /// </para>
    /// <para><b>For Beginners:</b> This method lets you access the current "echo pattern" in the reservoir.
    /// 
    /// The reservoir state:
    /// - Represents the collective activation of all neurons in the reservoir
    /// - Contains information about both the current input and the history of past inputs
    /// - Is what makes Echo State Networks powerful for sequence processing
    /// 
    /// You might use this method to:
    /// - Collect reservoir states for different inputs to train a readout layer
    /// - Visualize or analyze the dynamics of the reservoir
    /// - Debug how your network responds to different inputs
    /// 
    /// Think of it like taking a snapshot of all the complex echoes in the room at a specific moment.
    /// These echoes contain rich information that can be decoded by a trained readout layer.
    /// </para>
    /// </remarks>
    public Vector<T> GetState()
    {
        return new Vector<T>(_reservoirState.ToArray());
    }

    /// <summary>
    /// Resets the internal state of the reservoir layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method resets the reservoir state to all zeros. This is useful when starting to process a new
    /// sequence or when you want to clear the memory of the network. In Echo State Networks, the reservoir
    /// state serves as memory that accumulates information about the input sequence, so resetting it effectively
    /// erases this memory.
    /// </para>
    /// <para><b>For Beginners:</b> This method clears the reservoir's memory to start fresh.
    /// 
    /// When resetting the state:
    /// - All neuron activations in the reservoir are set to zero
    /// - The layer forgets any information from previous inputs
    /// - The next input will be processed without any influence from the past
    /// 
    /// This is important for:
    /// - Processing a new, unrelated sequence of data
    /// - Preventing information from one sequence affecting another
    /// - Testing how the network performs with a clean slate
    /// 
    /// Think of it like silencing all the echoes in the room before you speak a new word.
    /// This ensures that what you hear is only the echo of the current input, not a mix
    /// with previous echoes.
    /// </para>
    /// </remarks>
    public override void ResetState()
    {
        // REBIND, do not Fill. The forward pass hands its per-step state out as the layer's output,
        // and those tensors share storage with _reservoirState so the autodiff tape can follow the
        // recurrence. Zeroing in place therefore reached THROUGH the output a caller was already
        // holding: Forward, ResetState, Forward returned 0 for the first output and a real value
        // for the second, and the layer looked non-deterministic when it was not.
        //
        // Assigning a fresh zero tensor resets the layer exactly as before and leaves every tensor
        // already handed out alone. The previous implementation was safe only because it copied the
        // state into the output with a raw span copy, which is what severed the tape.
        _reservoirState = new Tensor<T>([_reservoirSize]);
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var meta = base.GetMetadata();
        meta["ConnectionProbability"] = _connectionProbability.ToString("R");
        meta["SpectralRadius"] = _spectralRadius.ToString("R");
        meta["InputScaling"] = _inputScaling.ToString("R");
        meta["LeakingRate"] = _leakingRate.ToString("R");
        return meta;
    }

    /// <summary>
    /// Initializes the reservoir weights and state with proper scaling.
    /// </summary>
    /// <remarks>
    /// This private method initializes the reservoir weights randomly based on the connection probability,
    /// then scales them to achieve the desired spectral radius. The spectral radius is a key hyperparameter
    /// that affects the memory and stability of the reservoir. The method also initializes the reservoir
    /// state to zeros. This initialization is performed once during the construction of the layer.
    /// </remarks>
    private void InitializeReservoir()
    {
        // Weights outlive any caller's TensorArena, which would reissue an engine result's buffer after Reset/Dispose.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        // Honor the deterministic seed assigned by LayerInitializationSeedScope before this
        // derived constructor runs. Falling back to the shared RNG is intentional only for an
        // unseeded production model. Using Random directly here made an explicitly seeded
        // reservoir depend on every unrelated draw made earlier on the same worker thread, so
        // identical test inputs could take different optimization trajectories in the full shard
        // and in a clean targeted retry.
        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : Random;

        // Initialize reservoir weights with sparse random connections
        for (int i = 0; i < _reservoirSize; i++)
        {
            for (int j = 0; j < _reservoirSize; j++)
            {
                if (random.NextDouble() < _connectionProbability)
                {
                    _reservoirWeights[i, j] = NumOps.FromDouble(random.NextDouble() - 0.5);
                }
                else
                {
                    _reservoirWeights[i, j] = NumOps.Zero;
                }
            }
        }

        // Initialize input weights so inputs influence reservoir state
        for (int i = 0; i < _reservoirSize; i++)
        {
            for (int j = 0; j < _inputSize; j++)
            {
                _inputWeights[i, j] = NumOps.FromDouble(random.NextDouble() - 0.5);
            }
        }

        // Scale the reservoir weights to achieve the desired spectral radius
        // A SPARSE RESERVOIR CAN COME OUT ALL ZERO, and then there is nothing to scale. With a low
        // connection probability and a small reservoir -- which is exactly what the generated layer
        // fixtures build -- every draw can miss, the largest eigenvalue is 0, and dividing the
        // target spectral radius by it produced an infinite scale factor. The weights became
        // infinite and the first forward returned NaN, which surfaced as
        // ReservoirLayerTests.Serialize_Deserialize_ShouldPreserveBehavior reporting
        // "original=NaN, deserialized=NaN" -- NaN on BOTH sides, so the round trip was faithfully
        // preserving a value the layer had already broken.
        //
        T maxEigenvalue = ComputeMaxEigenvalue(_reservoirWeights);
        double maxEigenvalueAsDouble = NumOps.ToDouble(maxEigenvalue);
        if (maxEigenvalueAsDouble != 0.0 && !double.IsNaN(maxEigenvalueAsDouble)
            && !double.IsInfinity(maxEigenvalueAsDouble))
        {
            T scaleFactor = NumOps.FromDouble(_spectralRadius / maxEigenvalueAsDouble);
            _reservoirWeights = ArenaOwnership.Owned(Engine.TensorMultiplyScalar(_reservoirWeights, scaleFactor));
        }

        // Initialize reservoir state to zeros
        _reservoirState.Fill(NumOps.Zero);
    }

    /// <summary>
    /// Computes the spectral radius (largest eigenvalue modulus) of a square matrix.
    /// </summary>
    /// <param name="matrix">The matrix whose spectral radius is computed.</param>
    /// <returns>The maximum absolute (complex) eigenvalue of the matrix.</returns>
    /// <remarks>
    /// The reservoir weights are scaled by this value to reach the desired spectral radius, which
    /// affects the memory and stability of the reservoir.
    /// </remarks>
    internal T ComputeMaxEigenvalue(Tensor<T> matrix) => NumOps.FromDouble(SpectralRadius(Engine, matrix.Cast<double>()));

    /// <summary>
    /// The spectral radius max_i |lambda_i| of a square matrix, complex eigenvalues included; 0 for an all-zero or
    /// non-finite matrix. Shared by every reservoir model (this layer and <see cref="EchoStateNetwork{T}"/>), so each
    /// scales its reservoir to the exact configured radius.
    /// </summary>
    internal static double SpectralRadius(IEngine engine, Tensor<double> wide)
    {
        // Spectral radius = max_i |lambda_i| over the eigenvalues of the (non-symmetric) reservoir matrix,
        // which are complex in general (Jaeger 2001, "The echo state approach"; numpy.linalg.eigvals).
        // A Rayleigh-quotient power iteration only sees real dominant eigenvalues: for a dominant complex
        // pair it oscillates and returns a meaningless estimate (exactly 0 for a scaled rotation).
        double scale = engine.TensorMaxValue(engine.TensorAbs(wide));
        // An all-zero (or non-finite) matrix has no usable spectral radius; avoids an exact float equality.
        if (!(scale > 0) || double.IsInfinity(scale)) return 0.0;
        int n = wide.Shape[0];
        var normalized = new double[n * n];
        wide.Data.Span.Slice(0, n * n).CopyTo(normalized);
        for (int i = 0; i < normalized.Length; i++) normalized[i] /= scale;

        // Eigenvalues only, in place: about 10 n^3 flops over one n x n buffer. LinalgDispatch.Eig (AiDotNet.Tensors
        // Linalg.Eig) allocates O(n^3) - 98 MB for the default 100-neuron reservoir, 774 MB for 200 - and took
        // ~170 ms, which made LiquidStateMachine construction 4.7x slower in the census. It remains the fallback if
        // the QR iteration does not converge.
        double radius = SpectralRadiusInPlace(normalized, n);
        if (double.IsNaN(radius))
        {
            var eigenvalues = LinalgDispatch<double>.Eig(
                engine.TensorDivide(wide, Tensor<double>.CreateDefault(wide.Shape.ToArray(), scale))).Values;
            radius = engine.TensorMaxValue(engine.TensorSqrt(
                engine.ReduceSum(engine.TensorMultiply(eigenvalues, eigenvalues), [1], keepDims: false)));
        }

        return radius * scale;
    }

    /// <summary>
    /// LAPACK DLAHQR's deflation test for the subdiagonal entry a[l, l-1] of the active block ending at row
    /// <paramref name="nn"/>: true when it can be set to zero without changing the eigenvalues beyond rounding.
    /// </summary>
    private static bool IsNegligibleSubdiagonal(double[] a, int n, int l, int nn, double ulp, double smallNum)
    {
        double sub = Math.Abs(a[l * n + l - 1]);
        if (sub <= smallNum) return true;
        double tst = Math.Abs(a[(l - 1) * n + l - 1]) + Math.Abs(a[l * n + l]);
        if (tst == 0)
        {
            if (l - 2 >= 0) tst += Math.Abs(a[(l - 1) * n + l - 2]);
            if (l + 1 <= nn) tst += Math.Abs(a[(l + 1) * n + l]);
        }

        if (sub > ulp * tst) return false;

        // Ahues and Tisseur: the coupling a[l-1, l] * a[l, l-1] must be negligible as well.
        double super = Math.Abs(a[(l - 1) * n + l]);
        double ab = Math.Max(sub, super), ba = Math.Min(sub, super);
        double diagL = Math.Abs(a[l * n + l]);
        double diagGap = Math.Abs(a[(l - 1) * n + l - 1] - a[l * n + l]);
        double aa = Math.Max(diagL, diagGap), bb = Math.Min(diagL, diagGap);
        double s = aa + ab;
        return ba * (ab / s) <= Math.Max(smallNum, ulp * (bb * (aa / s)));
    }

    /// <summary>
    /// The larger eigenvalue modulus of the 2 x 2 block [[a, b], [c, d]] plus <paramref name="shift"/> times the
    /// identity. The block is scaled to unit size before any products are formed, so tiny entries cannot underflow.
    /// </summary>
    private static double BlockSpectralRadius(double a, double b, double c, double d, double shift)
    {
        double scale = Math.Max(Math.Max(Math.Abs(a), Math.Abs(b)), Math.Max(Math.Abs(c), Math.Abs(d)));
        if (scale == 0) return Math.Abs(shift);
        a /= scale;
        b /= scale;
        c /= scale;
        d /= scale;
        double w = b * c;
        double p = 0.5 * (a - d);
        double q = p * p + w;
        double z = Math.Sqrt(Math.Abs(q));
        if (q >= 0)
        {
            z = p + (p >= 0 ? z : -z);
            double radius = Math.Abs(scale * (d + z) + shift);
            if (z != 0) radius = Math.Max(radius, Math.Abs(scale * (d - w / z) + shift));
            return radius;
        }

        return Hypot(scale * (d + p) + shift, scale * z);
    }

    private static double Hypot(double x, double y)
    {
        x = Math.Abs(x);
        y = Math.Abs(y);
        double m = Math.Max(x, y);
        if (m == 0 || double.IsInfinity(m)) return m;
        double rx = x / m, ry = y / m;
        return m * Math.Sqrt(rx * rx + ry * ry);
    }

    /// <summary>
    /// The largest eigenvalue modulus of the row-major <paramref name="n"/> x <paramref name="n"/> matrix
    /// <paramref name="a"/>, which is overwritten; NaN if the QR iteration does not converge.
    /// </summary>
    /// <remarks>
    /// Balancing, reduction to upper Hessenberg form by stabilized elementary similarity transforms, and the
    /// Francis double-shift QR iteration (the EISPACK balanc/elmhes/hqr sequence, as in Press et al., Numerical
    /// Recipes, 3rd ed., section 11.6). Complex conjugate pairs are resolved as 2 x 2 blocks, so a dominant complex
    /// pair is measured exactly, unlike a power iteration.
    /// </remarks>
    internal static double SpectralRadiusInPlace(double[] a, int n)
    {
        if (n == 0) return 0;
        const double radix = 2.0;
        const double eps = 2.220446049250313e-16;

        // Balance: scale rows and columns by powers of two so their norms match, which bounds the rounding error.
        for (bool done = false; !done;)
        {
            done = true;
            for (int i = 0; i < n; i++)
            {
                double r = 0, c = 0;
                for (int j = 0; j < n; j++)
                {
                    if (j == i) continue;
                    c += Math.Abs(a[j * n + i]);
                    r += Math.Abs(a[i * n + j]);
                }

                if (c == 0 || r == 0) continue;
                double g = r / radix, f = 1, total = c + r;
                while (c < g) { f *= radix; c *= radix * radix; }
                g = r * radix;
                while (c > g) { f /= radix; c /= radix * radix; }
                if ((c + r) / f < 0.95 * total)
                {
                    done = false;
                    g = 1 / f;
                    // The row and column factors cancel on the diagonal, so it is left untouched: scaling it down
                    // first could flush a tiny diagonal entry to zero, and the column scaling cannot restore it.
                    for (int j = 0; j < n; j++) if (j != i) a[i * n + j] *= g;
                    for (int j = 0; j < n; j++) if (j != i) a[j * n + i] *= f;
                }
            }
        }

        // Reduce to upper Hessenberg form with partial pivoting.
        for (int m = 1; m < n - 1; m++)
        {
            double x = 0;
            int pivot = m;
            for (int j = m; j < n; j++)
            {
                if (Math.Abs(a[j * n + m - 1]) > Math.Abs(x)) { x = a[j * n + m - 1]; pivot = j; }
            }

            if (pivot != m)
            {
                for (int j = m - 1; j < n; j++) (a[pivot * n + j], a[m * n + j]) = (a[m * n + j], a[pivot * n + j]);
                for (int j = 0; j < n; j++) (a[j * n + pivot], a[j * n + m]) = (a[j * n + m], a[j * n + pivot]);
            }

            if (x == 0) continue;
            for (int i = m + 1; i < n; i++)
            {
                double y = a[i * n + m - 1];
                if (y == 0) continue;
                y /= x;
                a[i * n + m - 1] = 0;
                for (int j = m; j < n; j++) a[i * n + j] -= y * a[m * n + j];
                for (int j = 0; j < n; j++) a[j * n + m] += y * a[j * n + i];
            }
        }

        // Francis double-shift QR on the Hessenberg matrix, deflating one real eigenvalue or one 2 x 2 block at a time.
        // Splits use LAPACK DLAHQR's local test (neighbouring entries plus the Ahues-Tisseur coupling check) rather
        // than a whole-matrix norm, which still includes already-deflated blocks and could split a live pair.
        const double safeMin = 2.2250738585072014e-308;
        double smallNum = safeMin * (n / eps);

        double radius = 0, shift = 0, p = 0, q = 0, rr = 0, z = 0;
        int nn = n - 1;
        while (nn >= 0)
        {
            int its = 0, l;
            do
            {
                for (l = nn; l > 0; l--)
                {
                    if (IsNegligibleSubdiagonal(a, n, l, nn, eps, smallNum))
                    {
                        a[l * n + l - 1] = 0;
                        break;
                    }
                }

                double x = a[nn * n + nn];
                if (l == nn)
                {
                    radius = Math.Max(radius, Math.Abs(x + shift));
                    nn--;
                    continue;
                }

                double y = a[(nn - 1) * n + nn - 1];
                if (l == nn - 1)
                {
                    radius = Math.Max(radius, BlockSpectralRadius(
                        y, a[(nn - 1) * n + nn], a[nn * n + nn - 1], x, shift));
                    nn -= 2;
                    continue;
                }

                double w = a[nn * n + nn - 1] * a[(nn - 1) * n + nn];

                if (its == 60) return double.NaN;
                if (its == 10 || its == 20 || its == 40)
                {
                    // Exceptional shift, to break a cycle.
                    shift += x;
                    for (int i = 0; i <= nn; i++) a[i * n + i] -= x;
                    double sum = Math.Abs(a[nn * n + nn - 1]) + Math.Abs(a[(nn - 1) * n + nn - 2]);
                    y = x = 0.75 * sum;
                    w = -0.4375 * sum * sum;
                }

                ++its;
                int mm;
                for (mm = nn - 2; mm >= l; mm--)
                {
                    z = a[mm * n + mm];
                    rr = x - z;
                    double s2 = y - z;
                    p = (rr * s2 - w) / a[(mm + 1) * n + mm] + a[mm * n + mm + 1];
                    q = a[(mm + 1) * n + mm + 1] - z - rr - s2;
                    rr = a[(mm + 2) * n + mm + 1];
                    s2 = Math.Abs(p) + Math.Abs(q) + Math.Abs(rr);
                    p /= s2;
                    q /= s2;
                    rr /= s2;
                    if (mm == l) break;
                    double u = Math.Abs(a[mm * n + mm - 1]) * (Math.Abs(q) + Math.Abs(rr));
                    double v = Math.Abs(p)
                        * (Math.Abs(a[(mm - 1) * n + mm - 1]) + Math.Abs(z) + Math.Abs(a[(mm + 1) * n + mm + 1]));
                    if (u <= eps * v) break;
                }

                for (int i = mm; i < nn - 1; i++)
                {
                    a[(i + 2) * n + i] = 0;
                    if (i != mm) a[(i + 2) * n + i - 1] = 0;
                }

                for (int k = mm; k < nn; k++)
                {
                    if (k != mm)
                    {
                        p = a[k * n + k - 1];
                        q = a[(k + 1) * n + k - 1];
                        rr = k + 1 != nn ? a[(k + 2) * n + k - 1] : 0;
                        x = Math.Abs(p) + Math.Abs(q) + Math.Abs(rr);
                        if (x != 0)
                        {
                            p /= x;
                            q /= x;
                            rr /= x;
                        }
                    }

                    double norm = Math.Sqrt(p * p + q * q + rr * rr);
                    double s = p >= 0 ? norm : -norm;
                    if (s == 0) continue;
                    if (k == mm)
                    {
                        if (l != mm) a[k * n + k - 1] = -a[k * n + k - 1];
                    }
                    else
                    {
                        a[k * n + k - 1] = -s * x;
                    }

                    p += s;
                    x = p / s;
                    y = q / s;
                    z = rr / s;
                    q /= p;
                    rr /= p;
                    for (int j = k; j <= nn; j++)
                    {
                        p = a[k * n + j] + q * a[(k + 1) * n + j];
                        if (k + 1 != nn)
                        {
                            p += rr * a[(k + 2) * n + j];
                            a[(k + 2) * n + j] -= p * z;
                        }

                        a[(k + 1) * n + j] -= p * y;
                        a[k * n + j] -= p * x;
                    }

                    int last = Math.Min(nn, k + 3);
                    for (int i = l; i <= last; i++)
                    {
                        p = x * a[i * n + k] + y * a[i * n + k + 1];
                        if (k + 1 != nn)
                        {
                            p += z * a[i * n + k + 2];
                            a[i * n + k + 2] -= p * rr;
                        }

                        a[i * n + k + 1] -= p * q;
                        a[i * n + k] -= p;
                    }
                }
            }
            while (l + 1 < nn);
        }

        return radius;
    }

}
