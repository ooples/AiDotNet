#pragma warning disable CS0649, CS0414, CS0169
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Memory;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Represents a Gated Recurrent Unit (GRU) layer for processing sequential data.
/// </summary>
/// <remarks>
/// <para>
/// The GRU (Gated Recurrent Unit) layer is a type of recurrent neural network layer that is designed to
/// capture dependencies over time in sequential data. It addresses the vanishing gradient problem that
/// standard recurrent neural networks face when dealing with long sequences. The GRU uses update and reset
/// gates to control the flow of information, allowing the network to retain relevant information over
/// many time steps while forgetting irrelevant details.
/// </para>
/// <para><b>For Beginners:</b> This layer helps neural networks understand sequences of data, like sentences or time series.
/// 
/// Think of the GRU as having a "memory" that helps it understand context:
/// - When reading a sentence, it remembers important words from earlier
/// - When analyzing stock prices, it remembers relevant trends from previous days
/// - It uses special "gates" to decide what information to keep or forget
/// 
/// For example, in the sentence "The clouds were dark and it started to ___", 
/// the GRU would recognize the context and predict "rain" because it remembers
/// the earlier words about dark clouds.
/// 
/// GRUs are simpler versions of LSTMs (Long Short-Term Memory) but often perform similarly well
/// while being more efficient to train.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Recurrent)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerTask(LayerTask.TemporalProcessing)]
[LayerProperty(IsTrainable = true, IsStateful = true, HasTrainingMode = true, ChangesShape = true, Cost = ComputeCost.High, TestInputShape = "1, 4", TestConstructorArgs = "8, false, (AiDotNet.Interfaces.IActivationFunction<double>?)null")]
// The accepted forms are the two the forward names: rank 3 "[batchSize, sequenceLength, inputSize]" and
// rank 2 "[sequenceLength, inputSize] -> add batch dim". Rank 1 and rank > 3 are handled too but pad,
// truncate or flatten leading axes into an anonymous batch, so nothing there can be named honestly.
//
// THE OUTPUT RANK DEPENDS ON returnSequences, which is why there are three output declarations rather
// than one. That is not redundancy - a GRU that returns only its final state genuinely emits one fewer
// axis than one returning the whole sequence, and OutputAxesFor picks between them from the field.
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Output,
    Note = "Unbatched final state: rank-2 input with returnSequences = false.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output,
    Note = "Batched final state: rank-3 input with returnSequences = false.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output,
    Note = "Full hidden-state sequence: returnSequences = true.")]
[AutoParameters]
public partial class GRULayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc/>
    /// <remarks>This layer stores its rank-2 weights as <c>[out, in]</c>, so the output channels are axis 0.</remarks>
    internal override int OutputChannelAxis(Tensor<T> parameter) => parameter.Shape.Length >= 2 ? 0 : -1;

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// HAND-WRITTEN because the RANK of the output, not merely a size, depends on configuration. Every
    /// case below is read off the end of ForwardTraced:
    /// </para>
    /// <list type="bullet">
    /// <item>returnSequences — <c>Engine.Reshape(..., [batchSize, sequenceLength, _hiddenSize])</c>.</item>
    /// <item>otherwise — <c>output = currentHiddenState</c>, which is <c>[batchSize, _hiddenSize]</c>.</item>
    /// <item>rank-2 input, no sequences — <c>Engine.Reshape(output, [_hiddenSize])</c>, dropping the batch
    /// axis the layer itself added.</item>
    /// </list>
    /// <para>
    /// The one asymmetry is what the code does rather than a rounding of it: a rank-2 input WITH
    /// returnSequences comes back at rank THREE, because the entry path sets <c>batchSize = 1</c> and the
    /// restore branch fires only for <c>_originalInputShape.Length &gt; 3</c> or for the no-sequences
    /// rank-2 case. Hence <c>Fixed(1)</c> on that batch axis — a real axis of extent one that this layer
    /// manufactures, not the caller's batch carried through.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (_hiddenSize <= 0) return null;

        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_hiddenSize));
        var batch = new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch));
        var time = new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time));

        return inputRank switch
        {
            2 => _returnSequences
                ? new[]
                {
                    new OutputAxisContract(TensorAxis.Batch, AxisRelation.Fixed(1)),
                    time,
                    features,
                }
                : new[] { features },
            3 => _returnSequences
                ? new[] { batch, time, features }
                : new[] { batch, features },
            _ => null,
        };
    }

    /// <summary>
    /// The weight tensors for the update gate (z), reset gate (r), and candidate hidden state (h).
    /// </summary>
    /// <remarks>
    /// <para>
    /// These weight tensors transform the input at each time step:
    /// - _Wz: Weights for the update gate that determines how much of the previous hidden state to keep
    /// - _Wr: Weights for the reset gate that determines how much of the previous hidden state to reset
    /// - _Wh: Weights for the candidate hidden state that contains new information
    /// </para>
    /// <para><b>For Beginners:</b> These weights transform your input data into useful information.
    ///
    /// Think of these weight tensors as "filters" that extract different types of information:
    /// - _Wz helps decide how much old information to keep
    /// - _Wr helps decide how much old information to reset or forget
    /// - _Wh helps create new information based on the current input
    ///
    /// During training, these weights are adjusted to better recognize important patterns in your data.
    /// </para>
    /// </remarks>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_hiddenSize, _inputSize")]
    private Tensor<T> _Wz, _Wr, _Wh;

    /// <summary>
    /// The weight tensors that transform the previous hidden state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These weight tensors process the previous hidden state:
    /// - _Uz: Weights that transform the previous hidden state for the update gate
    /// - _Ur: Weights that transform the previous hidden state for the reset gate
    /// - _Uh: Weights that transform the previous hidden state for the candidate hidden state
    /// </para>
    /// <para><b>For Beginners:</b> These weights process the "memory" from previous time steps.
    ///
    /// These tensors help the GRU work with information from earlier in the sequence:
    /// - _Uz helps decide which parts of the memory to keep
    /// - _Ur helps decide which parts of the memory to reset
    /// - _Uh helps combine memory with new information
    ///
    /// For example, when reading text, these weights help the network remember important context
    /// from words that appeared earlier in the sentence.
    /// </para>
    /// </remarks>
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_hiddenSize, _hiddenSize")]
    private Tensor<T> _Uz, _Ur, _Uh;

    /// <summary>
    /// The bias tensors for the update gate (z), reset gate (r), and candidate hidden state (h).
    /// </summary>
    /// <remarks>
    /// <para>
    /// These bias tensors provide an offset to the transformations:
    /// - _bz: Bias for the update gate
    /// - _br: Bias for the reset gate
    /// - _bh: Bias for the candidate hidden state
    /// </para>
    /// <para><b>For Beginners:</b> These biases are like "default settings" for each gate.
    ///
    /// Biases help the network by:
    /// - Providing a starting point for each gate's operation
    /// - Allowing outputs to be non-zero even when inputs are zero
    /// - Giving the model flexibility to fit data better
    ///
    /// They're like the "baseline" settings that get adjusted during training.
    /// </para>
    /// </remarks>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Shape = "_hiddenSize")]
    private Tensor<T> _bz, _br, _bh;

    /// <summary>
    /// Bias of the candidate's recurrent product, which the reset gate scales with it. Empty unless the layer was built
    /// with <c>recurrentBias</c>.
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases, Shape = "_hiddenSize", Condition = nameof(_recurrentBias))]
    private Tensor<T> _bu;

    /// <summary>
    /// Gradients for the weight matrices during backpropagation.
    /// </summary>
    private Tensor<T>? _dWz, _dWr, _dWh, _dUz, _dUr, _dUh;

    /// <summary>
    /// Gradients for the bias vectors during backpropagation.
    /// </summary>
    private Tensor<T>? _dbz, _dbr, _dbh;

    /// <summary>
    /// The input tensor from the last forward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastInput;

    /// <summary>
    /// The final hidden state from the last forward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastHiddenState;

    /// <summary>
    /// The activation values for the update gate (z), reset gate (r), and candidate hidden state (h)
    /// from the last forward pass.
    /// </summary>
    private Tensor<T>? _lastZ, _lastR, _lastH;

    /// <summary>
    /// All hidden states from the last forward pass, used when returning sequences.
    /// </summary>
    private List<Tensor<T>>? _allHiddenStates;

    /// <summary>
    /// Stores the original input shape for any-rank tensor support.
    /// </summary>
    private int[]? _originalInputShape;

    /// <summary>
    /// The size of the input feature vector at each time step.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This value represents the dimensionality of the input feature vector at each time step in the sequence.
    /// </para>
    /// <para><b>For Beginners:</b> This is the number of features in each element of your sequence.
    /// 
    /// For example:
    /// - In text processing, this might be the size of word embeddings (e.g., 300 dimensions)
    /// - In time series, this would be the number of measurements at each time point
    /// - In audio processing, this could be the number of frequency bands
    /// </para>
    /// </remarks>
    /// <remarks>
    /// Initialized to <c>-1</c> when the lazy ctor is used; resolved from
    /// <c>input.Shape[^1]</c> on first <see cref="Forward(Tensor{T})"/>.
    /// </remarks>
    private int _inputSize;

    /// <summary>
    /// The size of the hidden state vector.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This value determines the dimensionality of the GRU's hidden state and, consequently, the capacity
    /// of the layer to capture and represent patterns in the sequence data.
    /// </para>
    /// <para><b>For Beginners:</b> This is the size of the GRU's "memory".
    /// 
    /// The hidden size determines:
    /// - How much information the GRU can remember about the sequence
    /// - The complexity of patterns it can recognize
    /// - The capacity of the model (larger = more capacity but more parameters to train)
    /// 
    /// A larger hidden size allows the layer to capture more complex patterns but requires
    /// more data and time to train effectively.
    /// </para>
    /// </remarks>
    private readonly int _hiddenSize;

    // Cached ones tensor for (1-z) computation — avoids per-timestep allocation
    [Scratch]
    private Tensor<T>? _cachedOnesForGate;

    /// <summary>
    /// Determines whether the layer returns the full sequence of hidden states or just the final state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// If true, the forward pass returns all hidden states for all time steps. If false, only the final
    /// hidden state is returned.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls what information the layer provides as output.
    /// 
    /// Two options:
    /// - true: Returns information about every element in the sequence (useful for sequence-to-sequence tasks)
    /// - false: Returns only the final "summary" after processing the entire sequence
    /// 
    /// For example, in sentiment analysis, you might only need the final state (false)
    /// to classify the sentiment of a whole text, but for translation, you'd want
    /// information about each position (true).
    /// </para>
    /// </remarks>
    private readonly bool _returnSequences;

    /// <summary>Whether the layer returns every time step's hidden state rather than only the last one.</summary>
    internal bool ReturnsSequences => _returnSequences;

    /// <summary>
    /// When true, the hidden state carries over between successive Forward calls
    /// (Keras-style <c>stateful=True</c>) instead of resetting to zeros each call.
    /// Default false = the standard stateless contract (PyTorch nn.GRU's h0=zeros),
    /// which keeps Clone-after-training parity and repeated-Predict determinism.
    /// Call <see cref="ResetState"/> to clear the carried hidden state.
    /// </summary>
    private readonly bool _stateful;

    /// <summary>
    /// True when this layer carries its hidden state from one forward call to the next (<c>stateful</c>), so a
    /// forward replayed for gradient checkpointing would read the state its first forward wrote and advance it again.
    /// </summary>
    internal bool CarriesStateAcrossCalls => _stateful;

    /// <summary>
    /// The computation engine (CPU or GPU) for vectorized operations.
    /// </summary>

    /// <summary>
    /// The activation function applied to the candidate hidden state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This activation function is applied to the candidate hidden state. Typically, a tanh activation function
    /// is used to maintain values between -1 and 1, which helps with the stability of the recurrent network.
    /// </para>
    /// <para><b>For Beginners:</b> This function shapes the new information the GRU creates.
    /// 
    /// The activation function:
    /// - Adds non-linearity, helping the network learn complex patterns
    /// - Usually tanh (hyperbolic tangent), which outputs values between -1 and 1
    /// - Helps keep the values in a manageable range to prevent explosion
    /// 
    /// Think of it as a way to normalize and shape the information before it's combined with memory.
    /// </para>
    /// </remarks>
    private readonly IActivationFunction<T>? _activation;

    /// <summary>
    /// The activation function applied to the update and reset gates.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This activation function is applied to the update and reset gates. Typically, a sigmoid activation function
    /// is used, which outputs values between 0 and 1, allowing the gates to control the flow of information.
    /// </para>
    /// <para><b>For Beginners:</b> This function controls how the gates operate.
    /// 
    /// The recurrent activation:
    /// - Usually sigmoid, which outputs values between 0 and 1
    /// - Creates "gate" values that act like percentages or dials
    /// - Value of 0 means "block completely" while 1 means "let everything through"
    /// 
    /// This helps the GRU decide how much information to remember versus forget at each step.
    /// </para>
    /// </remarks>
    private readonly IActivationFunction<T>? _recurrentActivation;

    /// <summary>
    /// The vector activation function applied to the candidate hidden state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector activation function is applied to the entire candidate hidden state vector at once rather
    /// than element-wise. This can capture dependencies between different elements of the hidden state.
    /// </para>
    /// <para><b>For Beginners:</b> A more advanced way to shape new information.
    /// 
    /// A vector activation:
    /// - Works on the entire vector at once, not just individual values
    /// - Can capture relationships between different features
    /// - Potentially more powerful than element-wise activations
    /// 
    /// This is useful for capturing complex patterns that depend on multiple features interacting together.
    /// </para>
    /// </remarks>
    private readonly IVectorActivationFunction<T>? _vectorActivation;

    /// <summary>
    /// The vector activation function applied to the update and reset gates.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector activation function is applied to the entire update and reset gate vectors at once rather
    /// than element-wise. This can capture dependencies between different elements of the gates.
    /// </para>
    /// <para><b>For Beginners:</b> A more advanced way to control the gates.
    /// 
    /// A vector recurrent activation:
    /// - Works on entire gate vectors at once
    /// - Can make decisions based on all features together
    /// - Potentially more powerful than individual feature activations
    /// 
    /// This allows for more sophisticated memory management, where decisions about
    /// what to remember depend on the relationships between multiple features.
    /// </para>
    /// </remarks>
    private readonly IVectorActivationFunction<T>? _vectorRecurrentActivation;

    #region GPU Training Fields

    // GPU-resident weight tensors
    [ExternalState]
    private Tensor<T>? _gpuWz;
    [ExternalState]
    private Tensor<T>? _gpuWr;
    [ExternalState]
    private Tensor<T>? _gpuWh;
    [ExternalState]
    private Tensor<T>? _gpuUz;
    [ExternalState]
    private Tensor<T>? _gpuUr;
    [ExternalState]
    private Tensor<T>? _gpuUh;
    [ExternalState]
    private Tensor<T>? _gpuBz;
    [ExternalState]
    private Tensor<T>? _gpuBr;
    [ExternalState]
    private Tensor<T>? _gpuBh;

    // GPU-resident gradient tensors
    [ExternalState]
    private Tensor<T>? _gpuWzGradient;
    [ExternalState]
    private Tensor<T>? _gpuWrGradient;
    [ExternalState]
    private Tensor<T>? _gpuWhGradient;
    [ExternalState]
    private Tensor<T>? _gpuUzGradient;
    [ExternalState]
    private Tensor<T>? _gpuUrGradient;
    [ExternalState]
    private Tensor<T>? _gpuUhGradient;
    [ExternalState]
    private Tensor<T>? _gpuBzGradient;
    [ExternalState]
    private Tensor<T>? _gpuBrGradient;
    [ExternalState]
    private Tensor<T>? _gpuBhGradient;

    // GPU-resident optimizer state tensors (SGD/NAG/LARS velocity)
    [ExternalState]
    private Tensor<T>? _gpuWzVelocity;
    [ExternalState]
    private Tensor<T>? _gpuWrVelocity;
    [ExternalState]
    private Tensor<T>? _gpuWhVelocity;
    [ExternalState]
    private Tensor<T>? _gpuUzVelocity;
    [ExternalState]
    private Tensor<T>? _gpuUrVelocity;
    [ExternalState]
    private Tensor<T>? _gpuUhVelocity;
    [ExternalState]
    private Tensor<T>? _gpuBzVelocity;
    [ExternalState]
    private Tensor<T>? _gpuBrVelocity;
    [ExternalState]
    private Tensor<T>? _gpuBhVelocity;

    // Adam/AdamW M (first moment) tensors
    [ExternalState]
    private Tensor<T>? _gpuWzM;
    [ExternalState]
    private Tensor<T>? _gpuWrM;
    [ExternalState]
    private Tensor<T>? _gpuWhM;
    [ExternalState]
    private Tensor<T>? _gpuUzM;
    [ExternalState]
    private Tensor<T>? _gpuUrM;
    [ExternalState]
    private Tensor<T>? _gpuUhM;
    [ExternalState]
    private Tensor<T>? _gpuBzM;
    [ExternalState]
    private Tensor<T>? _gpuBrM;
    [ExternalState]
    private Tensor<T>? _gpuBhM;

    // Adam/AdamW V (second moment) tensors
    [ExternalState]
    private Tensor<T>? _gpuWzV;
    [ExternalState]
    private Tensor<T>? _gpuWrV;
    [ExternalState]
    private Tensor<T>? _gpuWhV;
    [ExternalState]
    private Tensor<T>? _gpuUzV;
    [ExternalState]
    private Tensor<T>? _gpuUrV;
    [ExternalState]
    private Tensor<T>? _gpuUhV;
    [ExternalState]
    private Tensor<T>? _gpuBzV;
    [ExternalState]
    private Tensor<T>? _gpuBrV;
    [ExternalState]
    private Tensor<T>? _gpuBhV;

    // Cached forward pass state for backpropagation (BPTT)
    [ExternalState]
    private Tensor<T>? _gpuLastInput;

    // Cached stacked weights for fused kernel (PyTorch format: r, z, n)
    private IGpuBuffer? _gpuStackedWeightsIh;
    private IGpuBuffer? _gpuStackedWeightsHh;
    private IGpuBuffer? _gpuStackedBiasIh;
    private IGpuBuffer? _gpuStackedBiasHh;

    // Gate tensors stacked in r, z, n order for the fused sequence op in inference, rebuilt when a gate tensor is
    // replaced or written in place.
    private readonly DerivedTensorCache<T> _stackedWeightsIhCache = new();
    private readonly DerivedTensorCache<T> _stackedWeightsHhCache = new();
    private readonly DerivedTensorCache<T> _stackedBiasCache = new();
    private readonly DerivedTensorCache<T> _stackedRecurrentBiasCache = new();

    // The reset and update gates have one bias each, so their part of the stacked recurrent bias is zero.
    [Scratch]
    [KeepsActivation("It holds zeros of the hidden size, not an activation.")]
    private Tensor<T>? _zeroGateBias;

    #endregion

    /// <summary>
    /// Gets a value indicating whether this layer supports training.
    /// </summary>
    /// <value>
    /// <c>true</c> because this layer has trainable parameters (weights and biases).
    /// </value>
    /// <remarks>
    /// <para>
    /// This property indicates whether the layer can be trained through backpropagation.
    /// The GRULayer always returns true because it contains trainable weights and biases.
    /// </para>
    /// <para><b>For Beginners:</b> This property tells you if the layer can learn from data.
    /// 
    /// A value of true means:
    /// - The layer can adjust its internal values during training
    /// - It will improve its performance as it sees more data
    /// - It participates in the learning process
    /// 
    /// The GRU layer always supports training because it has weights and biases that can be updated.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => true;

    /// <summary>
    /// True once the first forward has resolved <see cref="_inputSize"/> and allocated
    /// the 6 weight tensors + 3 biases. (As of #1212 the eager constructors are removed —
    /// every <see cref="GRULayer{T}"/> goes through this lazy initialization path.)
    /// </summary>
    private bool _isInitialized;

    /// <summary>
    /// Initializes a lazy <see cref="GRULayer{T}"/>: input feature size is resolved from
    /// <c>input.Shape[^1]</c> on first <see cref="Forward(Tensor{T})"/>; weight tensors
    /// and biases are allocated then.
    /// </summary>
    /// <param name="hiddenSize">The size of the hidden state vector.</param>
    /// <param name="returnSequences">If <c>true</c>, returns all hidden states.</param>
    /// <param name="activation">Candidate-hidden-state activation (default tanh).</param>
    /// <param name="recurrentActivation">Gate activation (default sigmoid).</param>
    private readonly bool _resetAfter;
    private readonly bool _recurrentBias;

    /// <summary>Whether two axes of input are <c>[batch, features]</c>, one step per sequence, instead of
    /// <c>[time, features]</c>. Set by a network whose previous layer hands over one final state per sequence.</summary>
    [Scratch]
    internal bool ReadsOneStepPerSequence { get; set; }

    /// <summary>Whether the reset gate applies to the recurrent product (PyTorch / Keras reset_after=True).</summary>
    public bool ResetAfter => _resetAfter;

    /// <summary>
    /// Whether the candidate's recurrent product has a bias of its own, as in <c>torch.nn.GRU</c>.
    /// </summary>
    public bool RecurrentBias => _recurrentBias;

    public GRULayer(
        int hiddenSize,
        bool returnSequences,
        IActivationFunction<T>? activation,
        IActivationFunction<T>? recurrentActivation,
        bool stateful)
        : this(hiddenSize, returnSequences, activation, recurrentActivation, stateful, resetAfter: true)
    {
    }

    /// <summary>
    /// Lazy ctor with the reset gate's placement stated.
    /// </summary>
    /// <param name="hiddenSize">The size of the hidden state vector.</param>
    /// <param name="returnSequences">If <c>true</c>, returns all hidden states.</param>
    /// <param name="activation">Candidate-hidden-state activation (default tanh).</param>
    /// <param name="recurrentActivation">Gate activation (default sigmoid).</param>
    /// <param name="stateful">Carry the hidden state across calls.</param>
    /// <param name="resetAfter">
    /// Where the reset gate applies. <c>true</c> (the default, PyTorch's <c>nn.GRU</c> and Keras' <c>reset_after=True</c>):
    /// to the recurrent product, n = act(W_n x + b_n + r * (U_n h)), so every gate's recurrent product is one matrix
    /// product per step and the GPU runs the whole sequence in its fused recurrence kernel. <c>false</c>: to the hidden
    /// state before the product, n = act(W_n x + U_n (r * h) + b_n) (Cho et al. 2014, Keras <c>reset_after=False</c>),
    /// the layout of layers saved before this option existed. Parameter shapes are the same either way.
    /// </param>
    /// <param name="recurrentBias">
    /// Adds a bias to the candidate's recurrent product, inside the reset gate: <c>tanh(W x + b + r * (U h + b_u))</c>, as in
    /// <c>torch.nn.GRU</c> and Keras with <c>reset_after=True</c>. Without it that product has no bias, which is the default.
    /// </param>
    // The activation and vector-activation overloads both carry optional parameters (as their shipped forms did); the
    // required IVectorActivationFunction second argument keeps every call unambiguous.
#pragma warning disable RS0026
    public GRULayer(
        int hiddenSize,
        bool returnSequences = false,
        IActivationFunction<T>? activation = null,
        IActivationFunction<T>? recurrentActivation = null,
        bool stateful = false,
        bool resetAfter = true,
        bool recurrentBias = false)
        : base(new[] { -1, -1, -1 }, new[] { -1, -1, hiddenSize }, activation ?? new TanhActivation<T>())
    {
        if (hiddenSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenSize), "hiddenSize must be positive.");

        _hiddenSize = hiddenSize;
        _inputSize = -1;
        _returnSequences = returnSequences;
        _stateful = stateful;
        _resetAfter = resetAfter;
        _recurrentBias = recurrentBias;
        _activation = activation ?? new TanhActivation<T>();
        _recurrentActivation = recurrentActivation ?? new SigmoidActivation<T>();

        _Wz = new Tensor<T>(new[] { 0, 0 });
        _Wr = new Tensor<T>(new[] { 0, 0 });
        _Wh = new Tensor<T>(new[] { 0, 0 });
        _Uz = new Tensor<T>(new[] { 0, 0 });
        _Ur = new Tensor<T>(new[] { 0, 0 });
        _Uh = new Tensor<T>(new[] { 0, 0 });
        _bz = new Tensor<T>(new[] { 0 });
        _br = new Tensor<T>(new[] { 0 });
        _bh = new Tensor<T>(new[] { 0 });
        _bu = new Tensor<T>(new[] { 0 });

        _isInitialized = false;
    }

    /// <summary>
    /// Lazy ctor with vector activation functions.
    /// </summary>
    public GRULayer(int hiddenSize,
                    IVectorActivationFunction<T> vectorActivation,
                    bool returnSequences,
                    IVectorActivationFunction<T>? vectorRecurrentActivation,
                    bool stateful)
        : this(hiddenSize, vectorActivation, returnSequences, vectorRecurrentActivation, stateful, resetAfter: true)
    {
    }

    /// <summary>
    /// Lazy ctor with vector activation functions and the reset gate's placement stated.
    /// </summary>
    /// <param name="hiddenSize">The size of the hidden state vector.</param>
    /// <param name="vectorActivation">Candidate-hidden-state activation.</param>
    /// <param name="returnSequences">If <c>true</c>, returns all hidden states.</param>
    /// <param name="vectorRecurrentActivation">Gate activation.</param>
    /// <param name="stateful">Carry the hidden state across calls.</param>
    /// <param name="resetAfter">
    /// Where the reset gate applies. <c>true</c> (the default, PyTorch's <c>nn.GRU</c> and Keras' <c>reset_after=True</c>):
    /// to the recurrent product, n = act(W_n x + b_n + r * (U_n h)), so every gate's recurrent product is one matrix
    /// product per step and the GPU runs the whole sequence in its fused recurrence kernel. <c>false</c>: to the hidden
    /// state before the product, n = act(W_n x + U_n (r * h) + b_n) (Cho et al. 2014, Keras <c>reset_after=False</c>),
    /// the layout of layers saved before this option existed. Parameter shapes are the same either way.
    /// </param>
    /// <param name="recurrentBias">
    /// Adds a bias to the candidate's recurrent product, inside the reset gate: <c>tanh(W x + b + r * (U h + b_u))</c>, as in
    /// <c>torch.nn.GRU</c> and Keras with <c>reset_after=True</c>. Without it that product has no bias, which is the default.
    /// </param>
    public GRULayer(int hiddenSize,
                    IVectorActivationFunction<T> vectorActivation,
                    bool returnSequences = false,
                    IVectorActivationFunction<T>? vectorRecurrentActivation = null,
                    bool stateful = false,
                    bool resetAfter = true,
                    bool recurrentBias = false)
        : base(new[] { -1, -1, -1 }, new[] { -1, -1, hiddenSize }, vectorActivation)
#pragma warning restore RS0026
    {
        if (hiddenSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenSize), "hiddenSize must be positive.");

        _hiddenSize = hiddenSize;
        _inputSize = -1;
        _returnSequences = returnSequences;
        _stateful = stateful;
        _resetAfter = resetAfter;
        _recurrentBias = recurrentBias;
        _vectorActivation = vectorActivation;
        _vectorRecurrentActivation = vectorRecurrentActivation ?? new SigmoidActivation<T>();

        _Wz = new Tensor<T>(new[] { 0, 0 });
        _Wr = new Tensor<T>(new[] { 0, 0 });
        _Wh = new Tensor<T>(new[] { 0, 0 });
        _Uz = new Tensor<T>(new[] { 0, 0 });
        _Ur = new Tensor<T>(new[] { 0, 0 });
        _Uh = new Tensor<T>(new[] { 0, 0 });
        _bz = new Tensor<T>(new[] { 0 });
        _br = new Tensor<T>(new[] { 0 });
        _bh = new Tensor<T>(new[] { 0 });
        _bu = new Tensor<T>(new[] { 0 });

        _isInitialized = false;
    }

    /// <summary>
    /// Resolves <see cref="_inputSize"/> from <c>input.Shape[^1]</c> on first forward.
    /// </summary>
    protected override void OnFirstForward(Tensor<T> input)
    {
        if (IsShapeResolved) return;
        if (input.Shape.Length < 1)
            throw new ArgumentException(
                $"GRULayer requires rank>=1 input; got rank {input.Shape.Length}.", nameof(input));

        if (_inputSize < 0)
        {
            _inputSize = input.Shape[input.Shape.Length - 1];
        }

        var resolvedInput = new int[input.Shape.Length];
        for (int i = 0; i < input.Shape.Length; i++) resolvedInput[i] = input.Shape[i];

        // THE DECLARED OUTPUT MUST HONOUR _returnSequences, which this ignored. It always kept the
        // input rank and swapped the last axis for _hiddenSize, so a rank-2 [Time, Features] input
        // declared [Time, _hiddenSize] - while ForwardTraced with returnSequences = false ends on
        // Engine.Reshape(output, [_hiddenSize]), rank 1. The layer declared a sequence it does not
        // return, and every layer sized from that declaration inherited the wrong rank.
        //
        // Matches the three declared output layouts on this class: full sequence keeps the rank; a
        // final state drops the TIME axis, leaving [Features] unbatched or [Batch, Features] batched.
        int[] resolvedOutput;
        if (_returnSequences || input.Shape.Length < 2)
        {
            resolvedOutput = new int[input.Shape.Length];
            for (int i = 0; i < input.Shape.Length; i++) resolvedOutput[i] = input.Shape[i];
            resolvedOutput[resolvedOutput.Length - 1] = _hiddenSize;
        }
        else
        {
            // Drop the time axis, which is the second-from-last for both accepted ranks.
            resolvedOutput = new int[input.Shape.Length - 1];
            for (int i = 0; i < input.Shape.Length - 2; i++) resolvedOutput[i] = input.Shape[i];
            resolvedOutput[resolvedOutput.Length - 1] = _hiddenSize;
        }

        ResolveShapes(resolvedInput, resolvedOutput);
    }

    /// <summary>
    /// Allocates the 6 GRU weight tensors and 3 gate biases using resolved
    /// <see cref="_inputSize"/> and <see cref="_hiddenSize"/>.
    /// </summary>
    protected override void EnsureInitialized()
    {
        if (_isInitialized) return;

        lock (InitializationLock)
        {
            if (_isInitialized) return;
            if (_inputSize <= 0)
                throw new InvalidOperationException(
                    "GRULayer.EnsureInitialized called before _inputSize was resolved. " +
                    "OnFirstForward must run first.");

            // As torch.nn.GRU: every weight and bias uniform within 1 / sqrt(hidden size). InitializeTensor draws within
            // half its scale.
            double bound = 1.0 / Math.Sqrt(_hiddenSize);
            T scale = NumOps.FromDouble(2.0 * bound);

            // Seed weight init from the layer's wired RandomSeed (populated from the
            // architecture seed) so construction is DETERMINISTIC across runs. The prior
            // unseeded CreateSecureRandom re-randomized every construction, making two
            // same-seed models diverge from parameter[0] — which surfaced as (and was
            // misdiagnosed as) a TensorArena arena-on!=arena-off equivalence failure.
            // ONE rng is shared across all six weight matrices so they draw distinct
            // (continuous) sequences rather than six identical blocks. Mirrors DenseLayer.
            var rng = RandomSeed.HasValue
                ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
                : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();

            _Wz = InitializeTensor(_hiddenSize, _inputSize, scale, rng);
            _Wr = InitializeTensor(_hiddenSize, _inputSize, scale, rng);
            _Wh = InitializeTensor(_hiddenSize, _inputSize, scale, rng);
            _Uz = InitializeTensor(_hiddenSize, _hiddenSize, scale, rng);
            _Ur = InitializeTensor(_hiddenSize, _hiddenSize, scale, rng);
            _Uh = InitializeTensor(_hiddenSize, _hiddenSize, scale, rng);

            // torch adds an input bias and a hidden bias in each gate, so the gate's one bias here starts as the sum of
            // two draws. The candidate's bias is torch's input bias alone.
            _bz = InitialBias(draws: 2, bound, rng);
            _br = InitialBias(draws: 2, bound, rng);
            _bh = InitialBias(draws: 1, bound, rng);
            if (_recurrentBias) _bu = InitialBias(draws: 1, bound, rng);

            // A strategy the caller chose replaces the default.
            if (InitializationStrategy is { IsLazy: false })
            {
                foreach (var weight in new[] { _Wz, _Wr, _Wh, _Uz, _Ur, _Uh }) InitializeLayerWeights(weight, weight.Shape[1], _hiddenSize);
                foreach (var bias in new[] { _bz, _br, _bh }) InitializeLayerBiases(bias);
                if (_recurrentBias) InitializeLayerBiases(_bu);
            }

            RegisterTrainableParameter(_Wz, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_Wr, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_Wh, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_Uz, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_Ur, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_Uh, PersistentTensorRole.Weights);
            RegisterTrainableParameter(_bz, PersistentTensorRole.Biases);
            RegisterTrainableParameter(_br, PersistentTensorRole.Biases);
            RegisterTrainableParameter(_bh, PersistentTensorRole.Biases);
            if (_recurrentBias) RegisterTrainableParameter(_bu, PersistentTensorRole.Biases);

            _isInitialized = true;
        }
    }


    private Tensor<T> InitialBias(int draws, double bound, Random rng)
    {
        var values = new double[_hiddenSize];
        for (int draw = 0; draw < draws; draw++)
            for (int i = 0; i < values.Length; i++) values[i] += bound * ((2.0 * rng.NextDouble()) - 1.0);
        return new Tensor<double>(values, [_hiddenSize]).Cast<T>();
    }

    /// <summary>
    /// Initializes a tensor with scaled random values.
    /// </summary>
    /// <param name="rows">The number of rows in the tensor.</param>
    /// <param name="cols">The number of columns in the tensor.</param>
    /// <param name="scale">The scale factor for the random values.</param>
    /// <returns>A new tensor with scaled random values.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new tensor with the specified dimensions and fills it with random values
    /// between -0.5 and 0.5, scaled by the provided scale factor. This type of initialization helps
    /// with training stability.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a tensor of random starting values for weights.
    ///
    /// The method:
    /// - Creates a new tensor with the specified size
    /// - Fills it with random numbers between -0.5 and 0.5
    /// - Multiplies these numbers by a scale factor to control their size
    ///
    /// Good initialization is important because it affects how quickly and how well the network learns.
    /// The scale factor helps prevent values from being too large or too small at the start of training.
    /// </para>
    /// </remarks>
    private Tensor<T> InitializeTensor(int rows, int cols, T scale, Random rng)
    {
        // Streaming-aware allocation: route through AllocateLazyWeight
        // so the streaming pool can pre-evict competing weights to disk
        // before this allocation hits the GC heap. The previous
        // implementation chained CreateRandom + Subtract + MultiplyScalar
        // through Engine arithmetic — each Engine op allocated its own
        // intermediate tensor on the GC heap, peaking at 4× the final
        // tensor size during init. The new path: allocate ONCE via
        // AllocateLazyWeight, fill in-place with `(rng - 0.5) × scale`.
        // For non-streaming models this still goes through plain
        // `new Tensor<T>(shape)` so behavior matches the old path.
        // The rng is supplied by the caller (seeded from the layer's
        // RandomSeed when available) so weight init is deterministic.
        var t = AllocateLazyWeight([rows, cols]);
        T half = NumOps.FromDouble(0.5);
        for (int i = 0; i < t.Length; i++)
        {
            T r = NumOps.FromDouble(rng.NextDouble());
            T shifted = NumOps.Subtract(r, half);
            T scaled = NumOps.Multiply(shifted, scale);
            t.SetFlat(i, scaled);
        }
        return t;
    }

    /// <summary>
    /// Performs the forward pass of the GRU layer.
    /// </summary>
    /// <param name="input">The input tensor to process. Shape should be [batchSize, sequenceLength, inputSize].</param>
    /// <returns>The output tensor. If returnSequences is true, shape will be [batchSize, sequenceLength, hiddenSize]; otherwise, [batchSize, hiddenSize].</returns>
    /// <remarks>
    /// <para>
    /// This method implements the forward pass of the GRU layer. It processes the input sequence step by step,
    /// updating the hidden state at each time step according to the GRU equations. The update gate (z) controls
    /// how much of the previous hidden state to keep, the reset gate (r) controls how much of the previous hidden
    /// state to reset, and the candidate hidden state (h_candidate) contains new information from the current input.
    /// </para>
    /// <para><b>For Beginners:</b> This method processes your sequence data through the GRU.
    /// 
    /// For each element in your sequence (like each word in a sentence):
    /// 1. The update gate (z) decides how much of the old memory to keep
    /// 2. The reset gate (r) decides how much of the old memory to forget
    /// 3. The layer creates new information based on the current input and relevant memory
    /// 4. It combines the kept memory and new information to update its understanding
    /// 
    /// This process repeats for each element in the sequence, with the memory
    /// evolving to capture the relevant context from the entire sequence.
    /// 
    /// The final output depends on the returnSequences setting:
    /// - If true: Returns information about every element in the sequence
    /// - If false: Returns only the final memory state
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (ReadsOneStepPerSequence && input.Shape.Length is 1 or 2)
            input = Engine.Reshape(input, input.Shape.Length == 1 ? [1, input.Shape[0]] : [input.Shape[0], 1, input.Shape[1]]);

        // Resolve _inputSize from input.Shape[^1] and allocate weights on first call.
        // Idempotent — gated by _isInitialized.
        EnsureInitializedFromInput(input);

        // Store original shape for any-rank tensor support
        _originalInputShape = input._shape;
        int rank = input.Shape.Length;

        // Handle any-rank tensor: collapse leading dims into batch for rank > 3
        Tensor<T> input3D;
        int batchSize;
        int sequenceLength;

        if (rank == 1)
        {
            // 1D input [total] -> treat as single batch, single sequence step
            batchSize = 1;
            sequenceLength = 1;
            int totalSize = input.Shape[0];
            int inferredInputSize = Math.Min(totalSize, _inputSize);

            // Reshape to [1, 1, inputSize], padding if needed
            var data = new T[_inputSize];
            for (int i = 0; i < inferredInputSize && i < input.Length; i++)
            {
                data[i] = input.Data.Span[i];
            }
            input3D = new Tensor<T>(new[] { 1, 1, _inputSize }, new Vector<T>(data));
        }
        else if (rank == 2)
        {
            // 2D input [sequenceLength, inputSize] -> add batch dim
            batchSize = 1;
            sequenceLength = input.Shape[0];
            int actualInputSize = input.Shape[1];

            if (actualInputSize != _inputSize)
            {
                // Adapt the input by truncating or padding to match expected input size
                int targetElements = sequenceLength * _inputSize;

                if (actualInputSize >= _inputSize)
                {
                    // Truncate: take only the first _inputSize features from each timestep
                    var data = new T[targetElements];
                    for (int s = 0; s < sequenceLength; s++)
                    {
                        for (int f = 0; f < _inputSize; f++)
                        {
                            data[s * _inputSize + f] = input.Data.Span[s * actualInputSize + f];
                        }
                    }
                    input3D = new Tensor<T>(new[] { 1, sequenceLength, _inputSize }, new Vector<T>(data));
                }
                else
                {
                    // Pad: add zeros for missing features
                    var data = new T[targetElements];
                    for (int s = 0; s < sequenceLength; s++)
                    {
                        for (int f = 0; f < actualInputSize; f++)
                        {
                            data[s * _inputSize + f] = input.Data.Span[s * actualInputSize + f];
                        }
                        // Remaining features are initialized to default (zero)
                    }
                    input3D = new Tensor<T>(new[] { 1, sequenceLength, _inputSize }, new Vector<T>(data));
                }
            }
            else
            {
                input3D = Engine.Reshape(input, [1, sequenceLength, _inputSize]);
            }
        }
        else if (rank == 3)
        {
            // Standard 3D input [batchSize, sequenceLength, inputSize]
            batchSize = input.Shape[0];
            sequenceLength = input.Shape[1];
            int actualInputSize = input.Shape[2];

            // Handle input size mismatch: if the actual input size doesn't match _inputSize,
            // we need to adapt the input. This can happen when the GRU is used in a pipeline
            // where upstream layers output different dimensions than expected.
            if (actualInputSize != _inputSize)
            {
                // Reshape input to match expected input size by distributing elements
                int totalElements = batchSize * sequenceLength * actualInputSize;
                int targetElements = batchSize * sequenceLength * _inputSize;

                if (totalElements >= targetElements)
                {
                    // Truncate: take only the first _inputSize features from each timestep
                    var data = new T[targetElements];
                    int srcIdx = 0;
                    int dstIdx = 0;
                    for (int b = 0; b < batchSize; b++)
                    {
                        for (int s = 0; s < sequenceLength; s++)
                        {
                            for (int f = 0; f < _inputSize; f++)
                            {
                                data[dstIdx++] = input.Data.Span[srcIdx + f];
                            }
                            srcIdx += actualInputSize;
                        }
                    }
                    input3D = new Tensor<T>(new[] { batchSize, sequenceLength, _inputSize }, new Vector<T>(data));
                }
                else
                {
                    // Pad: add zeros for missing features
                    var data = new T[targetElements];
                    int srcIdx = 0;
                    int dstIdx = 0;
                    for (int b = 0; b < batchSize; b++)
                    {
                        for (int s = 0; s < sequenceLength; s++)
                        {
                            for (int f = 0; f < actualInputSize; f++)
                            {
                                data[dstIdx + f] = input.Data.Span[srcIdx + f];
                            }
                            srcIdx += actualInputSize;
                            dstIdx += _inputSize;
                        }
                    }
                    input3D = new Tensor<T>(new[] { batchSize, sequenceLength, _inputSize }, new Vector<T>(data));
                }
            }
            else
            {
                input3D = input;
            }
        }
        else
        {
            // Higher-rank tensor: collapse leading dims into batch
            sequenceLength = input.Shape[rank - 2];
            int flatBatch = 1;
            for (int d = 0; d < rank - 2; d++)
                flatBatch *= input.Shape[d];
            batchSize = flatBatch;

            int actualInputSize = input.Shape[rank - 1];
            if (actualInputSize != _inputSize)
            {
                // Adapt the input by truncating or padding
                int totalElements = flatBatch * sequenceLength * actualInputSize;
                int targetElements = flatBatch * sequenceLength * _inputSize;

                if (totalElements >= targetElements)
                {
                    // Truncate
                    var data = new T[targetElements];
                    int srcIdx = 0;
                    int dstIdx = 0;
                    for (int b = 0; b < flatBatch; b++)
                    {
                        for (int s = 0; s < sequenceLength; s++)
                        {
                            for (int f = 0; f < _inputSize; f++)
                            {
                                data[dstIdx++] = input.Data.Span[srcIdx + f];
                            }
                            srcIdx += actualInputSize;
                        }
                    }
                    input3D = new Tensor<T>(new[] { flatBatch, sequenceLength, _inputSize }, new Vector<T>(data));
                }
                else
                {
                    // Pad
                    var data = new T[targetElements];
                    int srcIdx = 0;
                    int dstIdx = 0;
                    for (int b = 0; b < flatBatch; b++)
                    {
                        for (int s = 0; s < sequenceLength; s++)
                        {
                            for (int f = 0; f < actualInputSize; f++)
                            {
                                data[dstIdx + f] = input.Data.Span[srcIdx + f];
                            }
                            srcIdx += actualInputSize;
                            dstIdx += _inputSize;
                        }
                    }
                    input3D = new Tensor<T>(new[] { flatBatch, sequenceLength, _inputSize }, new Vector<T>(data));
                }
            }
            else
            {
                input3D = Engine.Reshape(input, [flatBatch, sequenceLength, _inputSize]);
            }
        }

        // Cache input only if training
        if (IsTrainingMode)
        {
            _lastInput = input3D;
        }

        // Standard non-streaming RNN semantics: every forward starts from a ZERO
        // initial hidden state. The previous code only allocated _lastHiddenState
        // when null and then overwrote it with the final hidden state at the end of
        // each pass, so independent forward calls leaked hidden state across one
        // another. That broke Clone-after-training parity (a freshly-cloned model
        // starts from zeros while the trained original carried leftover state) and
        // repeated-Predict determinism. Reset to a zero hidden state at the start of
        // every pass. TensorAllocator.Rent returns pooled memory that is not
        // zero-initialized, so the rented state must be cleared before t=0.
        //
        // When _stateful is set (Keras-style stateful=True), the hidden state is
        // instead carried over from the previous Forward call — reset only on the
        // first call (null) or when the batch size changes — and is cleared
        // explicitly via ResetState().
        if (!_stateful
            || _lastHiddenState is null
            || _lastHiddenState.Shape[0] != batchSize)
        {
            // Non-pooled zero initial state: GraphMode captures h0 by reference across replays.
            _lastHiddenState = TensorScope.Detach(new Tensor<T>([batchSize, _hiddenSize]));
        }

        // ooples/AiDotNet.Tensors#1568: the whole sequence as one fused op (one node on a tape; on a GPU, a few kernels
        // per step instead of a dozen ops) when the layer uses the activations the op computes: sigmoid gates and a tanh
        // candidate, the paper-standard defaults. This layer applies the reset gate to the hidden state before the
        // recurrent product (Cho et al. 2014) or, with _resetAfter, to the product itself; the op takes either form, and the
        // layer's single bias rides as the op's input-side bias (outside the reset), so the values match the per-step loop
        // below. Under a tape or a graph capture the stacked weights are tape-connected concatenations, so gradients reach
        // each gate's own weights; in plain inference they are packed once and reused until a gate tensor changes.
        if (sequenceLength > 0 && UsesStandardGruActivations())
        {
            Tensor<T> stackedWih, stackedWhh, stackedBias;
            Tensor<T>? stackedRecurrentBias = null;
            if (_recurrentBias && _zeroGateBias?.Length != _hiddenSize) _zeroGateBias = TensorScope.Detach(new Tensor<T>([_hiddenSize]));
            var engine = Engine;
            if (IsTrainingMode || AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is not null
                || AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
            {
                // A step that may update these weights follows: the inference stacks rebuild on their next use.
                DerivedTensorCacheGeneration.NoteMutatedMany(GetTrainableParameters());
                stackedWih = engine.TensorConcatenate(new[] { _Wr, _Wz, _Wh }, axis: 0);
                stackedWhh = engine.TensorConcatenate(new[] { _Ur, _Uz, _Uh }, axis: 0);
                stackedBias = engine.TensorConcatenate(new[] { _br, _bz, _bh }, axis: 0);
                if (_recurrentBias && _zeroGateBias is { } none)
                    stackedRecurrentBias = engine.TensorConcatenate(new[] { none, none, _bu }, axis: 0);
            }
            else
            {
                stackedWih = _stackedWeightsIhCache.GetOrBuild(engine, ConcatGates, _Wr, _Wz, _Wh);
                stackedWhh = _stackedWeightsHhCache.GetOrBuild(engine, ConcatGates, _Ur, _Uz, _Uh);
                stackedBias = _stackedBiasCache.GetOrBuild(engine, ConcatGates, _br, _bz, _bh);
                if (_recurrentBias && _zeroGateBias is { } none)
                    stackedRecurrentBias = _stackedRecurrentBiasCache.GetOrBuild(engine, ConcatGates, none, none, _bu);
            }

            var fused = Engine.GruSequenceForward(input3D, _lastHiddenState, stackedWih, stackedWhh, stackedBias, stackedRecurrentBias,
                out var finalHidden, _returnSequences, resetAfter: _resetAfter);
            if (IsTrainingMode)
            {
                // The fused op keeps its own activations for its backward; these per-step snapshots are not produced.
                _lastZ = null;
                _lastR = null;
                _lastH = null;
                _lastHiddenState = _stateful ? PersistState(finalHidden) : finalHidden;
            }
            else if (_stateful)
            {
                // A stateful layer carries the final state into its next call in inference too.
                _lastHiddenState = PersistState(finalHidden);
            }
            _allHiddenStates = null;
            return RestoreOriginalOutputShape(fused, sequenceLength);
        }

        // Initialize list to store all hidden states if returning sequences
        if (_returnSequences)
        {
            _allHiddenStates = new List<Tensor<T>>(sequenceLength);
        }

        // Process each time step
        Tensor<T> currentHiddenState = _lastHiddenState;

        // Store the last activation values for backpropagation
        Tensor<T>? lastZ = null;
        Tensor<T>? lastR = null;
        Tensor<T>? lastH_candidate = null;

        // Pre-transpose weights for efficiency (weights are [hiddenSize, inputSize], need [inputSize, hiddenSize] for matmul)
        var WzT = Engine.TensorTranspose(_Wz);
        var WrT = Engine.TensorTranspose(_Wr);
        var WhT = Engine.TensorTranspose(_Wh);
        var UzT = Engine.TensorTranspose(_Uz);
        var UrT = Engine.TensorTranspose(_Ur);
        var UhT = Engine.TensorTranspose(_Uh);

        for (int t = 0; t < sequenceLength; t++)
        {
            // Extract current time step input: slice axis 1 (sequence) at timestep t
            var xt = Engine.Reshape(input3D.Slice(1, t, t + 1), [batchSize, _inputSize]);

            // GRU recurrence (Cho et al. 2014; PyTorch nn.GRU update convention).
            // Every step uses tape-connected Engine ops — gate/candidate activations
            // via ActivateTape and the gating products via Engine.TensorMultiply — so
            // gradients flow back to W*/U*/b*. The old code applied activations with
            // input.Transform and gated with the instance .ElementwiseMultiply/.Add,
            // which detached the autodiff graph and left the GRU weights ungradiented.
            var zPre = Engine.TensorAdd(Engine.TensorAdd(Engine.TensorMatMul(xt, WzT), Engine.TensorMatMul(currentHiddenState, UzT)), _bz);
            var z = ActivateTape(zPre, _vectorRecurrentActivation, _recurrentActivation, gate: true);

            var rPre = Engine.TensorAdd(Engine.TensorAdd(Engine.TensorMatMul(xt, WrT), Engine.TensorMatMul(currentHiddenState, UrT)), _br);
            var r = ActivateTape(rPre, _vectorRecurrentActivation, _recurrentActivation, gate: true);

            // Reset after (default): r scales the recurrent product; reset before: r scales h ahead of it.
            // The recurrent bias belongs to the recurrent product, so the reset gate scales it with that product.
            Tensor<T> Recurrent(Tensor<T> hidden)
            {
                var product = Engine.TensorMatMul(hidden, UhT);
                return _recurrentBias ? Engine.TensorAdd(product, _bu) : product;
            }

            var hPre = _resetAfter
                ? Engine.TensorAdd(Engine.TensorAdd(Engine.TensorMatMul(xt, WhT), _bh),
                    Engine.TensorMultiply(r, Recurrent(currentHiddenState)))
                : Engine.TensorAdd(Engine.TensorAdd(Engine.TensorMatMul(xt, WhT),
                    Recurrent(Engine.TensorMultiply(r, currentHiddenState))), _bh);
            var h_candidate = ActivateTape(hPre, _vectorActivation, _activation, gate: false);

            // Compute (1 - z) using cached ones tensor — avoids per-timestep allocation
            if (_cachedOnesForGate == null || !_cachedOnesForGate._shape.SequenceEqual(z._shape))
            {
                _cachedOnesForGate = Tensor<T>.CreateDefault(z._shape, NumOps.One);
            }
            var oneMinusZ = Engine.TensorSubtract(_cachedOnesForGate, z);

            var h = Engine.TensorAdd(
                Engine.TensorMultiply(z, currentHiddenState),
                Engine.TensorMultiply(oneMinusZ, h_candidate));

            currentHiddenState = h;

            // Save the last timestep's activations
            if (t == sequenceLength - 1)
            {
                lastZ = z;
                lastR = r;
                lastH_candidate = h_candidate;
            }

            if (_returnSequences && _allHiddenStates != null)
            {
                // Every recurrence creates a fresh tensor; the next iteration only rebinds
                // currentHiddenState and never mutates h. Cloning here was therefore unnecessary
                // and, more importantly, detached every returned time step from the gradient tape.
                // Models that consume the full sequence (DeepFilterNet is one) still changed under
                // finite parameter perturbations, but reverse AD reported zero for all upstream
                // encoder/GRU parameters because the decoder began at these detached clones.
                _allHiddenStates.Add(h);
            }
        }

        if (IsTrainingMode)
        {
            _lastZ = lastZ;
            _lastR = lastR;
            _lastH = lastH_candidate;
            _lastHiddenState = _stateful ? PersistState(currentHiddenState) : currentHiddenState;
        }
        else if (_stateful)
        {
            // A stateful layer carries the final state into its next call in inference too.
            _lastHiddenState = PersistState(currentHiddenState);
        }

        // Return either the sequence of hidden states or just the final state
        Tensor<T> output;
        if (_returnSequences && _allHiddenStates != null)
        {
            // Each hidden state is [batchSize, hiddenSize]
            // Concatenate along axis 1, then reshape to [batchSize, sequenceLength, hiddenSize]
            output = Engine.Reshape(Engine.TensorConcatenate(_allHiddenStates.ToArray(), axis: 1), [batchSize, sequenceLength, _hiddenSize]);
        }
        else
        {
            output = currentHiddenState;
        }

        return RestoreOriginalOutputShape(output, sequenceLength);
    }

    /// <summary>
    /// True when the gates use the sigmoid and the candidate the tanh (the defaults), the activations the fused
    /// sequence op computes. A configured activation of another type, including a subclass, keeps the per-step loop.
    /// </summary>
    /// <summary>
    /// A copy of an inference hidden state that outlives the call that produced it.
    /// </summary>
    /// <remarks>
    /// An inference forward may run inside a tensor arena or a <see cref="TensorScope"/> that reclaims its tensors when
    /// the call ends, so a stateful layer carrying <paramref name="state"/> into its next call would read reclaimed
    /// memory. The copy is made outside both and without a tape, so it holds no graph history either.
    /// </remarks>
    private static Tensor<T> PersistState(Tensor<T> state)
    {
        using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
        using (TensorScope.Suspend())
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            return state.Clone();
        }
    }

    private bool UsesStandardGruActivations()
    {
        object? gate = (object?)_vectorRecurrentActivation ?? _recurrentActivation;
        object? candidate = (object?)_vectorActivation ?? _activation;
        return (gate is null || gate.GetType() == typeof(SigmoidActivation<T>))
            && (candidate is null || candidate.GetType() == typeof(TanhActivation<T>));
    }

    /// <summary>Restores the caller's leading dimensions (any-rank input) and the 1-D output of a 2-D input.</summary>
    private Tensor<T> RestoreOriginalOutputShape(Tensor<T> output, int sequenceLength)
    {
        // Restore original batch dimensions for any-rank support
        if (_originalInputShape != null && _originalInputShape.Length > 3)
        {
            int[] newShape;
            if (_returnSequences)
            {
                // Output shape: [...leadingDims, sequenceLength, hiddenSize]
                newShape = new int[_originalInputShape.Length];
                for (int d = 0; d < _originalInputShape.Length - 2; d++)
                    newShape[d] = _originalInputShape[d];
                newShape[_originalInputShape.Length - 2] = sequenceLength;
                newShape[_originalInputShape.Length - 1] = _hiddenSize;
            }
            else
            {
                // Output shape: [...leadingDims, hiddenSize]
                newShape = new int[_originalInputShape.Length - 1];
                for (int d = 0; d < _originalInputShape.Length - 2; d++)
                    newShape[d] = _originalInputShape[d];
                newShape[_originalInputShape.Length - 2] = _hiddenSize;
            }
            output = Engine.Reshape(output, newShape);
        }
        else if (_originalInputShape != null && _originalInputShape.Length == 2 && !_returnSequences)
        {
            // 2D input -> 1D output (remove batch dim)
            output = Engine.Reshape(output, [_hiddenSize]);
        }

        return output;
    }

    /// <summary>
    /// Applies the appropriate activation function to the input tensor.
    /// </summary>
    /// <param name="input">The input tensor to activate.</param>
    /// <param name="isRecurrent">If <c>true</c>, applies the recurrent activation function; otherwise, applies the regular activation function.</param>
    /// <returns>The activated tensor.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no activation function is specified.</exception>
    /// <remarks>
    /// <para>
    /// This method applies either the recurrent activation function (for gates) or the regular activation function
    /// (for the candidate hidden state) to the input tensor. It supports both element-wise and vector activation functions.
    /// </para>
    /// <para><b>For Beginners:</b> This method applies the appropriate "shaping function" to the values.
    /// 
    /// Depending on what's being processed:
    /// - For gates (update and reset), it uses the recurrent activation (usually sigmoid)
    /// - For new information (candidate hidden state), it uses the regular activation (usually tanh)
    /// 
    /// This helps shape the values into the right ranges:
    /// - Gates need to be between 0 and 1 (like percentages)
    /// - New information is often kept between -1 and 1 for stability
    /// </para>
    /// </remarks>
    /// <summary>
    /// Applies a gate/candidate activation through tape-connected engine ops so the
    /// GRU recurrence stays on the autodiff graph (the legacy scalar path used
    /// <c>input.Transform</c>, which detaches gradients). Vector activations dispatch
    /// through the engine via <see cref="ActivationHelper"/>; scalar activations map
    /// to their engine op, defaulting to the GRU's paper-standard sigmoid (gates) /
    /// tanh (candidate) when the configured activation has no direct engine mapping.
    /// </summary>
    private Tensor<T> ActivateTape(
        Tensor<T> input,
        IVectorActivationFunction<T>? vectorActivation,
        IActivationFunction<T>? scalarActivation,
        bool gate)
    {
        // Delegate to the central ActivationHelper dispatch (tape-connected engine
        // ops for known activations, polymorphic fallback otherwise) — the GRU does
        // not re-implement the activation→engine mapping. When no activation is
        // configured, fall back to the paper-standard GRU defaults (Cho et al. 2014):
        // sigmoid for the update/reset gates, tanh for the candidate state.
        if (vectorActivation != null)
            return ActivationHelper.ApplyActivation(vectorActivation, input, Engine);
        if (scalarActivation != null)
            return ActivationHelper.ApplyActivation(scalarActivation, input, Engine);
        return gate ? Engine.Sigmoid(input) : Engine.Tanh(input);
    }

    private Tensor<T> ApplyActivation(Tensor<T> input, bool isRecurrent)
    {
        if (isRecurrent)
        {
            if (_vectorRecurrentActivation != null)
            {
                // Use centralized ActivationHelper for optimized activation dispatch
                return ActivationHelper.ApplyActivation(_vectorRecurrentActivation, input, Engine);
            }
            else if (_recurrentActivation != null)
            {
                return input.Transform((x, _) => _recurrentActivation.Activate(x));
            }
        }
        else
        {
            if (_vectorActivation != null)
            {
                // Use centralized ActivationHelper for optimized activation dispatch
                return ActivationHelper.ApplyActivation(_vectorActivation, input, Engine);
            }
            else if (_activation != null)
            {
                return input.Transform((x, _) => _activation.Activate(x));
            }
        }

        throw new InvalidOperationException("No activation function specified");
    }

    /// <summary>
    /// Computes a gate activation for the GRU layer.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <param name="hidden">The hidden state tensor.</param>
    /// <param name="W">The input weight matrix.</param>
    /// <param name="U">The hidden state weight matrix.</param>
    /// <param name="b">The bias vector.</param>
    /// <param name="isRecurrent">If true, applies recurrent activation; otherwise, applies regular activation.</param>
    /// <returns>The computed gate activation.</returns>
    private Tensor<T> ComputeGate(Tensor<T> input, Tensor<T> hidden, Tensor<T> W, Tensor<T> U, Tensor<T> b, bool isRecurrent)
    {
        // W is [hiddenSize, inputSize], U is [hiddenSize, hiddenSize]
        // input is [batch, inputSize], hidden is [batch, hiddenSize]
        // Need to transpose to get [inputSize, hiddenSize] and [hiddenSize, hiddenSize]
        var WT = Engine.TensorTranspose(W);
        var UT = Engine.TensorTranspose(U);
        var gate = Engine.TensorAdd(Engine.TensorAdd(Engine.TensorMatMul(input, WT), Engine.TensorMatMul(hidden, UT)), b);
        return ApplyActivation(gate, isRecurrent);
    }

    private Tensor<T>? _WzVelocity, _WrVelocity, _WhVelocity, _UzVelocity, _UrVelocity, _UhVelocity;
    private Tensor<T>? _bzVelocity, _brVelocity, _bhVelocity;

    /// <summary>
    /// Updates the parameters of the layer using the calculated gradients.
    /// </summary>
    /// <param name="learningRate">The learning rate to use for the parameter updates.</param>
    /// <exception cref="InvalidOperationException">Thrown when Backward has not been called before UpdateParameters.</exception>
    /// <remarks>
    /// <para>
    /// This method updates all the weight matrices and bias vectors of the GRU layer based on the gradients
    /// calculated during the backward pass. The learning rate controls the size of the parameter updates.
    /// This is typically called after the backward pass during training.
    /// </para>
    /// <para><b>For Beginners:</b> This method updates the layer's internal values during training.
    /// 
    /// When updating parameters:
    /// - All weights and biases are adjusted to reduce prediction errors
    /// - The learning rate controls how big each update step is
    /// - Smaller learning rates mean slower but more stable learning
    /// - Larger learning rates mean faster but potentially unstable learning
    /// 
    /// This is how the layer "learns" from data over time, gradually improving
    /// its ability to understand and predict sequences.
    /// </para>
    /// </remarks>
    public override void UpdateParameters(T learningRate)
    {
        if (_dWz == null || _dWr == null || _dWh == null ||
            _dUz == null || _dUr == null || _dUh == null ||
            _dbz == null || _dbr == null || _dbh == null)
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");

        if (Engine is DirectGpuTensorEngine gpuEngine)
        {
            float lr = (float)NumOps.ToDouble(learningRate);

            if (_WzVelocity == null)
            {
                _WzVelocity = new Tensor<T>(_Wz._shape); _WzVelocity.Fill(NumOps.Zero); gpuEngine.RegisterPersistentTensor(_WzVelocity, PersistentTensorRole.OptimizerState);
                _WrVelocity = new Tensor<T>(_Wr._shape); _WrVelocity.Fill(NumOps.Zero); gpuEngine.RegisterPersistentTensor(_WrVelocity, PersistentTensorRole.OptimizerState);
                _WhVelocity = new Tensor<T>(_Wh._shape); _WhVelocity.Fill(NumOps.Zero); gpuEngine.RegisterPersistentTensor(_WhVelocity, PersistentTensorRole.OptimizerState);
                _UzVelocity = new Tensor<T>(_Uz._shape); _UzVelocity.Fill(NumOps.Zero); gpuEngine.RegisterPersistentTensor(_UzVelocity, PersistentTensorRole.OptimizerState);
                _UrVelocity = new Tensor<T>(_Ur._shape); _UrVelocity.Fill(NumOps.Zero); gpuEngine.RegisterPersistentTensor(_UrVelocity, PersistentTensorRole.OptimizerState);
                _UhVelocity = new Tensor<T>(_Uh._shape); _UhVelocity.Fill(NumOps.Zero); gpuEngine.RegisterPersistentTensor(_UhVelocity, PersistentTensorRole.OptimizerState);
                _bzVelocity = new Tensor<T>(_bz._shape); _bzVelocity.Fill(NumOps.Zero); gpuEngine.RegisterPersistentTensor(_bzVelocity, PersistentTensorRole.OptimizerState);
                _brVelocity = new Tensor<T>(_br._shape); _brVelocity.Fill(NumOps.Zero); gpuEngine.RegisterPersistentTensor(_brVelocity, PersistentTensorRole.OptimizerState);
                _bhVelocity = new Tensor<T>(_bh._shape); _bhVelocity.Fill(NumOps.Zero); gpuEngine.RegisterPersistentTensor(_bhVelocity, PersistentTensorRole.OptimizerState);
            }

            gpuEngine.SgdMomentumUpdateGpu(_Wz, _dWz, _WzVelocity, lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_Wr, _dWr, (_WrVelocity ?? throw new InvalidOperationException("_WrVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_Wh, _dWh, (_WhVelocity ?? throw new InvalidOperationException("_WhVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_Uz, _dUz, (_UzVelocity ?? throw new InvalidOperationException("_UzVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_Ur, _dUr, (_UrVelocity ?? throw new InvalidOperationException("_UrVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_Uh, _dUh, (_UhVelocity ?? throw new InvalidOperationException("_UhVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_bz, _dbz, (_bzVelocity ?? throw new InvalidOperationException("_bzVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_br, _dbr, (_brVelocity ?? throw new InvalidOperationException("_brVelocity is null where it is required.")), lr, 0.0f, 0.0f);
            gpuEngine.SgdMomentumUpdateGpu(_bh, _dbh, (_bhVelocity ?? throw new InvalidOperationException("_bhVelocity is null where it is required.")), lr, 0.0f, 0.0f);
        }
        else
        {
            // Use Engine operations for parameter updates
            var scaledWz = Engine.TensorMultiplyScalar(_dWz, learningRate);
            var scaledWr = Engine.TensorMultiplyScalar(_dWr, learningRate);
            var scaledWh = Engine.TensorMultiplyScalar(_dWh, learningRate);
            var scaledUz = Engine.TensorMultiplyScalar(_dUz, learningRate);
            var scaledUr = Engine.TensorMultiplyScalar(_dUr, learningRate);
            var scaledUh = Engine.TensorMultiplyScalar(_dUh, learningRate);
            var scaledBz = Engine.TensorMultiplyScalar(_dbz, learningRate);
            var scaledBr = Engine.TensorMultiplyScalar(_dbr, learningRate);
            var scaledBh = Engine.TensorMultiplyScalar(_dbh, learningRate);

            Engine.TensorSubtractInPlace(_Wz, scaledWz);
            Engine.TensorSubtractInPlace(_Wr, scaledWr);
            Engine.TensorSubtractInPlace(_Wh, scaledWh);
            Engine.TensorSubtractInPlace(_Uz, scaledUz);
            Engine.TensorSubtractInPlace(_Ur, scaledUr);
            Engine.TensorSubtractInPlace(_Uh, scaledUh);
            Engine.TensorSubtractInPlace(_bz, scaledBz);
            Engine.TensorSubtractInPlace(_br, scaledBr);
            Engine.TensorSubtractInPlace(_bh, scaledBh);

            Engine.InvalidatePersistentTensor(_Wz);
            Engine.InvalidatePersistentTensor(_Wr);
            Engine.InvalidatePersistentTensor(_Wh);
            Engine.InvalidatePersistentTensor(_Uz);
            Engine.InvalidatePersistentTensor(_Ur);
            Engine.InvalidatePersistentTensor(_Uh);
            Engine.InvalidatePersistentTensor(_bz);
            Engine.InvalidatePersistentTensor(_br);
            Engine.InvalidatePersistentTensor(_bh);
        }

        // Invalidate stacked weight buffers since weights have been modified
        InvalidateGpuStackedWeights();
    }

    /// <summary>
    /// Updates the parameters of the layer with the given vector of parameter values.
    /// </summary>
    /// <param name="parameters">A vector containing all parameters to set.</param>
    /// <remarks>
    /// <para>
    /// This method sets all the weight matrices and bias vectors of the GRU layer from a single vector of parameters.
    /// The parameters are arranged in the following order: Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh.
    /// </para>
    /// <para><b>For Beginners:</b> This method lets you directly set all the learnable values in the layer.
    /// 
    /// The parameters vector contains all weights and biases in a specific order:
    /// 1. Weights for input to update gate (Wz)
    /// 2. Weights for input to reset gate (Wr)
    /// 3. Weights for input to candidate hidden state (Wh)
    /// 4. Weights for hidden state to update gate (Uz)
    /// 5. Weights for hidden state to reset gate (Ur)
    /// 6. Weights for hidden state to candidate hidden state (Uh)
    /// 7. Biases for update gate (bz)
    /// 8. Biases for reset gate (br)
    /// 9. Biases for candidate hidden state (bh)
    /// 
    /// This is useful for:
    /// - Loading a previously saved model
    /// - Transferring parameters from another model
    /// - Setting specific parameter values for testing
    /// </para>
    /// </remarks>
    public override void UpdateParameters(Vector<T> parameters)
    {
        if (parameters is null)
            throw new ArgumentNullException(nameof(parameters));

        if (DeferredParameterPayloadLength != 0 || (!_isInitialized && parameters.Length > 0))
        {
            SetParameters(parameters);
            return;
        }

        bool allEmpty = _Wz.Length == 0 && _Wr.Length == 0 && _Wh.Length == 0
            && _Uz.Length == 0 && _Ur.Length == 0 && _Uh.Length == 0
            && _bz.Length == 0 && _br.Length == 0 && _bh.Length == 0 && _bu.Length == 0;
        if (parameters.Length == 0 && allEmpty)
        {
            return;
        }

        int inputWeightSize = _hiddenSize * _inputSize;
        int hiddenWeightSize = _hiddenSize * _hiddenSize;
        int biasSize = _hiddenSize;
        int expectedLength = 3 * inputWeightSize + 3 * hiddenWeightSize + BiasesPerUnit * biasSize;
        if (parameters.Length != expectedLength)
        {
            throw new ArgumentException(
                $"Expected {expectedLength} parameters for GRULayer, got {parameters.Length}.",
                nameof(parameters));
        }

        ReadOnlySpan<T> src = parameters.AsSpan();
        int idx = 0;

        static void CopyInto(ReadOnlySpan<T> source, ref int offset, int count, Tensor<T> target, IEngine engine)
        {
            if (count <= 0) return;
            source.Slice(offset, count).CopyTo(target.AsWritableSpan());
            target.IncrementVersion();
            engine.InvalidatePersistentTensor(target);
            offset += count;
        }

        CopyInto(src, ref idx, inputWeightSize, _Wz, Engine);
        CopyInto(src, ref idx, inputWeightSize, _Wr, Engine);
        CopyInto(src, ref idx, inputWeightSize, _Wh, Engine);
        CopyInto(src, ref idx, hiddenWeightSize, _Uz, Engine);
        CopyInto(src, ref idx, hiddenWeightSize, _Ur, Engine);
        CopyInto(src, ref idx, hiddenWeightSize, _Uh, Engine);
        CopyInto(src, ref idx, biasSize, _bz, Engine);
        CopyInto(src, ref idx, biasSize, _br, Engine);
        CopyInto(src, ref idx, biasSize, _bh, Engine);
        if (_recurrentBias) CopyInto(src, ref idx, biasSize, _bu, Engine);

        InvalidateGpuStackedWeights();
        InvalidateDerivedParameterCaches();
        BumpParameterEpoch();
    }

    /// <summary>
    /// Gets all trainable parameters of the layer as a single vector.
    /// </summary>
    /// <returns>A vector containing all trainable parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method retrieves all trainable parameters (weights and biases) and combines them into a single vector.
    /// The parameters are arranged in the following order: Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh.
    /// This is useful for optimization algorithms that operate on all parameters at once, or for
    /// saving and loading model weights.
    /// </para>
    /// <para><b>For Beginners:</b> This method collects all the learnable values from the layer.
    /// 
    /// It gathers all parameters in this specific order:
    /// 1. Weights for input to update gate (Wz)
    /// 2. Weights for input to reset gate (Wr)
    /// 3. Weights for input to candidate hidden state (Wh)
    /// 4. Weights for hidden state to update gate (Uz)
    /// 5. Weights for hidden state to reset gate (Ur)
    /// 6. Weights for hidden state to candidate hidden state (Uh)
    /// 7. Biases for update gate (bz)
    /// 8. Biases for reset gate (br)
    /// 9. Biases for candidate hidden state (bh)
    /// 
    /// This is useful for:
    /// - Saving the model to disk
    /// - Loading parameters from a previously trained model
    /// - Advanced optimization techniques that need access to all parameters
    /// </para>
    /// </remarks>
    /// <summary>
    /// Returns metadata for serialization including ReturnSequences flag.
    /// </summary>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["HiddenSize"] = _hiddenSize.ToString();
        metadata["ReturnSequences"] = _returnSequences.ToString();
        metadata["ResetAfter"] = _resetAfter.ToString();
        metadata["RecurrentBias"] = _recurrentBias.ToString();
        // Persist the gate (recurrent) activation so deserialization restores it exactly. The base
        // GetMetadata only records the candidate/scalar activation; without this, a non-default gate
        // activation would be lost on a serialize/clone round-trip.
        if (_recurrentActivation is not null)
            metadata["RecurrentActivationType"] =
                _recurrentActivation.GetType().AssemblyQualifiedName
                ?? _recurrentActivation.GetType().FullName
                ?? string.Empty;
        return metadata;
    }

    private void MaterializeParameterStorageFor(int parameterLength)
    {
        int expectedLength = CheckedParameterCountFor(_inputSize);
        bool storageMatches =
            _inputSize > 0 &&
            expectedLength == parameterLength &&
            _Wz.Length == _hiddenSize * _inputSize &&
            _Wr.Length == _hiddenSize * _inputSize &&
            _Wh.Length == _hiddenSize * _inputSize &&
            _Uz.Length == _hiddenSize * _hiddenSize &&
            _Ur.Length == _hiddenSize * _hiddenSize &&
            _Uh.Length == _hiddenSize * _hiddenSize &&
            _bz.Length == _hiddenSize &&
            _br.Length == _hiddenSize &&
            _bh.Length == _hiddenSize &&
            _bu.Length == (_recurrentBias ? _hiddenSize : 0);

        if (storageMatches)
            return;

        int inferredInputSize = InferInputSizeFromParameterLength(parameterLength);
        ReplaceParameterStorage(inferredInputSize);
    }

    private int InferInputSizeFromParameterLength(int parameterLength)
    {
        if (_hiddenSize <= 0)
        {
            throw new ArgumentException(
                $"Cannot load GRU parameters with invalid hiddenSize={_hiddenSize}.",
                nameof(parameterLength));
        }

        long perInput = 3L * _hiddenSize;
        long forInputs = parameterLength - (3L * _hiddenSize * _hiddenSize) - ((long)BiasesPerUnit * _hiddenSize);
        if (forInputs <= 0 || forInputs % perInput != 0)
        {
            throw new ArgumentException(
                $"Parameter vector length {parameterLength} does not match a GRU layout for hiddenSize={_hiddenSize}. " +
                $"Expected hiddenSize * (3 * inputSize + 3 * hiddenSize + {BiasesPerUnit}) parameters.",
                nameof(parameterLength));
        }

        int inputSize = (int)(forInputs / perInput);
        if (inputSize <= 0 || CheckedParameterCountFor(inputSize) != parameterLength)
        {
            throw new ArgumentException(
                $"Parameter vector length {parameterLength} does not describe a valid GRU inputSize for hiddenSize={_hiddenSize}.",
                nameof(parameterLength));
        }

        return inputSize;
    }

    private int BiasesPerUnit => _recurrentBias ? 4 : 3;

    private int CheckedParameterCountFor(int inputSize)
    {
        if (inputSize <= 0 || _hiddenSize <= 0)
            return 0;

        long count = (long)_hiddenSize * inputSize * 3 +
                     (long)_hiddenSize * _hiddenSize * 3 +
                     (long)_hiddenSize * BiasesPerUnit;
        if (count > int.MaxValue)
        {
            throw new InvalidOperationException(
                $"GRU parameter count {count} exceeds the maximum supported vector length.");
        }

        return (int)count;
    }

    private void ReplaceParameterStorage(int inputSize)
    {
        ClearRegisteredParameters();

        _inputSize = inputSize;
        _Wz = AllocateLazyWeight([_hiddenSize, _inputSize]);
        _Wr = AllocateLazyWeight([_hiddenSize, _inputSize]);
        _Wh = AllocateLazyWeight([_hiddenSize, _inputSize]);
        _Uz = AllocateLazyWeight([_hiddenSize, _hiddenSize]);
        _Ur = AllocateLazyWeight([_hiddenSize, _hiddenSize]);
        _Uh = AllocateLazyWeight([_hiddenSize, _hiddenSize]);
        _bz = AllocateLazyWeight([_hiddenSize]);
        _br = AllocateLazyWeight([_hiddenSize]);
        _bh = AllocateLazyWeight([_hiddenSize]);
        if (_recurrentBias) _bu = AllocateLazyWeight([_hiddenSize]);

        RegisterTrainableParameter(_Wz, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_Wr, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_Wh, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_Uz, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_Ur, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_Uh, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bz, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_br, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_bh, PersistentTensorRole.Biases);
        if (_recurrentBias) RegisterTrainableParameter(_bu, PersistentTensorRole.Biases);

        _isInitialized = true;
        InvalidateGpuStackedWeights();
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _dWz = null; _dWr = null; _dWh = null;
        _dUz = null; _dUr = null; _dUh = null;
        _dbz = null; _dbr = null; _dbh = null;
    }

    /// <summary>
    /// Resets the internal state of the layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method resets the internal state of the layer, clearing cached values from forward and backward passes.
    /// This includes the last input, hidden state, activation values, and all hidden states if returning sequences.
    /// </para>
    /// <para><b>For Beginners:</b> This method clears the layer's memory to start fresh.
    /// 
    /// When resetting the state:
    /// - The hidden state (memory) is cleared
    /// - All stored information about previous inputs is removed
    /// - All gate activations are reset
    /// 
    /// This is important for:
    /// - Processing a new, unrelated sequence
    /// - Preventing information from one sequence affecting another
    /// - Starting a new training episode
    /// 
    /// For example, if you've processed one sentence and want to start with a new sentence,
    /// you should reset the state to prevent the new sentence from being influenced by the previous one.
    /// </para>
    /// </remarks>
    public override void ResetState()
    {
        _lastInput = null;
        _lastHiddenState = null;
        _lastZ = null;
        _lastR = null;
        _lastH = null;
        _allHiddenStates = null;
    }

    /// <summary>
    /// Applies the derivative of the appropriate activation function to the input tensor.
    /// </summary>
    /// <param name="input">The input tensor to apply the derivative to.</param>
    /// <param name="isRecurrent">If <c>true</c>, applies the derivative of the recurrent activation function; otherwise, applies the derivative of the regular activation function.</param>
    /// <returns>The tensor with the activation derivative applied.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no activation function is specified.</exception>
    /// <remarks>
    /// <para>
    /// This method applies the derivative of either the recurrent activation function (for gates) or the regular
    /// activation function (for the candidate hidden state) to the input tensor. This is used during the backward
    /// pass to calculate gradients. It supports both element-wise and vector activation functions.
    /// </para>
    /// <para><b>For Beginners:</b> This method calculates how sensitive the activation function is to changes.
    ///
    /// During backpropagation (learning):
    /// - We need to know how much a small change in input affects the output
    /// - This method calculates that sensitivity for either the gate functions or the main activation
    /// - It's a crucial part of the math that allows neural networks to learn
    ///
    /// Think of it as measuring the "slope" of the activation function at each point,
    /// which tells us how to adjust the parameters to improve the network's performance.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyActivationDerivative(Tensor<T> input, bool isRecurrent)
    {
        if (isRecurrent)
        {
            if (_vectorRecurrentActivation != null)
                return _vectorRecurrentActivation.Derivative(input);
            else if (_recurrentActivation != null)
                return input.Transform((x, _) => _recurrentActivation.Derivative(x));
        }
        else
        {
            if (_vectorActivation != null)
                return _vectorActivation.Derivative(input);
            else if (_activation != null)
                return input.Transform((x, _) => _activation.Derivative(x));
        }

        throw new InvalidOperationException("No activation function specified.");
    }

    /// <summary>
    /// Broadcasts a 1D tensor across the batch dimension.
    /// </summary>
    /// <param name="vector">The 1D tensor to broadcast.</param>
    /// <param name="batchSize">The batch size to broadcast to.</param>
    /// <returns>A 2D tensor with the vector broadcast across rows.</returns>
    private Tensor<T> BroadcastVector(Tensor<T> vector, int batchSize)
    {
        // Use Engine.TensorTile to broadcast the vector across the batch dimension
        // First reshape vector from [length] to [1, length], then tile along first axis
        var reshapedVector = vector.Reshape([1, vector.Length]);
        return Engine.TensorTile(reshapedVector, [batchSize, 1]);
    }

    /// <summary>
    /// Creates a tensor of ones with the same shape as the input tensor.
    /// </summary>
    private Tensor<T> CreateOnesLike(Tensor<T> tensor)
    {
        var ones = new Tensor<T>(tensor._shape);
        ones.Fill(NumOps.One);
        return ones;
    }

    /// <summary>
    /// Invalidates and disposes the stacked GPU weight buffers.
    /// Call this after any weight modification (CPU or GPU side) to ensure
    /// PrepareStackedWeightsForGpu will rebuild the stacked buffers.
    /// </summary>
    private void InvalidateGpuStackedWeights()
    {
        _gpuStackedWeightsIh?.Dispose();
        _gpuStackedWeightsIh = null;
        _gpuStackedWeightsHh?.Dispose();
        _gpuStackedWeightsHh = null;
        _gpuStackedBiasIh?.Dispose();
        _gpuStackedBiasIh = null;
        _gpuStackedBiasHh?.Dispose();
        _gpuStackedBiasHh = null;
        // The host stacks key on each gate tensor's identity and version, which these writers also change; dropping
        // them here covers a writer that does not.
        _stackedWeightsIhCache.Invalidate();
        _stackedWeightsHhCache.Invalidate();
        _stackedBiasCache.Invalidate();
        _stackedRecurrentBiasCache.Invalidate();
    }

    // Stacks per-gate tensors in r, z, n order along the gate axis.
    private static Tensor<T> ConcatGates(IEngine engine, Tensor<T>[] gates) => engine.TensorConcatenate(gates, axis: 0);

    /// <summary>
    /// Extracts per-gate gradients from stacked gradient buffers after fused backward kernel.
    /// </summary>
    private void UnstackGradients(
        IDirectGpuBackend backend,
        IGpuBuffer stackedGradIh, IGpuBuffer stackedGradHh, IGpuBuffer stackedGradBias,
        out float[] dWr, out float[] dWz, out float[] dWh,
        out float[] dUr, out float[] dUz, out float[] dUh,
        out float[] dBr, out float[] dBz, out float[] dBh)
    {
        int weightsIhSize = 3 * _hiddenSize * _inputSize;
        int weightsHhSize = 3 * _hiddenSize * _hiddenSize;
        int biasSize = 3 * _hiddenSize;

        var stackedIh = new float[weightsIhSize];
        var stackedHh = new float[weightsHhSize];
        var stackedBias = new float[biasSize];

        backend.DownloadBuffer(stackedGradIh, stackedIh);
        backend.DownloadBuffer(stackedGradHh, stackedHh);
        backend.DownloadBuffer(stackedGradBias, stackedBias);

        // Extract per-gate gradients from stacked format (r, z, n order)
        dWr = new float[_hiddenSize * _inputSize];
        dWz = new float[_hiddenSize * _inputSize];
        dWh = new float[_hiddenSize * _inputSize];

        Array.Copy(stackedIh, 0, dWr, 0, _hiddenSize * _inputSize);
        Array.Copy(stackedIh, _hiddenSize * _inputSize, dWz, 0, _hiddenSize * _inputSize);
        Array.Copy(stackedIh, 2 * _hiddenSize * _inputSize, dWh, 0, _hiddenSize * _inputSize);

        dUr = new float[_hiddenSize * _hiddenSize];
        dUz = new float[_hiddenSize * _hiddenSize];
        dUh = new float[_hiddenSize * _hiddenSize];

        Array.Copy(stackedHh, 0, dUr, 0, _hiddenSize * _hiddenSize);
        Array.Copy(stackedHh, _hiddenSize * _hiddenSize, dUz, 0, _hiddenSize * _hiddenSize);
        Array.Copy(stackedHh, 2 * _hiddenSize * _hiddenSize, dUh, 0, _hiddenSize * _hiddenSize);

        dBr = new float[_hiddenSize];
        dBz = new float[_hiddenSize];
        dBh = new float[_hiddenSize];

        Array.Copy(stackedBias, 0, dBr, 0, _hiddenSize);
        Array.Copy(stackedBias, _hiddenSize, dBz, 0, _hiddenSize);
        Array.Copy(stackedBias, 2 * _hiddenSize, dBh, 0, _hiddenSize);
    }

    /// <summary>
    /// GPU-resident parameter update with polymorphic optimizer support.
    /// Updates all weight tensors directly on GPU using the specified optimizer configuration.
    /// </summary>
    /// <param name="config">GPU optimizer configuration specifying the optimizer type and hyperparameters.</param>
    public override void UpdateParametersGpu(IGpuOptimizerConfig config)
    {
        if (Engine is not DirectGpuTensorEngine gpuEngine)
            throw new InvalidOperationException("UpdateParametersGpu requires DirectGpuTensorEngine.");

        var backend = gpuEngine.GetBackend() ?? throw new InvalidOperationException("GPU backend not available");

        if (_gpuWzGradient == null || _gpuWrGradient == null || _gpuWhGradient == null ||
            _gpuUzGradient == null || _gpuUrGradient == null || _gpuUhGradient == null ||
            _gpuBzGradient == null || _gpuBrGradient == null || _gpuBhGradient == null)
            throw new InvalidOperationException("BackwardGpu must be called before UpdateParametersGpu.");

        // Ensure GPU weight tensors exist
        _gpuWz ??= GpuTensorHelper.UploadToGpu<T>(backend, _Wz, GpuTensorRole.Weight);
        _gpuWr ??= GpuTensorHelper.UploadToGpu<T>(backend, _Wr, GpuTensorRole.Weight);
        _gpuWh ??= GpuTensorHelper.UploadToGpu<T>(backend, _Wh, GpuTensorRole.Weight);
        _gpuUz ??= GpuTensorHelper.UploadToGpu<T>(backend, _Uz, GpuTensorRole.Weight);
        _gpuUr ??= GpuTensorHelper.UploadToGpu<T>(backend, _Ur, GpuTensorRole.Weight);
        _gpuUh ??= GpuTensorHelper.UploadToGpu<T>(backend, _Uh, GpuTensorRole.Weight);
        _gpuBz ??= GpuTensorHelper.UploadToGpu<T>(backend, _bz, GpuTensorRole.Bias);
        _gpuBr ??= GpuTensorHelper.UploadToGpu<T>(backend, _br, GpuTensorRole.Bias);
        _gpuBh ??= GpuTensorHelper.UploadToGpu<T>(backend, _bh, GpuTensorRole.Bias);

        // Ensure optimizer state exists
        EnsureGruOptimizerState(config, backend);

        // Apply optimizer updates using polymorphic config
        var wzState = BuildGruOptimizerState("Wz");
        var wrState = BuildGruOptimizerState("Wr");
        var whState = BuildGruOptimizerState("Wh");
        var uzState = BuildGruOptimizerState("Uz");
        var urState = BuildGruOptimizerState("Ur");
        var uhState = BuildGruOptimizerState("Uh");
        var bzState = BuildGruOptimizerState("bz");
        var brState = BuildGruOptimizerState("br");
        var bhState = BuildGruOptimizerState("bh");

        config.ApplyUpdate(backend, _gpuWz.Buffer, _gpuWzGradient.Buffer, wzState, _Wz.Length);
        config.ApplyUpdate(backend, _gpuWr.Buffer, _gpuWrGradient.Buffer, wrState, _Wr.Length);
        config.ApplyUpdate(backend, _gpuWh.Buffer, _gpuWhGradient.Buffer, whState, _Wh.Length);
        config.ApplyUpdate(backend, _gpuUz.Buffer, _gpuUzGradient.Buffer, uzState, _Uz.Length);
        config.ApplyUpdate(backend, _gpuUr.Buffer, _gpuUrGradient.Buffer, urState, _Ur.Length);
        config.ApplyUpdate(backend, _gpuUh.Buffer, _gpuUhGradient.Buffer, uhState, _Uh.Length);
        config.ApplyUpdate(backend, _gpuBz.Buffer, _gpuBzGradient.Buffer, bzState, _bz.Length);
        config.ApplyUpdate(backend, _gpuBr.Buffer, _gpuBrGradient.Buffer, brState, _br.Length);
        config.ApplyUpdate(backend, _gpuBh.Buffer, _gpuBhGradient.Buffer, bhState, _bh.Length);

        // Invalidate stacked weight buffers since individual weights have been modified
        InvalidateGpuStackedWeights();
    }

    /// <summary>
    /// Ensures optimizer state tensors are allocated for the given optimizer type.
    /// </summary>
    private void EnsureGruOptimizerState(IGpuOptimizerConfig config, IDirectGpuBackend backend)
    {
        var optimizerType = config.OptimizerType;

        if (optimizerType == GpuOptimizerType.Sgd || optimizerType == GpuOptimizerType.Nag || optimizerType == GpuOptimizerType.Lars)
        {
            // Velocity tensors for momentum-based optimizers
            var inputWeightSize = _hiddenSize * _inputSize;
            var hiddenWeightSize = _hiddenSize * _hiddenSize;
            var biasSize = _hiddenSize;
            _gpuWzVelocity ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([inputWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuWrVelocity ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([inputWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuWhVelocity ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([inputWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuUzVelocity ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([hiddenWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuUrVelocity ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([hiddenWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuUhVelocity ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([hiddenWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuBzVelocity ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([biasSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuBrVelocity ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([biasSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuBhVelocity ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([biasSize], NumOps.Zero), GpuTensorRole.OptimizerState);
        }
        else if (optimizerType == GpuOptimizerType.Adam || optimizerType == GpuOptimizerType.AdamW)
        {
            var inputWeightSize = _hiddenSize * _inputSize;
            var hiddenWeightSize = _hiddenSize * _hiddenSize;
            var biasSize = _hiddenSize;

            // First moment (M) tensors
            _gpuWzM ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([inputWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuWrM ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([inputWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuWhM ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([inputWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuUzM ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([hiddenWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuUrM ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([hiddenWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuUhM ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([hiddenWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuBzM ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([biasSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuBrM ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([biasSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuBhM ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([biasSize], NumOps.Zero), GpuTensorRole.OptimizerState);

            // Second moment (V) tensors
            _gpuWzV ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([inputWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuWrV ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([inputWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuWhV ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([inputWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuUzV ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([hiddenWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuUrV ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([hiddenWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuUhV ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([hiddenWeightSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuBzV ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([biasSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuBrV ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([biasSize], NumOps.Zero), GpuTensorRole.OptimizerState);
            _gpuBhV ??= GpuTensorHelper.UploadToGpu<T>(backend, Tensor<T>.CreateDefault([biasSize], NumOps.Zero), GpuTensorRole.OptimizerState);
        }
    }

    /// <summary>
    /// Builds optimizer state for a specific parameter tensor.
    /// </summary>
    private GpuOptimizerState BuildGruOptimizerState(string paramName)
    {
        return paramName switch
        {
            "Wz" => new GpuOptimizerState { Velocity = _gpuWzVelocity?.Buffer, M = _gpuWzM?.Buffer, V = _gpuWzV?.Buffer },
            "Wr" => new GpuOptimizerState { Velocity = _gpuWrVelocity?.Buffer, M = _gpuWrM?.Buffer, V = _gpuWrV?.Buffer },
            "Wh" => new GpuOptimizerState { Velocity = _gpuWhVelocity?.Buffer, M = _gpuWhM?.Buffer, V = _gpuWhV?.Buffer },
            "Uz" => new GpuOptimizerState { Velocity = _gpuUzVelocity?.Buffer, M = _gpuUzM?.Buffer, V = _gpuUzV?.Buffer },
            "Ur" => new GpuOptimizerState { Velocity = _gpuUrVelocity?.Buffer, M = _gpuUrM?.Buffer, V = _gpuUrV?.Buffer },
            "Uh" => new GpuOptimizerState { Velocity = _gpuUhVelocity?.Buffer, M = _gpuUhM?.Buffer, V = _gpuUhV?.Buffer },
            "bz" => new GpuOptimizerState { Velocity = _gpuBzVelocity?.Buffer, M = _gpuBzM?.Buffer, V = _gpuBzV?.Buffer },
            "br" => new GpuOptimizerState { Velocity = _gpuBrVelocity?.Buffer, M = _gpuBrM?.Buffer, V = _gpuBrV?.Buffer },
            "bh" => new GpuOptimizerState { Velocity = _gpuBhVelocity?.Buffer, M = _gpuBhM?.Buffer, V = _gpuBhV?.Buffer },
            _ => new GpuOptimizerState()
        };
    }
}
