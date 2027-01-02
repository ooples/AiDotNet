using AiDotNet.Helpers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Graph;
using AiDotNet.Memory;
using AiDotNet.Models.Parameters;
using AiDotNet.Serialization;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Represents the base class for all neural network layers, providing common functionality and interfaces.
/// </summary>
/// <remarks>
/// <para>
/// LayerBase is an abstract class that serves as the foundation for all neural network layers. It defines 
/// the common structure and functionality that all layers must implement, such as forward and backward 
/// propagation, parameter management, and activation functions. This class handles the core mechanics 
/// of layers in a neural network, allowing derived classes to focus on their specific implementations.
/// </para>
/// <para><b>For Beginners:</b> This is the blueprint that all neural network layers follow.
/// 
/// Think of LayerBase as the common foundation that all layers are built upon:
/// - It defines what every layer must be able to do (process data forward and backward)
/// - It provides shared tools that all layers can use (like activation functions)
/// - It manages the shapes of data flowing in and out of layers
/// - It handles saving and loading layer parameters
/// 
/// All specific layer types (like convolutional, dense, etc.) inherit from this class,
/// which ensures they all work together consistently in a neural network.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
public abstract class LayerBase<T> : ILayer<T>, ITrainableLayer<T>, IParameterSource<T>,
    IParameterLayoutSource, IParameterChunkSource<T>, IParameterSurfaceLifecycle,
    IUpstreamBiasRedundancy, AiDotNet.Interfaces.ICloneable<LayerBase<T>>,
    AiDotNet.Models.IConfigurationCloneable, INestedLayerState, IDisposable
{
    /// <summary>
    /// Counter for generating unique instance IDs across all layer instances.
    /// </summary>
    private static int _instanceCounter;

    /// <summary>
    /// The unique instance ID for this layer, used to distinguish multiple instances of the same layer type.
    /// </summary>
    private readonly int _instanceId;

    /// <summary>
    /// Gets the global execution engine for vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Per-layer workspace for zero-allocation forward passes.
    /// Layers that want arena-based allocation create this in their constructor
    /// and declare buffer shapes. See <see cref="AiDotNet.Memory.LayerWorkspace{T}"/>.
    /// </summary>
    private protected LayerWorkspace<T>? Workspace { get; set; }

    /// <summary>
    /// Gets the element-wise activation function for this layer, if specified.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The scalar activation function applies to individual values in the layer's output tensor.
    /// Common activation functions include ReLU, Sigmoid, and Tanh.
    /// </para>
    /// <para><b>For Beginners:</b> This is the function that adds non-linearity to each value individually.
    /// 
    /// Activation functions:
    /// - Add non-linearity, helping the network learn complex patterns
    /// - Process each number one at a time
    /// - Transform values into more useful ranges (like 0 to 1, or -1 to 1)
    /// 
    /// For example, ReLU turns all negative values to zero while keeping positive values unchanged.
    /// Without activation functions, neural networks couldn't learn complex patterns.
    /// </para>
    /// </remarks>
    public IActivationFunction<T>? ScalarActivation { get; private set; }

    /// <summary>
    /// Gets the vector activation function for this layer, if specified.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The vector activation function applies to entire vectors in the layer's output tensor.
    /// This can capture dependencies between different elements of the vectors, such as in Softmax.
    /// </para>
    /// <para><b>For Beginners:</b> This is a more advanced function that processes groups of values together.
    /// 
    /// Vector activation functions:
    /// - Process entire groups of numbers together, not just one at a time
    /// - Can capture relationships between different features
    /// - Are used for special purposes like classification (Softmax)
    /// 
    /// For example, Softmax turns a vector of numbers into probabilities that sum to 1,
    /// which is useful for classifying inputs into categories.
    /// </para>
    /// </remarks>
    public IVectorActivationFunction<T>? VectorActivation { get; private set; }

    /// <summary>
    /// Gets a value indicating whether this layer uses a vector activation function.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property indicates whether the layer is using a vector activation function or an element-wise
    /// activation function. It is used to determine which type of activation to apply during forward and
    /// backward passes.
    /// </para>
    /// <para><b>For Beginners:</b> This tells the layer which type of activation function to use.
    /// 
    /// It's like a switch that determines:
    /// - Whether to process values one by one (scalar activation)
    /// - Or to process groups of values together (vector activation)
    /// 
    /// This helps the layer know which method to use when applying activations.
    /// </para>
    /// </remarks>
    protected bool UsingVectorActivation { get; }

    /// <summary>
    /// Gets the numeric operations provider for type T.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property provides access to numeric operations (like addition, multiplication, etc.) that work
    /// with the generic type T. This allows the layer to perform mathematical operations regardless of
    /// whether T is float, double, or another numeric type.
    /// </para>
    /// <para><b>For Beginners:</b> This is a toolkit for math operations that works with different number types.
    /// 
    /// It provides:
    /// - Basic math operations (add, subtract, multiply, etc.)
    /// - Ways to convert between different number formats
    /// - Special math functions needed by neural networks
    /// 
    /// This allows the layer to work with different types of numbers (float, double, etc.)
    /// without needing different code for each type.
    /// </para>
    /// </remarks>
    protected INumericOperations<T> NumOps => MathHelper.GetNumericOperations<T>();
    /// <summary>
    /// A tensor of N(0, <paramref name="std"/>^2) draws from <paramref name="random"/>, for layers whose
    /// paper initialises a weight from a normal distribution.
    /// </summary>
    /// <remarks>
    /// Box-Muller, one cosine draw per element: <c>u1 = 1 - U</c> (which keeps the log finite), then
    /// <c>u2 = U</c>. Pass the layer's seeded stream, usually <see cref="LayerInitializationSeedScope.NextRandom"/>,
    /// so an architecture seed reproduces the weights.
    /// </remarks>
    protected Tensor<T> NormalTensor(int[] shape, double std, Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        var tensor = new Tensor<T>(shape);
        ConversionsHelper.FillFromSamples(tensor.AsWritableSpan(), () =>
        {
            double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2) * std;
        });
        return tensor;
    }

    /// <summary>
    /// Gets the thread-safe random number generator.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property provides access to the centralized thread-safe random number generator,
    /// which is used for initializing weights and other parameters that require randomization.
    /// </para>
    /// <para><b>For Beginners:</b> This provides random numbers for initializing the layer.
    ///
    /// Random numbers are needed to:
    /// - Set starting values for weights and biases
    /// - Add randomness to avoid symmetry problems
    /// - Help the network learn diverse patterns
    ///
    /// Good initialization with proper randomness is important for neural networks to learn effectively.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// An explicitly seeded layer owns its random stream. Returning the process-shared stream here
    /// made every derived layer that correctly used this base facility silently ignore
    /// <see cref="RandomSeed"/>; FlashAttentionLayer was the first generated invariant to expose it,
    /// but the defect affected every direct <c>Random.Next*</c> initialization path. Unseeded layers
    /// retain the existing thread-local production stream and pay no additional allocation.
    /// </remarks>
    protected Random Random => RandomSeed.HasValue
        ? _seededRandom ??= RandomHelper.CreateSeededRandom(RandomSeed.Value)
        : RandomHelper.ThreadSafeRandom;

    /// <summary>
    /// The trainable parameters of this layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector contains all trainable parameters for the layer, such as weights and biases.
    /// The specific interpretation of these parameters depends on the layer type.
    /// </para>
    /// <para><b>For Beginners:</b> These are the values that the layer learns during training.
    /// 
    /// Parameters include:
    /// - Weights that determine how important each input is
    /// - Biases that provide a baseline or starting point
    /// - Other learnable values specific to certain layer types
    /// 
    /// During training, these values are adjusted to make the network's predictions better.
    /// </para>
    /// </remarks>
    protected Vector<T> Parameters;

    /// <summary>
    /// A flat restore payload whose destination tensors cannot be sized until the input shape is
    /// known. This is deliberately separate from <see cref="Parameters"/>: pending state is not a
    /// live parameter slot and therefore must not be counted or returned by <see cref="GetParameters"/>.
    /// </summary>
    [Scratch]
    private Vector<T>? _pendingParameterRestore;

    /// <summary>Length of a parked lazy-restore payload, or zero for ordinary own storage.</summary>
    internal int DeferredParameterPayloadLength => _pendingParameterRestore?.Length ?? 0;

    /// <summary>Prevents the pending-restore replay from re-entering itself.</summary>
    private bool _applyingPendingParameterRestore;

    /// <summary>The kinds of slot that make up the generated, inheritance-aware parameter walk.</summary>
    /// <remarks>
    /// A <c>Legacy</c> member used to lead this list, for layers that kept values in the base flat
    /// <c>Parameters</c> vector instead of declared components. Every such layer is now generated
    /// with <c>[AutoParameters]</c>, so the member became unreachable and was removed. Order still
    /// matters: the kind partition in GetOrderedParameterComponents walks these ordinally, and the
    /// relative order of the remaining members is unchanged, so the flat parameter surface and
    /// existing checkpoints are unaffected.
    /// </remarks>
    protected enum DeclaredParameterComponentKind
    {
        Trainable,
        Buffer,
        SubLayer,
    }

    /// <summary>
    /// One entry in the ordered parameter manifest. The generator appends base-class declarations
    /// before derived declarations, so inherited adapters keep their base factors ahead of any
    /// derived state without a model-name exception or a hand-written flat-vector override.
    /// </summary>
    protected readonly struct DeclaredParameterComponent
    {
        internal DeclaredParameterComponent(
            DeclaredParameterComponentKind kind,
            Tensor<T>? tensor = null,
            Tensor<Half>? lowPrecisionTensor = null,
            ILayer<T>? layer = null,
            string? name = null,
            ParameterSlotRole stateRole = ParameterSlotRole.Trainable)
        {
            Kind = kind;
            Tensor = tensor;
            LowPrecisionTensor = lowPrecisionTensor;
            Layer = layer;
            Name = name;
            StateRole = stateRole;
        }

        internal DeclaredParameterComponentKind Kind { get; }
        internal Tensor<T>? Tensor { get; }
        internal Tensor<Half>? LowPrecisionTensor { get; }
        internal ILayer<T>? Layer { get; }
        internal string? Name { get; }
        internal ParameterSlotRole StateRole { get; }
    }

    /// <summary>
    /// The gradients of the trainable parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector contains the gradients of all trainable parameters for the layer. These gradients
    /// indicate how each parameter should be adjusted during training to reduce the error.
    /// </para>
    /// <para><b>For Beginners:</b> These values show how to adjust the parameters during training.
    /// 
    /// Parameter gradients:
    /// - Tell the network which direction to change each parameter
    /// - Show how sensitive the error is to each parameter
    /// - Guide the learning process
    /// 
    /// A larger gradient means a parameter has more influence on the error and
    /// needs a bigger adjustment during training.
    /// </para>
    /// </remarks>
    protected Vector<T>? ParameterGradients
    {
        get
        {
            if (_pendingDeviceGradients is { } owned)
            {
                _pendingDeviceGradients = null;
                _parameterGradients = MaterializeParameterGradients(owned);
            }
            // Anything that reads the published vector may keep it, so the next publish must not refill it.
            if (_parameterGradients is not null && (object)_parameterGradients == _scatterVector)
                _scatterVectorHandedOut = true;
            return _parameterGradients;
        }
        set
        {
            _pendingDeviceGradients = null;
            _parameterGradients = value;
        }
    }

    private Vector<T>? _parameterGradients;

    // CPU gradient publish reuses ONE layer-owned buffer across steps instead of allocating two arrays per layer per
    // step (new T[total], then Vector<T>(IEnumerable) copying it again). For a 784x256 dense layer each was an
    // 800 KB large-object-heap allocation every step. A published vector that has been read is never refilled:
    // the next publish allocates a fresh buffer, so a caller's snapshot of an earlier step stays unchanged.
    private T[]? _scatterBuffer;
    private Vector<T>? _scatterVector;
    private bool _scatterVectorHandedOut;

    // On a GPU engine a training step's gradients live on the device. Publishing them used to download every one,
    // every step (one sync per tensor: 35 per LSTM step, 65 per Transformer step). The layer now references the
    // step's device gradients (a tape keeps its gradients alive after it ends; a compiled plan's buffers persist until
    // its next step republishes them) and downloads only if something reads them
    // (TryPublishDeviceGradients, TryReferenceHostGradients).
    private Dictionary<Tensor<T>, Tensor<T>>? _pendingDeviceGradients;
    private Dictionary<Tensor<T>, Tensor<T>>? _publishedDeviceGradBuffers;
    private Dictionary<Tensor<T>, Tensor<T>>? _reusablePlanGradMap;
    private List<(Tensor<T> Parameter, Tensor<T> Gradient)>? _scratchGradSources;

    // The layers that publish a tape gradient by reference, by gradient tensor. A tape step's gradients are referenced
    // because nothing writes them after publication, with one exception: a gradient clip scales them in place. The
    // clip looks its tensors up here first (SnapshotPublishedGradientsBeforeInPlaceWrite), so only a step that clips
    // pays for a copy. Weak keys: an entry goes with its gradient tensor.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Tensor<T>, List<LayerBase<T>>> ReferencedTapeGradients = new();

    /// <summary>
    /// Called by a gradient clip before it writes <paramref name="gradients"/> in place: every layer that published one
    /// of them by reference takes a device copy first, so the published surface keeps the gradient the step computed.
    /// </summary>
    /// <remarks>
    /// Without it the GPU engine published the clipped gradient (the layer still pointed at the tensor the clip
    /// scaled) while the CPU engine, which copies on publish, published the unclipped one. The copies live in the
    /// layer's reused device buffers, so a step that clips costs one device-to-device copy per parameter and no host
    /// allocation after the first; a step that does not clip costs a table lookup per gradient. A surface that was
    /// already read is on the host and is left alone.
    /// </remarks>
    internal static void SnapshotPublishedGradientsBeforeInPlaceWrite(IEnumerable<Tensor<T>> gradients)
    {
        foreach (var gradient in gradients)
        {
            if (gradient is null || !ReferencedTapeGradients.TryGetValue(gradient, out var layers)) continue;
            LayerBase<T>[] holders;
            lock (layers)
            {
                holders = layers.ToArray();
                layers.Clear();
            }
            ReferencedTapeGradients.Remove(gradient);
            foreach (var layer in holders) layer.SnapshotReferencedTapeGradient(gradient);
        }
    }

    private void SnapshotReferencedTapeGradient(Tensor<T> gradient)
    {
        // Null once the surface was read (it is a host vector by then) or withdrawn by a later publish.
        var pending = _pendingDeviceGradients;
        if (pending is null) return;
        List<Tensor<T>>? parameters = null;
        foreach (var entry in pending)
        {
            if (ReferenceEquals(entry.Value, gradient)) (parameters ??= new List<Tensor<T>>()).Add(entry.Key);
        }
        if (parameters is null) return;
        var tape = AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current;
        foreach (var parameter in parameters)
        {
            var copy = CopyIntoPublishedDeviceBuffer(parameter, gradient);
            // The clip runs inside the step's tape, which frees the step's device intermediates when it ends.
            tape?.Retain(copy);
            pending[parameter] = copy;
        }
    }

    // A device copy of gradient in this layer's buffer for parameter, which is reused from one publish to the next.
    private Tensor<T> CopyIntoPublishedDeviceBuffer(Tensor<T> parameter, Tensor<T> gradient)
    {
        // These snapshots survive the step's arena and are reused only after publication is withdrawn.
        using var suspendScope = AiDotNet.Tensors.Engines.TensorScope.Suspend();
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var buffers = _publishedDeviceGradBuffers
            ??= new Dictionary<Tensor<T>, Tensor<T>>(Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        if (!buffers.TryGetValue(parameter, out var copy) || !SamePublishedShape(copy._shape, gradient._shape))
        {
            copy?.Dispose();
            copy = new Tensor<T>((int[])gradient._shape.Clone());
            buffers[parameter] = copy;
        }
        Engine.TensorCopy(gradient, copy);
        return copy;
    }

    /// <summary>
    /// Gets the input shape for this layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property contains the shape of the input tensor that the layer expects. For example,
    /// a 2D convolutional layer might expect an input shape of [batchSize, channels, height, width].
    /// </para>
    /// <para><b>For Beginners:</b> This defines the shape of data this layer expects to receive.
    /// 
    /// The input shape:
    /// - Tells the layer how many dimensions the input data has
    /// - Specifies the size of each dimension
    /// - Helps the layer organize its operations properly
    /// 
    /// For example, if processing images that are 28x28 pixels with 1 color channel,
    /// the input shape might be [1, 28, 28] (channels, height, width).
    /// </para>
    /// </remarks>
    protected int[] InputShape { get; set; }

    /// <summary>
    /// Gets the input shapes for this layer, supporting multiple inputs.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property contains the shapes of all input tensors that the layer expects, for layers that
    /// accept multiple inputs (such as merge layers).
    /// </para>
    /// <para><b>For Beginners:</b> This defines the shapes of all input sources for layers that take multiple inputs.
    /// 
    /// For layers that combine multiple data sources:
    /// - Each input may have a different shape
    /// - This array stores all those shapes
    /// - Helps the layer handle multiple inputs properly
    /// 
    /// For example, a layer that combines features from two different sources
    /// would need to know the shape of each source.
    /// </para>
    /// </remarks>
    protected int[][] InputShapes { get; set; }

    protected void UpdateInputShape(int[] inputShape)
    {
        if (inputShape == null || inputShape.Length == 0)
        {
            throw new ArgumentException("Input shape must be non-empty.", nameof(inputShape));
        }

        InputShape = inputShape;
        InputShapes = [inputShape];
        _cachedInputPorts = null; // Invalidate cached port metadata
    }

    /// <summary>
    /// Rewrites the channel extent of this layer's declared shapes after structured pruning removed channels: the first
    /// per-sample axis when <paramref name="channelsFirst"/> (the second of a rank-4 batched shape), otherwise the last.
    /// An axis that does not hold <paramref name="oldCount"/> is left as it is.
    /// </summary>
    internal void ResizeChannelShapes(int oldCount, int newCount, bool channelsFirst, bool input, bool output)
    {
        int[] Resize(int[] shape)
        {
            if (shape is null || shape.Length == 0) return shape ?? Array.Empty<int>();
            var resized = (int[])shape.Clone();
            int axis = channelsFirst ? (resized.Length >= 4 ? 1 : 0) : resized.Length - 1;
            if (resized[axis] == oldCount) resized[axis] = newCount;
            return resized;
        }

        if (input)
        {
            InputShape = Resize(InputShape);
            InputShapes = InputShapes is null ? [InputShape] : InputShapes.Select(Resize).ToArray();
            _cachedInputPorts = null;
        }
        if (output)
        {
            OutputShape = Resize(OutputShape);
            _cachedOutputPorts = null;
        }
    }

    /// <summary>Declares the shapes <paramref name="original"/>, an unpruned copy of this layer, declares.</summary>
    internal void RestoreDeclaredShapes(LayerBase<T> original)
    {
        if (original is null) throw new ArgumentNullException(nameof(original));
        InputShape = (int[])original.InputShape.Clone();
        InputShapes = original.InputShapes is null
            ? [InputShape]
            : original.InputShapes.Select(shape => (int[])shape.Clone()).ToArray();
        OutputShape = (int[])original.OutputShape.Clone();
        _cachedInputPorts = null;
        _cachedOutputPorts = null;
    }

    /// <summary>
    /// What this layer accepts in its input tensor: continuous values, or integer indices in
    /// a bounded range. Defaults to continuous, which is right for almost every layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A layer that only accepts integer indices -- an embedding table doing a lookup -- overrides
    /// this so callers can produce conforming data WITHOUT inspecting the layer's type or
    /// duplicating its rules. It is the declarative counterpart to shape-only mode resolution:
    /// the mode is never inferred from the values, so the values are instead derived from the
    /// declared mode.
    /// </para>
    /// <para>
    /// This is a DECLARATION, not an inspection. It reports what the layer would accept and
    /// never looks at a tensor to decide, so nothing here can make an output shape depend on data.
    /// </para>
    /// </remarks>
    /// <param name="inputShape">
    /// The shape the caller intends to feed. Required because a layer's own <c>InputShape</c> is a
    /// PLACEHOLDER until the shape system resolves it -- EmbeddingLayer constructs with
    /// <c>base([1], ...)</c> -- so resolving against the layer's field would answer for a shape the
    /// model will never see. Pass the real shape and the answer provably matches what the forward
    /// pass will do with it.
    /// </param>
    public virtual LayerInputDomain GetInputDomain(int[]? inputShape) => LayerInputDomain.Continuous;

    /// <summary>
    /// True when this layer hands its input to the NEXT layer without altering the values, so the
    /// caller's tensor must satisfy that next layer's domain rather than this one's.
    /// </summary>
    /// <remarks>
    /// Only an identity pass-through may set this. <see cref="InputLayer{T}"/> is the case it exists
    /// for: it is a shape placeholder at the head of most architectures, so asking only
    /// <c>Layers[0]</c> for the domain would always find the placeholder and never the embedding
    /// sitting behind it. A layer that transforms values -- an activation, a projection -- must NOT
    /// set this, because the caller's input is no longer what reaches the next layer.
    /// </remarks>
    public virtual bool PropagatesInputDomain => false;

    /// <inheritdoc />
    /// <remarks>
    /// Default false, which is the safe answer: assuming a layer absorbs an upstream bias when it
    /// does not would delete a parameter the model still needs.
    /// </remarks>
    /// <summary>
    /// Whether this layer must reproduce its reference computation exactly, or may take the fastest
    /// route available. Defaults to <c>Exact</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Layers that have only one way to compute their output ignore this. Layers that have several
    /// -- a fused kernel, an in-place variant, a fast convolution algorithm -- consult it, and it is
    /// the ONLY thing permitted to select among them. In particular, an active gradient tape and
    /// training mode must never change the values a layer produces; they change only whether the
    /// computation is recorded.
    /// </para>
    /// </remarks>
    public NumericalReproducibility Reproducibility { get; set; } = NumericalReproducibility.Exact;

    /// <inheritdoc />
    public virtual bool MakesUpstreamBiasRedundant => false;

    /// <summary>
    /// Resolves a requested <c>BiasMode</c> against the layer that consumes this layer's output.
    /// </summary>
    /// <param name="mode">What the caller asked for.</param>
    /// <param name="consumer">
    /// The layer applied immediately to this layer's output, or <c>null</c> when nothing follows.
    /// </param>
    /// <returns><c>true</c> when the layer should carry its own bias.</returns>
    /// <remarks>
    /// <para>
    /// <c>Auto</c> asks an optional bias-redundancy capability instead of testing the consumer's
    /// concrete type, so it remains correct for normalizations this library has not seen yet without
    /// adding a breaking member to <see cref="ILayer{T}"/>. GroupNorm and LayerNorm only opt in when
    /// their axes genuinely make a per-channel upstream bias unobservable. <c>Always</c> and
    /// <c>Never</c> are unconditional.
    /// </para>
    /// </remarks>
    protected static bool ResolveBias(BiasMode mode, ILayer<T>? consumer) => mode switch
    {
        // A checkpoint written before this option existed holds a bias for every convolution, so
        // restoring it must keep them all -- dropping one would not match the file.
        BiasMode.Unspecified => true,
        BiasMode.Always => true,
        BiasMode.Never => false,
        _ => consumer is null
            || consumer is not IUpstreamBiasRedundancy redundancy
            || !redundancy.MakesUpstreamBiasRedundant,
    };

    /// <summary>
    /// Gets the output shape for this layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property contains the shape of the output tensor that the layer produces. For example,
    /// a 2D convolutional layer with 16 filters might produce an output shape of [batchSize, 16, height, width].
    /// </para>
    /// <para><b>For Beginners:</b> This defines the shape of data this layer produces as output.
    /// 
    /// The output shape:
    /// - Tells the next layer what shape of data to expect
    /// - Shows how this layer transforms the data dimensions
    /// - Helps verify the network is structured correctly
    /// 
    /// For example, if a layer reduces image size from 28x28 to 14x14 and produces 16 feature maps,
    /// the output shape might be [16, 14, 14] (channels, height, width).
    /// </para>
    /// </remarks>
    protected int[] OutputShape { get; set; }

    /// <summary>
    /// Gets or sets a value indicating whether the layer is in training mode.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This flag indicates whether the layer is currently in training mode or inference (evaluation) mode.
    /// Some layers behave differently during training versus inference, such as Dropout or BatchNormalization.
    /// </para>
    /// <para><b>For Beginners:</b> This tells the layer whether it's currently training or being used for predictions.
    ///
    /// This mode flag:
    /// - Affects how certain layers behave
    /// - Can turn on/off special training features
    /// - Helps the network switch between learning and using what it learned
    ///
    /// For example, dropout layers randomly turn off neurons during training to improve
    /// generalization, but during inference they don't drop anything.
    /// </para>
    /// </remarks>
    protected bool IsTrainingMode = true;

    /// <summary>Whether the layer is in training mode, for an inference fusion that must leave training untouched.</summary>
    internal bool InTrainingMode => IsTrainingMode;

    /// <summary>
    /// When <c>true</c>, layers that have a faster but numerically-different inference path
    /// (e.g. <see cref="DenseLayer{T}"/>'s fused matmul+activation kernel, used only in eval mode)
    /// fall back to the same unfused path they use during training, so the eval-mode forward is
    /// bit-identical to the training-mode forward. Default <c>false</c> — production inference keeps
    /// the fast fused path; set this only when exact train/eval parity is required (e.g. determinism
    /// tests). Propagated to sub-layers by <see cref="SetDeterministicForward"/>.
    /// </summary>
    public bool DeterministicForward { get; set; }

    /// <summary>
    /// Tracks whether Dispose has been called.
    /// </summary>
    private bool _disposed;

    /// <summary>
    /// Claims the one run of derived teardown. Read and set under <c>_bufferRegistrationLock</c>,
    /// so exactly one caller reaches the virtual <see cref="Dispose(bool)"/> dispatch.
    /// </summary>
    private bool _disposeClaimed;

    /// <summary>
    /// Collection of tensors that have been registered as persistent with the engine.
    /// These will be unregistered when the layer is disposed.
    /// Also serves as the backing store for <see cref="GetTrainableParameters"/> — any tensor
    /// registered here is automatically visible to the gradient tape for training.
    /// This is the equivalent of PyTorch's <c>nn.Module.parameters()</c> auto-registration.
    /// </summary>
    private readonly List<Tensor<T>> _registeredTensors = new();
    private readonly List<PersistentTensorRole> _registeredTensorRoles = new();

    /// <summary>
    /// Child layers registered via <see cref="RegisterSubLayer"/>. Returned by <see cref="GetSubLayers"/>
    /// for recursive parameter discovery, equivalent to PyTorch's <c>nn.Module.children()</c>.
    /// </summary>
    private readonly List<ILayer<T>> _registeredSubLayers = new();

    /// <summary>
    /// Non-trainable persistent state tensors registered via <see cref="RegisterBuffer"/>.
    /// These are included in model serialization and GPU transfer but NOT in
    /// <see cref="GetTrainableParameters"/> — they are not passed to the optimizer
    /// or tracked by the gradient tape.
    /// </summary>
    /// <remarks>
    /// <para>This is the equivalent of PyTorch's <c>nn.Module.register_buffer()</c>.</para>
    /// <para>Examples: BatchNorm running mean/variance, positional encoding tables,
    /// Hebbian/STDP connection weights, precomputed frequency tensors.</para>
    /// </remarks>
    private sealed class BufferRegistration
    {
        public BufferRegistration(
            string name,
            Tensor<T> tensor,
            PersistentTensorRole persistenceRole,
            ParameterSlotRole stateRole)
        {
            Name = name;
            Tensor = tensor;
            PersistenceRole = persistenceRole;
            StateRole = stateRole;
        }

        public string Name { get; }
        public Tensor<T> Tensor { get; set; }
        public PersistentTensorRole PersistenceRole { get; }
        public ParameterSlotRole StateRole { get; }
    }

    // One ordered registry is the source of truth for identity, tensor and both roles. The former
    // list + dictionary representation could drift during disposal and concurrent lazy
    // materialization, leaving a name in one store but not the other.
    private readonly object _bufferRegistrationLock = new();
    private readonly List<BufferRegistration> _registeredBuffers = new();

    /// <summary>
    /// Gets or sets the initialization strategy for this layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The initialization strategy controls when and how the layer's weights are allocated
    /// and initialized. Lazy initialization defers weight allocation until the first forward
    /// pass, which significantly speeds up network construction.
    /// </para>
    /// <para><b>For Beginners:</b> This controls when the layer sets up its internal weights.
    ///
    /// Lazy initialization:
    /// - Defers weight allocation until the layer is actually used
    /// - Makes network construction much faster
    /// - Useful for tests and when comparing network architectures
    ///
    /// Eager initialization:
    /// - Allocates weights immediately at construction time
    /// - Traditional behavior, weights are ready immediately
    /// </para>
    /// </remarks>
    public IInitializationStrategy<T>? InitializationStrategy { get; set; }

    /// <summary>
    /// Per-layer deterministic random seed. When set, the layer's
    /// internal weight-initialization paths (the ones that would
    /// otherwise call <see cref="RandomHelper.CreateSecureRandom"/> or
    /// the parameterless <c>SimdRandom()</c> ctor) seed their RNG from
    /// this value instead, producing reproducible weights for a fixed
    /// seed. Null = no seeding (use the framework's default secure RNG,
    /// suitable for production training).
    /// <para>
    /// Layer-level seeding (vs an architecture-level shared seed) is
    /// the industry pattern: each layer derives its own deterministic
    /// RNG from a per-layer seed value, so concurrent lazy-init paths
    /// don't share mutable RNG state, and the architecture only has to
    /// generate per-layer seed integers from its own seed-RNG (one
    /// .Next() call per layer in construction order). Subclasses with
    /// their own random init MUST read this property and seed their
    /// internal RNG via <see cref="RandomHelper.CreateSeededRandom"/>
    /// when it is non-null.
    /// </para>
    /// </summary>
    private int? _randomSeed;
    private Random? _seededRandom;

    /// <summary>
    /// The random stream this layer's per-step draws (dropout and drop-path masks) come from: 0 in a single process and
    /// on rank 0, the rank elsewhere, so each data-parallel rank draws its own masks, deterministically.
    /// </summary>
    internal int StochasticStream { get; set; }

    /// <summary>
    /// The seed per-step draws use when nobody chose <see cref="RandomSeed"/>: training draws one (rank 0, shared) and
    /// checkpoints it, so a resumed run draws the masks the uninterrupted one would. Null leaves such draws unseeded.
    /// </summary>
    internal int? StochasticFallbackSeed { get; set; }

    /// <summary>
    /// The draw counter of a layer whose per-step masks are derived from a seed and a counter, or null for a layer that
    /// draws none. Checkpointed with the training cursor so a resumed run continues the sequence of masks.
    /// </summary>
    internal virtual long? StochasticDrawCounter
    {
        get => null;
        set { }
    }

    /// <summary>
    /// The seed of per-step draw <paramref name="counter"/>: <see cref="StochasticFallbackSeed"/> (else
    /// <see cref="RandomSeed"/>) mixed with the counter and <see cref="StochasticStream"/>. Stream 0 draws exactly
    /// the masks a single process does. Null when neither seed is set.
    /// </summary>
    private protected int? StochasticDrawSeed(ulong counter)
    {
        if ((StochasticFallbackSeed ?? RandomSeed) is not int seed) return null;
        // Seeds that differ in a few low bits give a random generator draws that resemble each other: successive dropout
        // masks kept mostly the same units. So every bit of the counter is spread over the whole seed.
        uint h = unchecked(((uint)seed * 2654435761u) ^ (uint)counter ^ ((uint)StochasticStream * 0x9E3779B9u));
        h = unchecked((h ^ (h >> 16)) * 0x85EBCA6Bu);
        h = unchecked((h ^ (h >> 13)) * 0xC2B2AE35u);
        return unchecked((int)(h ^ (h >> 16)));
    }

    internal void AssignModelSeed(int? seed)
    {
        int? fallback = StochasticFallbackSeed;
        RandomSeed = seed;
        StochasticFallbackSeed = fallback;
        RandomSeedCameFromConstructionScope = seed.HasValue;
    }

    public int? RandomSeed
    {
        get => _randomSeed;
        set
        {
            // A direct assignment wins even if the value is unchanged. Internal wiring restores its provenance.
            RandomSeedCameFromConstructionScope = false;
            StochasticFallbackSeed = null;
            _randomSeedInherited = false;
            if (_randomSeed == value) return;
            _randomSeed = value;
            // A changed seed denotes a new stream. Keeping the old Random instance here makes a
            // post-construction LayerHelper wiring update look seeded while it continues from the
            // previous seed (or from a clone-construction stream).
            _seededRandom = null;
            if (value.HasValue)
            {
                OnRandomSeedAssigned();
                PropagateSeedToRegisteredSubLayers();
            }
        }
    }

    /// <summary>
    /// Hands each registered child the seed <see cref="RegisterSubLayer"/> would give it at its registration position,
    /// so a composite whose seed arrives (or changes) after its children were built does not leave them on the seeds
    /// they drew from whatever construction scope was armed then. A seed a caller gave a child is kept.
    /// </summary>
    /// <remarks>
    /// Reads the registered list rather than the virtual <see cref="GetSubLayers"/>, which an override may compute from
    /// fields a still-running constructor has not assigned. Children that initialise lazily take the seed on first use;
    /// one that drew in its own constructor redoes the draw through its <see cref="OnRandomSeedAssigned"/>.
    /// </remarks>
    private void PropagateSeedToRegisteredSubLayers()
    {
        if (RandomSeed is not int assigned || _registeredSubLayers is not { Count: > 0 } children) return;
        var subSeedRng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(assigned);
        for (int i = 0; i < children.Count; i++)
        {
            // Drawn for every child, as RegisterSubLayer counts them, so the seed at a position never depends on
            // which other children kept their own.
            int childSeed = subSeedRng.Next();
            if (children[i] is LayerBase<T> child)
                child.AssignInheritedSeed(childSeed);
        }
    }

    /// <summary>
    /// Called when <see cref="RandomSeed"/> is assigned a value.
    /// </summary>
    /// <remarks>
    /// A layer that draws random values in its constructor and was constructed before a seed existed (a
    /// layer built into an explicit <see cref="NeuralNetworkArchitecture{T}.Layers"/> list, before the network
    /// opens its seed scope) can override this to re-run that initialisation from the seed, provided its
    /// parameters are still exactly the ones construction produced. It can run while a base constructor is
    /// still executing, before the derived fields exist, so an override must check its own state first.
    /// </remarks>
    protected virtual void OnRandomSeedAssigned()
    {
    }

    /// <summary>
    /// A fingerprint of the values in <paramref name="tensors"/>, used to tell whether they have changed since a
    /// point in time (training, loading or <c>SetParameters</c>) without keeping a copy of them.
    /// </summary>
    /// <remarks>
    /// It reads the tensors themselves, not <see cref="GetParameters"/>: a constructor that asked for the flat
    /// vector materialized the layer's parameter layout before the layer was complete, and a deserialized RWKV7Block
    /// then held 160 fewer values than the one that was saved.
    /// </remarks>
    protected long ComputeParameterFingerprint(IReadOnlyList<Tensor<T>> tensors)
    {
        unchecked
        {
            long hash = 1469598103934665603L;
            const int chunkSize = 1024;
            var chunkBuffer = new double[chunkSize];
            foreach (var tensor in tensors)
            {
                hash = (hash ^ tensor.Length) * 1099511628211L;
                var contiguous = tensor.IsContiguous ? tensor : tensor.Contiguous();
                var span = contiguous.AsSpan();
                for (int offset = 0; offset < span.Length; offset += chunkSize)
                {
                    int count = Math.Min(chunkSize, span.Length - offset);
                    ConversionsHelper.ToDoubles<T>(span.Slice(offset, count), chunkBuffer.AsSpan(0, count));
                    for (int i = 0; i < count; i++)
                        hash = (hash ^ System.BitConverter.DoubleToInt64Bits(chunkBuffer[i])) * 1099511628211L;
                }
            }

            return hash;
        }
    }

    // Set when a constructor initialisation ran without a seed of this layer's own; cleared by nothing, because
    // the seed can change again before the weights are allocated.
    [AiDotNet.Attributes.Scratch]
    private bool _initializedWithoutOwnSeed;

    [AiDotNet.Attributes.Scratch]
    private long _unseededConstructionFingerprint;

    /// <summary>
    /// Records that this layer drew its weights in its constructor without a seed of its own, so a seed assigned
    /// later can redo that draw. Call it at the END of the constructor, after the tensors exist.
    /// </summary>
    /// <remarks>
    /// A layer a caller builds into an explicit <see cref="NeuralNetworkArchitecture{T}.Layers"/> list is
    /// constructed before the model exists, so <see cref="LayerInitializationSeedScope"/> gave it either nothing
    /// (the secure fallback) or a seed left armed by whichever model was built last on the thread -- chosen by
    /// nobody. The model that adopts the layer wires its own seed on afterwards, and without this the weights
    /// would keep the pre-model draw: two models with the same seed got different initial weights (#2290).
    /// </remarks>
    /// <param name="constructionTensors">The tensors the constructor drew, in the order it drew them.</param>
    protected void NoteConstructorInitialization(params Tensor<T>[] constructionTensors)
    {
        // A seed the caller chose outright is already this layer's own, so there is nothing to redo.
        if (RandomSeed.HasValue && !RandomSeedCameFromConstructionScope) return;
        _initializedWithoutOwnSeed = true;
        _unseededConstructionFingerprint = ComputeParameterFingerprint(constructionTensors);
    }

    /// <summary>
    /// Whether an <see cref="OnRandomSeedAssigned"/> override may redo its constructor draw, handing back the
    /// stream to redo it from. False when there is no seed, when the constructor draw was already the layer's own,
    /// or when <paramref name="constructionTensors"/> no longer hold exactly what construction put there --
    /// weights since trained, loaded or assigned are never overwritten.
    /// </summary>
    protected bool TryBeginSeededReinitialization(
        Tensor<T>[] constructionTensors,
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out Random? seededStream)
    {
        seededStream = null;
        if (!_initializedWithoutOwnSeed) return false;
        if (RandomSeed is not int assigned) return false;
        if (ComputeParameterFingerprint(constructionTensors) != _unseededConstructionFingerprint) return false;

        seededStream = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(assigned);
        return true;
    }

    /// <summary>
    /// Records the redrawn values as the new construction baseline, so a seed changed again before the weights
    /// are allocated can still tell an untouched draw from one something else has edited.
    /// </summary>
    protected void CompleteSeededReinitialization(Tensor<T>[] constructionTensors)
        => _unseededConstructionFingerprint = ComputeParameterFingerprint(constructionTensors);

    /// <summary>
    /// Hands every registered child a seed derived from this layer's own, so a COMPOSITE layer a caller built
    /// reproduces its children's weights as well as its own.
    /// </summary>
    /// <remarks>
    /// A composite constructs its children in its own constructor, before any model exists, so each child drew
    /// from whatever the construction scope held then. Redoing only the parent's own tensors leaves the children
    /// on the pre-model draw and the composite is still not reproducible. Children that initialise lazily pick
    /// the seed up on first use; a child that drew in its own constructor redoes it through its own
    /// <see cref="OnRandomSeedAssigned"/>. With no seed the children stay unseeded, which keeps the
    /// "reproducible iff a seed was requested" contract.
    /// </remarks>
    protected void PropagateSeedToSubLayers()
    {
        if (RandomSeed is not int assigned) return;
        var children = GetSubLayers();
        if (children is null || children.Count == 0) return;

        var subSeedRng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(assigned);
        foreach (var child in children)
        {
            // Drawn for every child, so a child that keeps its own seed does not shift the seeds the others get.
            int childSeed = subSeedRng.Next();
            if (child is LayerBase<T> seedable)
                seedable.AssignInheritedSeed(childSeed);
        }
    }

    // Set while RandomSeed is one a composed parent handed down, which that parent's next seed may replace.
    private bool _randomSeedInherited;

    /// <summary>
    /// True for a child its parent built while resolving itself on its first input (a forward or the shape-only walk).
    /// Its seed is the one the parent derives for its registration position, and the model's seed wiring leaves it and
    /// its own children out of the sequence it draws.
    /// </summary>
    /// <remarks>
    /// The wiring draws one seed per layer in traversal order. A child that exists at wiring only when something
    /// resolved its parent first took a draw of its own, which moved the seed of every layer after it: the same seeded
    /// DenseNet-121 initialised every layer after its first transition differently depending on whether a shape walk
    /// had run before <c>Train</c>.
    /// </remarks>
    internal bool TakesSeedFromParentOnly { get; private set; }

    // True while this layer resolves itself on its first forward (OnFirstForward or the shape-only reconciliation), when
    // a lazy composite builds children outside any model's construction.
    [AiDotNet.Attributes.Scratch]
    private bool _resolvingOnFirstForward;

    /// <summary>
    /// Takes a seed from a composed parent unless a caller chose this layer's seed: one never set, drawn from a
    /// construction scope, or inherited from an earlier parent seed is replaced; one assigned directly is kept.
    /// </summary>
    private void AssignInheritedSeed(int seed)
    {
        if (RandomSeed.HasValue && !RandomSeedCameFromConstructionScope && !_randomSeedInherited)
            return;
        AssignModelSeed(seed);
        _randomSeedInherited = true;
    }

    /// <summary>
    /// True when <see cref="RandomSeed"/> was drawn from whatever construction scope was armed when this layer was
    /// built, rather than chosen by someone.
    /// </summary>
    /// <remarks>
    /// The scope stays armed on the thread after a model finishes constructing, so a layer a caller builds later,
    /// for another model's <c>Architecture.Layers</c>, can draw from the previous model's sequence. That seed belongs
    /// to neither model, and the model that adopts the layer replaces it with one of its own.
    /// </remarks>
    internal bool RandomSeedCameFromConstructionScope { get; private set; }

    /// <summary>
    /// Snapshots this layer's own random progress (its seeded stream and per-step draw counter) so a diagnostic that
    /// runs forwards can put it back afterwards. The thread-shared stream of an unseeded layer is not captured.
    /// </summary>
    internal (Random? SeededRandom, long? DrawCounter) CaptureRandomState()
        => (_seededRandom is null ? null : LayerCloning.CloneRandom(_seededRandom), StochasticDrawCounter);

    /// <summary>Restores a snapshot taken by <see cref="CaptureRandomState"/>.</summary>
    internal void RestoreRandomState((Random? SeededRandom, long? DrawCounter) state)
    {
        _seededRandom = state.SeededRandom is null ? null : LayerCloning.CloneRandom(state.SeededRandom);
        if (state.DrawCounter is long counter) StochasticDrawCounter = counter;
    }

    /// <summary>Copies base-owned stochastic progress into a reconstructed clone.</summary>
    internal void CopyBaseRandomStateTo(LayerBase<T> clone, bool shareRandomState)
    {
        if (clone is null) throw new ArgumentNullException(nameof(clone));
        clone._initWeightsCallCounter = shareRandomState ? _initWeightsCallCounter : 0;
        clone._randomSeedInherited = _randomSeedInherited;
        clone._seededRandom = shareRandomState && _seededRandom is not null
            ? LayerCloning.CloneRandom(_seededRandom)
            : null;
        // A shared-state clone draws the same per-step masks: same stream, same fallback seed. An independent clone
        // starts on stream 0 with no fallback seed, like a freshly constructed layer.
        clone.StochasticStream = shareRandomState ? StochasticStream : 0;
        clone.StochasticFallbackSeed = shareRandomState ? StochasticFallbackSeed : null;
        clone.TakesSeedFromParentOnly = TakesSeedFromParentOnly;
        clone.SetTrainingMode(IsTrainingMode);
    }

    /// <summary>
    /// Assigns <see cref="RandomSeed"/> from the active
    /// <see cref="LayerInitializationSeedScope"/> when no seed has been set yet.
    /// Called from the root constructors so the seed is in place BEFORE a derived
    /// constructor initializes its weights — closing the gap where weight init ran
    /// against the process-shared <see cref="RandomHelper.ThreadSafeRandom"/>
    /// (order-dependent) instead of the architecture's deterministic seed. A null
    /// scope (no architecture seed requested) leaves <see cref="RandomSeed"/> null,
    /// preserving the existing non-reproducible production default.
    /// </summary>
    private void AssignInitializationSeedFromScope()
    {
        if (RandomSeed is null)
        {
            int? scoped = LayerInitializationSeedScope.NextSeedOrNull();
            if (scoped.HasValue)
            {
                RandomSeed = scoped;
                RandomSeedCameFromConstructionScope = true;
            }
        }
    }

    /// <summary>
    /// Gets a value indicating whether this layer has been initialized.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For layers with lazy initialization, this indicates whether the weights have been
    /// allocated and initialized. For eager initialization, this is always true after construction.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you if the layer's weights are ready to use.
    ///
    /// A value of true means:
    /// - Weights have been allocated
    /// - The layer is ready for forward/backward passes
    ///
    /// A value of false means:
    /// - Weights are not yet allocated (lazy initialization)
    /// - The first Forward() call will initialize them
    /// </para>
    /// </remarks>
    public virtual bool IsInitialized => true;

    /// <summary>
    /// Object used for thread-safe lazy initialization.
    /// </summary>
    protected readonly object InitializationLock = new();

    /// <summary>
    /// Ensures that the layer is initialized. Call this at the start of Forward() for lazy initialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For layers that support lazy initialization, this method should be called at the start
    /// of Forward() to ensure weights are allocated before use. The default implementation
    /// does nothing (for layers without lazy initialization support).
    /// </para>
    /// <para><b>For Beginners:</b> This makes sure the layer is ready before processing data.
    ///
    /// For lazy initialization:
    /// - First call allocates and initializes weights
    /// - Subsequent calls do nothing (weights already initialized)
    /// - Thread-safe for parallel execution
    /// </para>
    /// </remarks>
    protected virtual void EnsureInitialized()
    {
        // Default implementation does nothing.
        // Layers with lazy initialization override this to allocate weights.
    }

    /// <summary>
    /// Whether this layer's parameter vector covers every value its initialization draws, so a restore that applies a
    /// full saved vector right after building the layer may skip the draw. Off by default. A layer opts in only when it
    /// holds no initialized state outside that vector: a seeded layer that rebuilds a fixed random projection or other
    /// non-parameter state from its initialization must keep drawing, because no payload carries that state.
    /// </summary>
    private protected virtual bool RestoreOverwritesAllInitializedValues => false;

    /// <summary>
    /// True while this layer is being built or initialized only to receive a full saved parameter vector next (a
    /// deserialize or a clone's restore), and it has opted in through <see cref="RestoreOverwritesAllInitializedValues"/>.
    /// The layer then allocates its trainable tensors but skips the random draw: the restore overwrites every value.
    /// </summary>
    private protected bool InitializationOverwrittenByRestore
        => RestoreOverwritesAllInitializedValues && DeserializationHelper.IsInitializationOverwrittenByRestore(this);

    // Generated setters raise this signal after atomically validating and rebinding the declared
    // trainable fields. The base initialization lifecycle then adopts those tensors before a lazy
    // layer's allocator can overwrite them. This is deliberately policy in LayerBase: individual
    // layer authors declare shapes, but never have to remember a clone/restore-specific guard.
    private bool _trainableParametersRebound;
    private bool _reboundParametersAdopted;

    /// <summary>
    /// Notifies the common initialization lifecycle that generated trainable fields were rebound.
    /// </summary>
    protected void MarkTrainableParametersRebound()
    {
        _reboundParametersAdopted = false;
        _trainableParametersRebound = true;
        BumpParameterEpoch();
    }

    /// <summary>
    /// Runs generated rebind adoption before the layer-specific allocation hook.
    /// </summary>
    private void EnsureInitializationCore()
    {
        if (_reboundParametersAdopted) return;

        if (_trainableParametersRebound)
        {
            if (TryAdoptRestoredParameters())
            {
                _trainableParametersRebound = false;
                _reboundParametersAdopted = true;
                return;
            }

            // A generated setter may legally rebind zero-sized placeholders for a branch the source
            // has not materialized yet. That is not restored state; let the ordinary initializer own
            // the first real forward and do not repeatedly probe the placeholders afterwards.
            _trainableParametersRebound = false;
        }

        EnsureInitialized();
    }

    /// <summary>
    /// Executes the layer's lazy-initialization hook under the common initialization gate.
    /// Generated parameter surfaces and base forward/materialization paths use this method so
    /// individual layer authors do not need to reproduce double-checked locking correctly.
    /// </summary>
    protected void EnsureInitializationSerialized()
    {
        lock (InitializationLock)
        {
            if (_disposed)
                throw new ObjectDisposedException(GetType().Name,
                    "A disposed layer cannot be initialized or registered again.");
            EnsureInitializationCore();
        }
    }

    /// <summary>
    /// Materializes this layer, if it can be, before its parameter surface is read or written.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="ParameterCount"/>, <see cref="GetParameters"/> and <see cref="SetParameters"/>
    /// all fold the SAME enumeration, so they agree with each other by construction -- but only
    /// about whatever exists when they are called. A composite whose children are still
    /// placeholders answers a truthful zero, and a checkpoint written by a materialized instance
    /// then will not load into a fresh one. TimeMoEBlockLayer differed by 2,424 values across
    /// save and load for exactly this reason.
    /// </para>
    /// <para>
    /// Gated on <see cref="IsShapeResolved"/> because a genuinely lazy layer still carries the -1
    /// sentinel in its shape and allocating against that overflows. Layers that CAN size
    /// themselves now do so here, in one place, rather than each hand-written surface repeating
    /// the materialization step -- which is how the three used to drift apart.
    /// </para>
    /// </remarks>
    /// <summary>
    /// The same tensors <see cref="GetTrainableParameters"/> reports, but without materializing
    /// anything to get them.
    /// </summary>
    /// <remarks>
    /// The generated <c>GetTrainableParameters</c> allocates lazy weights on the way past, which is
    /// right when a caller is about to READ values and wrong when it only wants a size:
    /// <c>ComputeTopologyFingerprint</c> and <c>Dispose</c> both ask for the count, and a
    /// 774M-parameter model threw OutOfMemoryException allocating weights for a model that was
    /// being torn down. The generator overrides this with the field list alone.
    /// </remarks>
    protected virtual IReadOnlyList<Tensor<T>> GetTrainableParametersUnmaterialized()
        => GetTrainableParameters();

    /// <summary>Counts only parameters that are ALREADY materialized, resolving nothing.</summary>
    /// <remarks>
    /// <para>
    /// Every other way of asking a model how big it is also changes it. <c>ParameterCount</c> and
    /// the chunk surface both resolve lazy shapes, so reading them is a mutation disguised as an
    /// observation -- measured: adding a single <c>ParameterCount</c> read before the clone sweep's
    /// probe turned a reproducible TimeGANGenerator failure into a pass, because the read resolved
    /// the model to its DECLARED shapes before the probe could resolve it from the input.
    /// </para>
    /// <para>
    /// Built on <see cref="DeclaredParameterTensors"/>, which is explicitly safe on an unresolved
    /// layer because it reads no dimension and computes no axis. An unresolved slot contributes 0
    /// rather than its eventual size, which is the point: this answers "how much exists right now",
    /// not "how much will exist once something forces the question".
    /// </para>
    /// </remarks>
    internal long MaterializedParameterCount()
    {
        long total = 0;

        var tensors = DeclaredParameterTensors();
        if (tensors is not null)
        {
            for (int i = 0; i < tensors.Count; i++)
            {
                var tensor = tensors[i].Tensor;
                if (tensor is null) continue;
                total += tensor.Length;
            }
        }

        foreach (var component in GetOrderedParameterComponents())
        {
            if (component.Kind != DeclaredParameterComponentKind.SubLayer) continue;

            var sub = component.Layer;
            if (sub is null || IsSubLayerParameterFrozen(sub)) continue;
            if (sub is LayerBase<T> child) total += child.MaterializedParameterCount();
        }

        return total;
    }

    /// <summary>
    /// Appends this type's declared parameter components to the inheritance-aware manifest.
    /// Source-generated overrides call <c>base</c> first, then append fields in declaration order.
    /// </summary>
    /// <remarks>
    /// The empty default preserves runtime registration for non-generated and third-party layers.
    /// <see cref="GetOrderedParameterComponents"/> supplements declarations from the runtime
    /// registries with reference-identity deduplication, so migration can remain incremental.
    /// </remarks>
    protected virtual void AppendDeclaredParameterComponents(List<DeclaredParameterComponent> components)
    {
    }

    /// <summary>Adds a generated trainable-tensor declaration.</summary>
    protected static void DeclareTrainableParameter(
        List<DeclaredParameterComponent> components,
        Tensor<T>? tensor)
    {
        if (tensor is not null)
            components.Add(new DeclaredParameterComponent(
                DeclaredParameterComponentKind.Trainable, tensor: tensor));
    }

    /// <summary>
    /// Adds one generated trainable declaration whose logical values may be held by an
    /// fp16-resident backing tensor. The two fields are one parameter slot, never two.
    /// </summary>
    protected static void DeclareTrainableParameter(
        List<DeclaredParameterComponent> components,
        Tensor<T>? tensor,
        Tensor<Half>? lowPrecisionTensor)
    {
        if (tensor is not null || lowPrecisionTensor is not null)
        {
            components.Add(new DeclaredParameterComponent(
                DeclaredParameterComponentKind.Trainable,
                tensor: tensor,
                lowPrecisionTensor: lowPrecisionTensor));
        }
    }

    /// <summary>Adds a generated persistent-buffer declaration.</summary>
    protected static void DeclareParameterBuffer(
        List<DeclaredParameterComponent> components,
        Tensor<T>? tensor,
        string name,
        ParameterSlotRole stateRole)
    {
        if (tensor is not null)
            components.Add(new DeclaredParameterComponent(
                DeclaredParameterComponentKind.Buffer, tensor: tensor, name: name, stateRole: stateRole));
    }

    /// <summary>Adds a generated child-layer declaration.</summary>
    protected static void DeclareParameterSubLayer(
        List<DeclaredParameterComponent> components,
        ILayer<T>? layer)
    {
        if (layer is not null)
            components.Add(new DeclaredParameterComponent(
                DeclaredParameterComponentKind.SubLayer, layer: layer));
    }

    /// <summary>
    /// Infers a concrete input shape from a complete flat restore payload when generated parameter
    /// shape declarations make that inference exact. The generator overrides this only when every
    /// local trainable slot has a shape expression and the class has no child or buffer ambiguity.
    /// </summary>
    protected virtual bool TryInferInputShapeFromParameterCount(
        int parameterCount,
        out int[] inputShape)
    {
        inputShape = System.Array.Empty<int>();
        return false;
    }

    /// <summary>
    /// Returns the one ordered component walk used by count, flat read/write, state chunks, and
    /// gradient scattering. Generated declarations are authoritative for order; runtime registries
    /// are a compatibility supplement and may add only components not already declared.
    /// </summary>
    private DeclaredParameterComponent[]? _orderedParameterComponents;
    private int _orderedParameterComponentsEpoch = -1;
    private int _orderedParameterComponentsOwnLength = -1;

    /// <summary>
    /// Drops a component snapshot that still points at placeholders replaced by a materializer.
    /// </summary>
    /// <remarks>
    /// Generated manifests read parameter fields by reference. A deferred layer can replace its
    /// zero-sized fields in an override of <see cref="EnsureParametersMaterialized"/> before that
    /// override chains into this base class, so the process-wide epoch cannot observe the change.
    /// Comparing the generated declarations with the cached component references here keeps the
    /// cache on the common unchanged path while making the value walk see the newly installed
    /// tensors. Runtime registrations and generated setters already invalidate through the epoch.
    /// </remarks>
    private void InvalidateReboundDeclaredParameterComponents()
    {
        var cached = System.Threading.Volatile.Read(ref _orderedParameterComponents);
        if (cached is null) return;

        var declared = DeclaredParameterShapes();
        if (declared is null || declared.Count == 0) return;

        for (int declaredIndex = 0; declaredIndex < declared.Count; declaredIndex++)
        {
            var tensor = declared[declaredIndex].Tensor;
            if (tensor is null) continue;

            bool found = false;
            for (int componentIndex = 0; componentIndex < cached.Length; componentIndex++)
            {
                if (cached[componentIndex].Kind == DeclaredParameterComponentKind.Trainable
                    && ReferenceEquals(cached[componentIndex].Tensor, tensor))
                {
                    found = true;
                    break;
                }
            }

            if (found) continue;

            System.Threading.Volatile.Write(ref _orderedParameterComponents, null);
            return;
        }
    }

    private DeclaredParameterComponent[] GetOrderedParameterComponents()
    {
        int epoch = ParameterSurfaceEpoch;
        var cached = System.Threading.Volatile.Read(ref _orderedParameterComponents);
        if (cached is not null
            && System.Threading.Volatile.Read(ref _orderedParameterComponentsEpoch) == epoch
            && _orderedParameterComponentsOwnLength == Parameters.Length)
        {
            return cached;
        }

        // Registration and first-use materialization are cold-path mutations. Serialize the
        // corresponding rebuild so every warm count/read shares one immutable array instead of
        // allocating a List for every layer on every optimizer or checkpoint query.
        lock (InitializationLock)
        {
            epoch = ParameterSurfaceEpoch;
            cached = _orderedParameterComponents;
            if (cached is not null
                && _orderedParameterComponentsEpoch == epoch
                && _orderedParameterComponentsOwnLength == Parameters.Length)
            {
                return cached;
            }

            // NO LEGACY COMPONENT. A layer keeping values in the base flat Parameters vector used
            // to contribute one wholesale component here. Every layer that owns parameters is now
            // generated with [AutoParameters], which made that branch unreachable; a trip-wire
            // confirmed it before removal, with zero hits across 514 layer tests, 1107
            // NeuralNetworks unit tests and a full clone-sweep shard. The kind partition below
            // preserves the relative order of the remaining kinds, so the flat parameter surface
            // and existing checkpoints are unchanged.
            var components = new List<DeclaredParameterComponent>();

            AppendDeclaredParameterComponents(components);

            var trainable = GetTrainableParametersUnmaterialized();
            if (trainable is not null)
            {
                for (int i = 0; i < trainable.Count; i++)
                {
                    var tensor = trainable[i];
                    if (tensor is not null && !ContainsDeclaredTensor(components, tensor))
                        DeclareTrainableParameter(components, tensor);
                }
            }

            var buffers = GetRegisteredBuffers();
            if (buffers is not null)
            {
                for (int i = 0; i < buffers.Count; i++)
                {
                    var (name, tensor) = buffers[i];
                    if (tensor is null || ContainsDeclaredTensor(components, tensor)) continue;

                    // An input-sized slot is registered so it serializes and deep-copies, but it
                    // must not become a component: its width is the caller's data, and a width the
                    // caller can move is a width no count-versus-vector contract can hold. Skipping
                    // it HERE and not only in the generated declaration is what actually keeps it
                    // out -- this sweep re-adds every registered buffer the declaration omitted,
                    // which is exactly the "capable machinery reached by a second path" shape.
                    var stateRole = GetRegisteredBufferStateRole(name);
                    if (stateRole == ParameterSlotRole.InputSizedState) continue;

                    DeclareParameterBuffer(components, tensor, name, stateRole);
                }
            }

            var subLayers = GetSubLayers();
            if (subLayers is not null)
            {
                for (int i = 0; i < subLayers.Count; i++)
                {
                    var layer = subLayers[i];
                    if (layer is not null && !ContainsDeclaredSubLayer(components, layer))
                        DeclareParameterSubLayer(components, layer);
                }
            }

            // Preserve the historical LayerBase flat-vector contract across inheritance:
            // legacy storage, every trainable tensor, every persistent buffer, then children.
            // Generated base declarations are appended before derived declarations, so using raw
            // append order would interleave a base class's child modules ahead of a derived class's
            // own tensors (DoRA's magnitude is the concrete example). A stable role partition keeps
            // declaration order within each role while making generated and runtime declarations
            // reproduce the same model-agnostic order the base surfaces have always exposed.
            cached = new DeclaredParameterComponent[components.Count];
            int orderedIndex = 0;
            for (int kind = (int)DeclaredParameterComponentKind.Trainable;
                 kind <= (int)DeclaredParameterComponentKind.SubLayer;
                 kind++)
            {
                for (int i = 0; i < components.Count; i++)
                {
                    if ((int)components[i].Kind == kind)
                        cached[orderedIndex++] = components[i];
                }
            }
            int builtEpoch = ParameterSurfaceEpoch;
            _orderedParameterComponentsOwnLength = Parameters.Length;
            // Building can discover and register generated sub-layers, advancing the epoch. Bind
            // the cache to the version after discovery so the next warm read is a true hit.
            System.Threading.Volatile.Write(ref _orderedParameterComponents, cached);
            System.Threading.Volatile.Write(ref _orderedParameterComponentsEpoch, builtEpoch);
            return cached;
        }
    }

    private static bool ContainsDeclaredTensor(
        List<DeclaredParameterComponent> components,
        Tensor<T> candidate)
    {
        for (int i = 0; i < components.Count; i++)
            if (ReferenceEquals(components[i].Tensor, candidate)) return true;
        return false;
    }

    private static bool ContainsDeclaredSubLayer(
        List<DeclaredParameterComponent> components,
        ILayer<T> candidate)
    {
        for (int i = 0; i < components.Count; i++)
            if (ReferenceEquals(components[i].Layer, candidate)) return true;
        return false;
    }

    /// <summary>
    /// Returns the currently-present trainable tensors without causing lazy weights to be allocated.
    /// </summary>
    /// <remarks>
    /// Clone and parameter-layout infrastructure use this internal view to observe the same state as
    /// <see cref="ParameterCount"/> and <see cref="GetParameters"/>. Calling the public trainable view
    /// from those read-only operations can invoke generated lazy initialization and change the model's
    /// parameter surface merely by inspecting or cloning it.
    /// </remarks>
    internal IReadOnlyList<Tensor<T>> GetTrainableParametersWithoutMaterialization() =>
        GetTrainableParametersUnmaterialized();

    /// <summary>
    /// Determines whether this shape-resolved layer can safely adopt the supplied trainable tensors
    /// without first allocating its own lazy placeholders.
    /// </summary>
    /// <remarks>
    /// Copy-on-write cloning uses the generator's parameter-shape declarations as the structural
    /// contract. A fresh lazy layer intentionally still owns zero-sized placeholders, so comparing
    /// only its current tensor shapes rejects an otherwise exact clone and forces an eager allocation
    /// and copy. This method validates the source tensors against the same declarations used by
    /// restore, allowing the generated <see cref="SetTrainableParameters"/> override to bind them
    /// directly. No tensor is allocated and no state is changed by this check.
    /// </remarks>
    internal bool CanAdoptTrainableParametersWithoutMaterialization(
        IReadOnlyList<Tensor<T>> parameters)
    {
        var declared = DeclaredParameterShapes();
        if (declared is null || declared.Count == 0 || declared.Count != parameters.Count)
            return false;

        for (int i = 0; i < declared.Count; i++)
        {
            var parameter = parameters[i];
            if (parameter is null || parameter.Length == 0 || parameter.Shape.Length == 0)
                return false;
            if (!ShapeMatchesDeclared(parameter, declared[i].Expected))
                return false;
        }

        return true;
    }

    /// <summary>
    /// Validates supplied tensors against this layer's active generated shape declaration when the
    /// declaration is concrete enough to answer.
    /// </summary>
    /// <remarks>
    /// A materialized destination can still carry stale tensors whose shapes happen to match the
    /// source while contradicting its own construction metadata. Copy-on-write preflight must ask
    /// the declaration as well as the current storage; otherwise adoption fails only after the
    /// clone has already been partially rebound. Runtime-registered layers have no active generated
    /// declaration and therefore remain valid by construction.
    /// </remarks>
    internal bool TrainableParametersConformToActiveDeclaration(
        IReadOnlyList<Tensor<T>> parameters)
    {
        if (!HasActiveDeclaredParameterShapes) return true;

        var declared = DeclaredParameterShapes();
        // An unresolved declaration cannot answer yet. The existing current-shape and lazy-adoption
        // checks remain the conservative authority for that state.
        if (declared is null || declared.Count == 0) return true;
        if (declared.Count != parameters.Count) return false;

        for (int i = 0; i < declared.Count; i++)
        {
            var parameter = parameters[i];
            if (parameter is null || parameter.Length == 0 || parameter.Shape.Length == 0
                || !ShapeMatchesDeclared(parameter, declared[i].Expected))
                return false;
        }

        return true;
    }

    /// <summary>
    /// Materializes this layer, if it can be, before its parameter values are read or written.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="ParameterCount"/> deliberately does not call this. A generated shape manifest can
    /// report a construction-known leaf count without allocating the tensors, while a genuinely
    /// data-dependent declaration reports only its currently live values. <see cref="GetParameters"/>,
    /// restore, and state-chunk enumeration are value boundaries and do materialize whatever their
    /// declared shapes prove is ready.
    /// </para>
    /// <para>
    /// Keeping the count path allocation-free matters at foundation scale: forcing every lazy model
    /// in the library to allocate merely to answer metadata pushed the contract sweep past its
    /// 30-minute budget. Shape-aware checkpoints still provide the exact allocation plan when values
    /// are actually requested.
    /// </para>
    /// </remarks>
    /// <summary>
    /// This layer's own parameter storage state, as a single authoritative answer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="IsShapeResolved"/> answers a question about SHAPES. It was also being read as
    /// though it answered a question about STORAGE, and those two stopped agreeing the moment
    /// <see cref="ResolveShapesOnly(int[])"/> began resolving shapes while deliberately leaving
    /// weights unallocated. A boolean cannot express the resulting middle state, so every consumer
    /// that inferred storage from it silently took the wrong branch -- restoring into a layer that
    /// had no tensors to restore into.
    /// </para>
    /// <para>
    /// Consumers at a value boundary (count, read, restore, clone, serialize) must switch on this
    /// rather than on <see cref="IsShapeResolved"/>, so that a future state added to
    /// <see cref="ParameterReadiness"/> surfaces as a compiler-visible gap instead of a silently
    /// mistaken branch.
    /// </para>
    /// </remarks>
    internal ParameterReadiness OwnParameterReadiness
    {
        get
        {
            if (RegisteredTrainableParameterCount > 0) return ParameterReadiness.Materialized;

            // No registered storage. Distinguish "nothing to store" from "not stored YET", and
            // within the latter distinguish a resolvable shape from one still awaiting an input.
            bool hasCountableDeclaredParameters =
                TryGetOwnDeclaredParameterCount(out long declaredParameterCount, out _)
                && declaredParameterCount > 0;

            if (IsShapeResolved || ParametersAreConstructionSized || hasCountableDeclaredParameters)
            {
                return SupportsTraining || hasCountableDeclaredParameters
                    ? ParameterReadiness.ShapeResolvedUnmaterialized
                    : ParameterReadiness.ParameterFree;
            }

            return SupportsTraining
                ? ParameterReadiness.ShapeDeferred
                : ParameterReadiness.ParameterFree;
        }
    }

    private void EnsureMaterializedForParameterSurface()
        // Delegates rather than repeating the gate, so the write path and the explicit
        // MaterializeParameters() entry point cannot drift apart again -- and so this one
        // inherits the sub-layer recursion. Calling EnsureInitialized() directly here brought up
        // the composite and left its children as placeholders, which is how a restore into a
        // fresh composite still saw a short count after the parent had been materialized.
        => EnsureParametersMaterialized();

    /// <summary>
    /// Declares that this layer's weights are sized entirely by its constructor arguments, so they
    /// can be materialized before any input shape is known.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The default is <c>false</c> because most layers genuinely cannot size themselves until an
    /// input arrives, and allocating against the -1 shape sentinel overflows.
    /// <see cref="MultiHeadAttentionLayer{T}"/> is the counter-example: Q/K/V/O are
    /// <c>embeddingDimension</c> square and never depended on the input at all — only the sequence
    /// axis does — yet the shape gate held its allocation back, so it offered five placeholder
    /// tensors totalling zero scalars and a restore had 147,648 values with nowhere to put them.
    /// </para>
    /// <para>
    /// This is a statement about SHAPES, which is the author's job, not parameter plumbing, which
    /// is not: a layer says whether its weights depend on the input, and count, read and restore
    /// all follow from that one answer.
    /// </para>
    /// </remarks>
    protected virtual bool ParametersAreConstructionSized
        => DeclaredShapesAreFullyConcrete() || DeclaredSubLayerShapesCoverEveryChild();

    /// <summary>
    /// True when every registered sub-layer's input width is declared, with concrete axes.
    /// </summary>
    /// <remarks>
    /// A composite of its own holds no parameter shapes, so the derivation above answers false for
    /// every one of them and the declared-count fast path was unreachable for exactly the layers
    /// whose children are lazy. But a composite that states which width each child receives HAS
    /// said its size is known at construction -- that is the whole content of the claim -- and the
    /// count can then be derived without materializing anything, which is what
    /// <see cref="ParameterCount"/> needs to stay allocation-free while still agreeing with
    /// <see cref="GetParameters"/>.
    /// <para>
    /// Concreteness is already guaranteed by the declaration itself: it returns empty if any child
    /// is still null or any axis is still negative, so a non-empty one is a resolved one.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Fixes every child's dimensions without allocating, so a count folds the same graph a value
    /// read would.
    /// </summary>
    /// <remarks>
    /// The declaration is authoritative where one exists; the chain covers the rest, including
    /// children held in collections, which a per-field declaration cannot describe. Both are
    /// idempotent and both are already run by the value path, so this adds no state the layer would
    /// not have reached the moment anyone asked for its parameters.
    /// </remarks>
    private void ResolveSubLayerShapesForCounting()
    {
        // ONCE PER LAYER, and never re-entrantly. The walk below folds each child's ParameterCount,
        // which runs this same resolution for that child's subtree -- so without a latch a single
        // count re-walked every descendant once per ancestor, and the bring-up itself reads shapes
        // that can ask a child for its count again. That crashed the test host outright rather than
        // failing a test: UnitTests.TimeSeries died after 109 tests with "Test host process
        // crashed", and passed 115/115 with this method removed.
        //
        // Sound as a latch because it records SHAPES, which change only when the parameter set
        // does, and every such mutation already bumps the epoch this checks against.
        if (_subLayerShapesResolvedEpoch == System.Threading.Volatile.Read(ref s_parameterEpoch)) return;
        if (_subLayerShapeResolutionInProgress) return;

        var subs = GetSubLayers();
        if (subs is null || subs.Count == 0) return;

        _subLayerShapeResolutionInProgress = true;
        bool wasResolvingShapesOnly = IsResolvingShapesOnly;
        IsResolvingShapesOnly = true;
        try
        {
            BringUpDeclaredSubLayers();
            BringUpUndeclaredSubLayersByChain();
        }
        finally
        {
            IsResolvingShapesOnly = wasResolvingShapesOnly;
            _subLayerShapeResolutionInProgress = false;
        }

        // LATCH ONLY ON SUCCESS. Re-entry is prevented by the flag above; this epoch stamp means
        // "there is nothing left to resolve", and stamping it before the work conflated that with
        // "an attempt was made". A composite consulted once before its declaration was ready --
        // during construction, when an int field still reads zero -- was then locked out of every
        // later attempt in the same epoch, and its children stayed deferred for good.
        for (int i = 0; i < subs.Count; i++)
        {
            if (subs[i] is LayerBase<T> child && !child.IsShapeResolved) return;
        }

        _subLayerShapesResolvedEpoch = System.Threading.Volatile.Read(ref s_parameterEpoch);
    }

    /// <summary>
    /// Parameter epoch at which this layer last resolved its children's shapes for counting.
    /// </summary>
    private int _subLayerShapesResolvedEpoch = -1;

    /// <summary>Guards re-entry while a resolution pass is running.</summary>
    private bool _subLayerShapeResolutionInProgress;

    private bool DeclaredSubLayerShapesCoverEveryChild()
    {
        var declared = DeclaredSubLayerShapes();
        if (declared is null || declared.Count == 0) return false;

        var subs = GetSubLayers();
        if (subs is null || subs.Count == 0) return false;

        for (int i = 0; i < subs.Count; i++)
        {
            var child = subs[i];
            if (child is null) continue;

            bool covered = false;
            for (int j = 0; j < declared.Count; j++)
            {
                if (ReferenceEquals(declared[j].Child, child)) { covered = true; break; }
            }
            // A partially declared composite must NOT claim to be construction-sized: the children
            // it left out are the ones that would go missing from the total.
            if (!covered) return false;
        }
        return true;
    }

    /// <summary>
    /// True when every declared parameter axis is already a positive size, i.e. nothing this layer
    /// declares depends on an input that has not arrived.
    /// </summary>
    /// <returns>Whether the declared shapes can be allocated right now.</returns>
    /// <remarks>
    /// <para>
    /// This is the default answer to <see cref="ParametersAreConstructionSized"/>, derived rather
    /// than written per layer. Seven layer types declared that override by hand out of roughly 321;
    /// every other layer whose weights are sized entirely by its constructor had the same latent
    /// bug, and it surfaced as a short count on restore: a composite materialized only the children
    /// that happened to carry the override, so <c>TransformerEncoderBlock</c> counted its attention
    /// weights and silently omitted its two norms and both FFN projections, then rejected the saved
    /// vector as "Expected 4256 parameters, but got 12608".
    /// </para>
    /// <para>
    /// Derived at RUNTIME from the generated declarations rather than syntactically in the
    /// generator, because the axis grammar cannot answer it alone: an axis written as a plain
    /// constructor expression still reads back as the -1 lazy sentinel until the layer resolves,
    /// and <c>*</c> / <c>*(binding)</c> become -2. Asking the shapes what they currently are covers
    /// all three without a table of special cases.
    /// </para>
    /// <para>
    /// A layer that declares nothing answers false, exactly as before: silence is not a claim that
    /// the weights are construction-sized, and treating it as one would have every legacy layer
    /// allocate against an unknown shape.
    /// </para>
    /// </remarks>
    private bool DeclaredShapesAreFullyConcrete()
    {
        var declared = DeclaredParameterShapes();
        if (declared is null || declared.Count == 0) return false;

        for (int i = 0; i < declared.Count; i++)
        {
            var expected = declared[i].Expected;
            if (expected.Length == 0) return false;

            for (int axis = 0; axis < expected.Length; axis++)
            {
                // <= 0 covers both sentinels: -1 "not resolved yet" and -2 "adaptive".
                if (expected[axis] <= 0) return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Forces lazy weight allocation now (the same materialization the first <c>Forward</c> performs),
    /// so a caller can then read or write the layer's weights by reference through
    /// <see cref="GetTrainableParameters"/> / <see cref="CopyTrainableParametersFrom"/> instead of
    /// through a <see cref="GetParameters"/> copy.
    /// </summary>
    /// <remarks>
    /// The allocation-free entry point for foundation-scale parameter streaming (#1624). A flat
    /// <c>GetParameters()</c> concatenates every weight into one transient, multi-gigabyte
    /// <see cref="LinearAlgebra.Vector{T}"/>; at &gt;2.1B-parameter scale (FLUX/MMDiT) that both overflows
    /// the int-bounded array length AND GC-thrashes the heap into an <see cref="OutOfMemoryException"/>.
    /// Materializing once and streaming the resident tensors by reference avoids the transient copy.
    /// No-op for already-initialized layers and for lazy layers whose shape is not yet resolved (they
    /// have nothing to allocate until their first real forward).
    /// </remarks>
    internal void MaterializeParameters() => EnsureParametersMaterialized();

    /// <summary>
    /// Commits tensors installed by a generated/base trainable-parameter setter without recursively
    /// materializing child modules.
    /// </summary>
    /// <remarks>
    /// Copy-on-write cloning installs each graph node independently. A generated setter deliberately
    /// leaves a rebound-adoption signal for the common initialization lifecycle; if the clone is
    /// forwarded before that signal is consumed, a shape-only layer can run its first-forward
    /// reconciliation and allocate over the shared trained tensors. Calling the public recursive
    /// materialization boundary here would allocate descendants before their own COW slots are
    /// installed, defeating the memory guarantee. This own-node boundary consumes the signal and
    /// completes pending shape-only provenance while leaving every child to its graph-order turn.
    /// </remarks>
    internal void CommitTrainableParameterAdoption() => EnsureOwnParametersMaterialized();

    /// <inheritdoc />
    void IParameterSurfaceLifecycle.PrepareParameterSurface(ParameterSurfaceIntent intent)
    {
        EnsureDeclaredSubLayerStructure();
        if (intent != ParameterSurfaceIntent.Describe)
            EnsureMaterializedForParameterSurface();
    }

    /// <summary>
    /// Brings a sub-layer all the way up -- shape first, then weights -- so a composite's parameter
    /// surface does not depend on whether that sub-layer happened to see a forward pass.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The two steps cover the two states a sub-layer can be in, and each is a no-op in the other's
    /// case: <see cref="ResolveFromShape"/> returns immediately when the shape is already resolved,
    /// and <see cref="MaterializeParameters"/> declines when it is not. Calling only one of them
    /// leaves half the sub-layers behind, and which half depends on execution history -- in VideoCLIP,
    /// the video tower resolved because training ran data through it and the text tower did not, so
    /// the same layer type serialized 197,888 values in one tower and 16,452 in the other.
    /// </para>
    /// <para>
    /// A composite calls this from its own initializer, where the child input shapes are known; only
    /// the composite knows that its second feed-forward takes the feed-forward width rather than the
    /// embedding width. Everything after that -- when to materialize, and the recursion into
    /// grandchildren -- is the base's job, via <see cref="EnsureParametersMaterialized"/>.
    /// </para>
    /// </remarks>
    protected static void ResolveAndMaterialize(LayerBase<T>? child, int[] inputShape)
    {
        if (child is null) return;
        child.ResolveFromShape(inputShape);
        child.MaterializeParameters();
    }

    /// <summary>
    /// The sub-layers this composite owns, each paired with the input shape it takes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A composite overrides this with DATA -- which child receives which shape -- and gets the
    /// whole deferred-construction behaviour from the base: cheap construction, allocation on
    /// first real use, and a parameter surface that does not depend on execution history. Only
    /// the composite can know that its second feed-forward takes the feed-forward width rather
    /// than the embedding width, so that one fact is what it declares; deciding WHEN to allocate
    /// is not its job and it should not be repeating the flags and branches that decide it.
    /// </para>
    /// <para>
    /// Empty by default, which is correct for a leaf layer and for a composite that has not been
    /// migrated: <see cref="BringUpDeclaredSubLayers"/> then does nothing and the layer behaves
    /// exactly as it did before.
    /// </para>
    /// </remarks>
    protected virtual IReadOnlyList<(LayerBase<T>? Child, TensorShape InputShape)> DeclaredSubLayerShapes()
        => System.Array.Empty<(LayerBase<T>?, TensorShape)>();

    /// <summary>
    /// Gets whether generated metadata found child-layer fields whose structure may need to be
    /// constructed before this layer's allocation-free parameter manifest can be complete.
    /// </summary>
    /// <remarks>
    /// The source generator overrides this from the child fields themselves. It lets the base
    /// distinguish a genuinely parameter-free leaf from a lazy composite whose children do not
    /// exist until <see cref="EnsureInitialized"/> runs. Model and layer authors never override it.
    /// </remarks>
    protected virtual bool HasDeclaredSubLayerStructure => false;

    /// <summary>
    /// Whether the lazy initializer may construct declared child modules. The generator may skip
    /// that initializer for an exact runtime type only after proving its optional children are
    /// untouched by every reachable owner call. Unknown and inherited paths remain conservative.
    /// </summary>
    protected virtual bool NeedsDeclaredSubLayerInitialization => true;

    /// <summary>
    /// Wraps dimensions as a <see cref="TensorShape"/> without copying them.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="TensorShape"/> is the library's shape type -- an immutable readonly struct over the
    /// dimensions -- and it is what a declaration should be expressed in rather than a bare
    /// <c>int[]</c>. Its PUBLIC constructor defensively clones, and <c>ToArray()</c> clones again, so
    /// the obvious spelling would pay two copies to describe a shape that never changes. The internal
    /// wrap constructor exists for exactly this case and AiDotNet can reach it
    /// (<c>InternalsVisibleTo</c>), which is the same escape hatch ADNPERF001 points callers at when
    /// it rejects a throwaway <c>Shape.ToArray()</c>.
    /// </para>
    /// <para>
    /// The caller must not mutate the array afterwards. A declaration built once and cached satisfies
    /// that by construction, which is how it is meant to be used.
    /// </para>
    /// </remarks>
    protected static TensorShape ShapeOf(params int[] dims) => TensorShape.WrapUnsafe(dims);

    /// <summary>
    /// The trainable tensors this layer allocates for itself, each paired with the shape it must
    /// have once the layer's own shapes are resolved, and the role that names it.
    /// </summary>
    /// <remarks>
    /// <para>
    /// DATA, not policy -- the same division as <see cref="DeclaredSubLayerShapes"/>. Only the layer
    /// knows that its weights are <c>[inputSize, outputSize]</c> and its biases <c>[outputSize]</c>;
    /// what to DO when a restore has already filled those tensors is the base's business, and lives
    /// in <see cref="TryAdoptRestoredParameters"/> so that every lazy layer answers it identically.
    /// </para>
    /// <para>
    /// Return an empty list while the shapes are still unresolved (a lazy layer carries the -1
    /// sentinel until its first forward). An empty declaration means "I cannot say yet", and the
    /// base then leaves initialization alone.
    /// </para>
    /// </remarks>
    protected virtual IReadOnlyList<(Tensor<T>? Tensor, TensorShape Expected, PersistentTensorRole Role)>
        DeclaredParameterShapes()
        => System.Array.Empty<(Tensor<T>?, TensorShape, PersistentTensorRole)>();

    /// <summary>
    /// The same declared parameters as <see cref="DeclaredParameterShapes"/>, but WITHOUT their
    /// expected shapes — the tensor slots and their roles alone.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This exists because a lazy layer's honest answer to "what shape should this be" is "I do not
    /// know yet", while its answer to "which tensors do you own" is always known: the declarations
    /// are compiled in. Separating the two is what lets a restore proceed on a layer that cannot
    /// size itself — see <see cref="TryAdoptRestoredParameters"/>, where a checkpoint that carries
    /// real tensors is authoritative precisely when the layer has no shape of its own to check them
    /// against.
    /// </para>
    /// <para>
    /// Reads no dimension and computes no axis, so it is safe on an unresolved layer where
    /// <see cref="DeclaredParameterShapes"/> deliberately returns empty.
    /// </para>
    /// </remarks>
    protected virtual IReadOnlyList<(Tensor<T>? Tensor, PersistentTensorRole Role)>
        DeclaredParameterTensors()
        => System.Array.Empty<(Tensor<T>?, PersistentTensorRole)>();

    /// <summary>
    /// Concrete shapes used only to size adaptive parameter declarations without allocating them.
    /// </summary>
    /// <remarks>
    /// An adaptive axis is a wildcard for restore validation, but it can still have a known current
    /// size. The generator emits this parallel view for bound wildcard syntax such as
    /// <c>*(_inputSize)</c>: validation remains adaptive while the manifest can use the resolved
    /// input width. Empty means the validation shapes above are also the counting shapes.
    /// </remarks>
    protected virtual IReadOnlyList<TensorShape> DeclaredParameterCountShapes()
        => System.Array.Empty<TensorShape>();

    /// <summary>
    /// Copies allocation-free dimension state used by generated parameter declarations.
    /// </summary>
    /// <remarks>
    /// A configuration constructor can deliberately leave an input-sized axis unresolved while an
    /// enclosing graph resolves it without allocating weights. Source-generated layer overrides copy
    /// only the writable integral roots referenced by their parameter-shape declarations. This is a
    /// structural operation: it transfers no tensor, buffer, activation, or learned value.
    /// </remarks>
    protected virtual bool TryAdoptDeclaredParameterStructureFrom(LayerBase<T> source) => false;

    /// <summary>
    /// Attempts to align this layer's generated declaration dimensions with a same-typed source.
    /// </summary>
    internal bool TryAdoptDeclaredParameterStructure(LayerBase<T> source)
    {
        if (source is null || source.GetType() != GetType()) return false;
        return TryAdoptDeclaredParameterStructureFrom(source);
    }

    /// <summary>
    /// Gets whether this layer has at least one currently-enabled generated parameter-shape
    /// declaration, even when its axes are not resolved yet.
    /// </summary>
    /// <remarks>
    /// Generated code overrides this from the same <c>[TrainableParameter(Shape = ...)]</c>
    /// declarations that produce <see cref="DeclaredParameterShapes"/>. It preserves the semantic
    /// difference between "the shape contract is waiting" and "there are no parameter slots" when
    /// the latter method must temporarily return an empty list for a <c>-1</c> axis.
    /// </remarks>
    protected virtual bool HasActiveDeclaredParameterShapes => false;

    /// <summary>
    /// Gets whether exhaustive generated automation proved that this layer declares no persistent
    /// trainable state, buffers, or parameter-bearing children.
    /// </summary>
    protected virtual bool IsDeclaredParameterFree => false;


    /// <summary>
    /// Computes this layer's own parameter width from declared shapes without allocating lazy
    /// tensors. Child layers are intentionally excluded: the owning graph walk visits each child
    /// once with reference-identity deduplication.
    /// </summary>
    internal bool TryGetOwnDeclaredParameterCount(out long count, out bool materialized)
    {
        count = 0;
        materialized = true;

        var declared = DeclaredParameterShapes();
        var countShapes = DeclaredParameterCountShapes();
        int declaredCount = declared?.Count ?? 0;
        bool hasDistinctCountShapes = countShapes.Count == declaredCount;
        if (declaredCount > 0)
        {
            for (int i = 0; i < declaredCount; i++)
            {
                var (tensor, expected, _) = (declared ?? throw new InvalidOperationException("declared is null where it is required."))[i];
                if (tensor is not null && tensor.Length > 0 && tensor.Shape.Length > 0)
                {
                    count = checked(count + TrainableScalarCount(tensor));
                    continue;
                }

                var countShape = hasDistinctCountShapes ? countShapes[i] : expected;
                long expectedCount = 1;
                for (int axis = 0; axis < countShape.Length; axis++)
                {
                    int dimension = countShape[axis];
                    if (dimension <= 0) return false;
                    expectedCount = checked(expectedCount * dimension);
                }
                count = checked(count + expectedCount);
                materialized = false;
            }

        }
        else
        {
            if (HasActiveDeclaredParameterShapes)
            {
                materialized = false;
                return false;
            }
        }

        // Generated shape declarations can coexist with compatibility/runtime registrations.
        // The declaration list describes the fields the generator understands; it is not an
        // exhaustive replacement for the ordered value surface. APNet2, for example, materializes
        // additional trainable tensors on its first real forward. Ignoring those tensors here made
        // the manifest declare fewer values than GetParameters/GetParameterStateChunks emitted.
        // Fold every remaining OWN component from the same canonical enumeration as the value
        // walk, deduplicating declared tensors by reference and excluding child layers (the owner
        // recursively emits those as independent slots).
        var components = GetOrderedParameterComponents();
        bool sawOwnTrainableComponent = false;
        for (int componentIndex = 0; componentIndex < components.Length; componentIndex++)
        {
            var component = components[componentIndex];
            if (component.Kind == DeclaredParameterComponentKind.SubLayer)
                continue;

            var tensor = component.Tensor;
            if (tensor is null)
                continue;

            if (component.Kind == DeclaredParameterComponentKind.Trainable)
            {
                sawOwnTrainableComponent = true;
                bool alreadyDeclared = false;
                for (int declaredIndex = 0; declaredIndex < declaredCount; declaredIndex++)
                {
                    if (ReferenceEquals((declared ?? throw new InvalidOperationException("declared is null where it is required."))[declaredIndex].Tensor, tensor))
                    {
                        alreadyDeclared = true;
                        break;
                    }
                }
                if (alreadyDeclared)
                    continue;
            }

            if (tensor.Length == 0 || tensor.Shape.Length == 0)
            {
                if (component.Kind == DeclaredParameterComponentKind.Trainable
                    && HasUninitializedParameters)
                    return false;
                materialized = false;
                continue;
            }

            count = checked(count + TrainableScalarCount(tensor));
        }
        if (declaredCount == 0 && !sawOwnTrainableComponent && HasUninitializedParameters)
            return false;

        // A generated shape declaration predicts the complete local surface, while the ordered
        // component walk observes what is live now. Migration-era mixed layers can expose either a
        // larger lazy declaration or additional runtime-registered tensors, so choose the larger
        // complete view rather than adding them: generated and registered views commonly describe
        // the same storage and summing them double-counts recurrent and composite layers.
        long materializedCount = GetOwnMaterializedParameterCount();
        if (materializedCount > count) count = materializedCount;
        if (materializedCount >= count) materialized = true;

        return true;
    }

    /// <inheritdoc />
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout()
    {
        EnsureDeclaredSubLayerStructure();

        // The detailed manifest must observe the same allocation-free child-shape bring-up as
        // ParameterCount. Network-level manifests call this method directly instead of folding the
        // aggregate count, so omitting the walk left constructor-sized composite children marked
        // ShapeDeferred even though their owner had declared every input width. A subsequent value
        // read materialized those children and produced a longer vector than the manifest described.
        ResolveSubLayerShapesForCounting();

        // Preserve mixed readiness at the same granularity as the recursive value walk. A
        // composite is not one indivisible parameter slot: its own tensors and each child become
        // ready independently. Collapsing the whole subtree into a single aggregate meant one
        // deferred Dense child erased already concrete attention and normalization siblings from
        // the manifest, even though GetParameters() correctly emitted those values. The network
        // then had no principled count to report.
        //
        // Keeping one slot for this layer's own storage followed by child slots in registration
        // order also mirrors FillParameters exactly. That gives count, flat read, restore, chunks,
        // and checkpoint identity one structural source of truth without any model override.
        var slots = new List<ParameterSlotDescriptor>();
        var ownRole = OwnParametersFrozen ? ParameterSlotRole.Frozen : ParameterSlotRole.Trainable;
        var subs = GetSubLayers();
        bool hasParameterChildren = subs is not null && subs.Any(child =>
            child is not null && !IsSubLayerParameterFrozen(child));

        long ownMaterializedCount = GetOwnMaterializedParameterCount();
        if (!TryGetOwnDeclaredParameterCount(out long ownCount, out bool ownMaterialized))
        {
            slots.Add(new ParameterSlotDescriptor(
                "$", ownRole, ParameterReadiness.ShapeDeferred, null,
                materializedParameterCount: ownMaterializedCount));
        }
        else if (ownCount > 0 || !hasParameterChildren)
        {
            slots.Add(new ParameterSlotDescriptor(
                "$", ownRole,
                ownCount == 0
                    ? ParameterReadiness.ParameterFree
                    : ownMaterialized
                        ? ParameterReadiness.Materialized
                        : ParameterReadiness.ShapeResolvedUnmaterialized,
                ownCount,
                materializedParameterCount: ownMaterializedCount));
        }

        if (subs is not null)
        {
            for (int i = 0; i < subs.Count; i++)
            {
                var child = subs[i];
                if (child is null || IsSubLayerParameterFrozen(child)) continue;

                string prefix = $"children/{i:D8}";
                if (child is LayerBase<T> childBase)
                {
                    var childSlots = childBase.GetParameterLayout();
                    for (int slotIndex = 0; slotIndex < childSlots.Count; slotIndex++)
                    {
                        var childSlot = childSlots[slotIndex];
                        string stableId = childSlot.StableId == "$"
                            ? prefix
                            : prefix + "/" + childSlot.StableId;
                        slots.Add(new ParameterSlotDescriptor(
                            stableId,
                            childSlot.Role,
                            childSlot.Readiness,
                            childSlot.ParameterCount,
                            shape: childSlot.Shape,
                            elementType: childSlot.ElementType,
                            updatePolicy: childSlot.UpdatePolicy,
                            persistence: childSlot.Persistence,
                            ownership: childSlot.Ownership,
                            availability: childSlot.Availability,
                            materializedParameterCount: childSlot.MaterializedParameterCount));
                    }
                }
                else
                {
                    long count = child.ParameterCount;
                    slots.Add(new ParameterSlotDescriptor(
                        prefix,
                        ParameterSlotRole.Trainable,
                        count == 0
                            ? ParameterReadiness.ParameterFree
                            : ParameterReadiness.Materialized,
                        count,
                        materializedParameterCount: count));
                }
            }
        }

        if (slots.Count == 0)
        {
            slots.Add(new ParameterSlotDescriptor(
                "$", ParameterSlotRole.Trainable, ParameterReadiness.ParameterFree, 0));
        }

        return slots;
    }

    /// <summary>Counts only this layer's currently readable storage, excluding child layers.</summary>
    private long GetOwnMaterializedParameterCount()
    {
        long count = 0;
        var components = GetOrderedParameterComponents();
        for (int i = 0; i < components.Length; i++)
        {
            var component = components[i];
            if (component.Kind is DeclaredParameterComponentKind.Trainable
                or DeclaredParameterComponentKind.Buffer)
            {
                count = checked(count + ParameterComponentScalarCount(component));
            }
        }

        return count;
    }

    /// <summary>
    /// Whether this layer's declared parameter surface still has values left to materialize.
    /// </summary>
    /// <remarks>
    /// The value surface and the chunk surface must describe the same model, but only the chunk
    /// path materialized before it counted. A component whose weights are still lazy has no value
    /// slot to report, so it was silently skipped and the flat vector came out narrower than the
    /// manifest -- 904,740 against 954,084 on a cloned UNet predictor, which is what turned a
    /// Clone() into "Expected 904740 parameters, got 954084".
    ///
    /// Materializing unconditionally on the value path closes that gap but pays for it everywhere:
    /// preparing every layer on every enumeration recurses through each sub-layer tree repeatedly
    /// and lifts peak memory enough to abort a whole diffusion run (measured: the family aborted
    /// after 65 of 206 tests on a host crash where the unmodified base completed all 206).
    ///
    /// The declaration already knows which layers are the problem. It is computed from the
    /// generated manifest without allocating a value, and its materialized flag is false exactly
    /// for the layers whose slots would come up short. Gating on it leaves the already-resident
    /// majority untouched and reaches only the lazy remainder -- the same set the chunk path
    /// would have materialized anyway.
    /// </remarks>
    internal bool DeclaredSurfaceNeedsMaterialization()
        => TryGetDeclaredParameterCount(out _, out bool materialized) && !materialized;

    private bool TryGetDeclaredParameterCount(out long count, out bool materialized)
    {
        EnsureDeclaredSubLayerStructure();

        // Shapes, never weights. A declared child that has not resolved cannot report a declared
        // count, so the whole fast path fails and the caller falls back to the walk that sees a
        // deferred child as zero. Resolving under the shapes-only flag is what the declaration is
        // for -- it fixes the dimensions and allocates nothing, which is the one thing counting is
        // allowed to do (this property is read from Dispose and from fingerprinting, and
        // allocating there threw OutOfMemoryException on a 774M-parameter model).
        bool wasResolvingShapesOnly = IsResolvingShapesOnly;
        IsResolvingShapesOnly = true;
        try { BringUpDeclaredSubLayers(); }
        finally { IsResolvingShapesOnly = wasResolvingShapesOnly; }

        if (!TryGetOwnDeclaredParameterCount(out count, out materialized)) return false;

        var subs = GetSubLayers();
        if (subs is null) return true;
        for (int i = 0; i < subs.Count; i++)
        {
            var child = subs[i];
            if (child is null || IsSubLayerParameterFrozen(child)) continue;

            if (child is LayerBase<T> childBase)
            {
                if (!childBase.TryGetDeclaredParameterCount(
                        out long childCount, out bool childMaterialized))
                    return false;
                count = checked(count + childCount);
                materialized &= childMaterialized;
                continue;
            }

            long concreteCount = child.ParameterCount;
            if (concreteCount < 0) return false;
            count = checked(count + concreteCount);
            materialized &= concreteCount == 0 || child.IsShapeResolved;
        }
        return true;
    }

    /// <summary>
    /// Constructs a generated child-module graph in shape-only mode before reading its manifest.
    /// </summary>
    /// <remarks>
    /// A lazy composite can know its own input shape while its child fields are still null.
    /// Treating that state as parameter-free made a pre-read count smaller than the vector emitted
    /// by <see cref="GetParameters"/>, because that value read is the first operation that ran the
    /// composite initializer. The generator tells the base which layers own children; the base then
    /// runs their idempotent initializer under the same non-allocating shape-only guard used by
    /// architecture propagation. Leaf layers never enter this path, so a manifest query remains
    /// allocation-free even for foundation-scale models.
    /// </remarks>
    private void EnsureDeclaredSubLayerStructure()
    {
        if (!HasDeclaredSubLayerStructure || !NeedsDeclaredSubLayerInitialization) return;
        if (!IsShapeResolved && !ParametersAreConstructionSized) return;

        bool wasResolvingShapesOnly = IsResolvingShapesOnly;
        IsResolvingShapesOnly = true;
        try
        {
            EnsureInitializationSerialized();
        }
        finally
        {
            IsResolvingShapesOnly = wasResolvingShapesOnly;
        }
    }

    /// <summary>
    /// Keeps parameters that were supplied from outside before this layer initialized, instead of
    /// letting the lazy initializer allocate over them. Returns true when the caller should stop.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A restore -- deserialization, or graph-safe cloning -- binds real weight tensors into a layer
    /// that has never run a forward. The layer's own "have I initialized" latch is private and
    /// nothing outside can set it, so the next call to the initializer saw the latch still false and
    /// allocated fresh random weights straight over the loaded ones: a saved model reloading as a
    /// different model. Measured on a trained Transformer: 4,192 of 8,448 values in the encoder
    /// block moved across the restored model's FIRST Predict, while the trained source moved 0, and
    /// Predict came back 0.974 different.
    /// </para>
    /// <para>
    /// Three outcomes, and the middle one is the reason this cannot be a blanket "tensors exist, so
    /// skip": NOTHING supplied means initialize normally; EVERY tensor supplied AND conforming means
    /// keep what arrived; anything else -- a half-delivered set, or one whose shapes disagree with
    /// the resolved geometry -- is a broken lifecycle that must be reported rather than silently
    /// papered over in either direction. An earlier attempt that skipped whenever the tensors were
    /// merely non-empty swallowed exactly that case.
    /// </para>
    /// </remarks>
    protected bool TryAdoptRestoredParameters()
    {
        var declared = DeclaredParameterShapes();

        // NO SHAPE DECLARATION means this layer cannot validate geometry here. That includes both a
        // shaped declaration waiting on a -1 sentinel and a role-only [TrainableParameter] whose
        // dimensions are intentionally owned by the layer. Neither case means there are no slots:
        // DeclaredParameterTensors is the shape-independent source of truth below.
        //
        // When the layer has no shape of its own to check against, the CHECKPOINT is authoritative.
        // This is the same contract as PyTorch's LazyModuleMixin, where loading a state_dict into a
        // lazy module infers the module's shape from the saved tensors rather than demanding the
        // module already know it. There is nothing to validate against here and nothing to gain by
        // refusing: the saved tensors are the only statement of truth in the room.
        // The safety boundary is the caller, not HasActiveDeclaredParameterShapes:
        // EnsureInitializationCore reaches this method only after a generated setter has rebound the
        // trainable fields from an external parameter layout. Ordinary constructor tensors never set
        // that signal, so an eagerly allocated layer still runs its normal initializer.
        if (declared is null || declared.Count == 0)
            return TryAdoptRestoredParametersUnresolved();

        int supplied = 0, conforming = 0;
        for (int i = 0; i < declared.Count; i++)
        {
            var (tensor, expected, _) = declared[i];

            // RANK ZERO IS ALSO "not supplied". Length alone does not say it: a rank-0 placeholder
            // has Length 1, because the product of no dimensions is 1, so testing Length > 0 counted
            // an unallocated FeedForwardLayer placeholder as a delivered tensor and the partial-set
            // throw fired during ordinary construction ("received weights [] and biases []").
            // DenseLayer never showed this because its placeholders are [0, 0].
            if (tensor is null || tensor.Length == 0 || tensor.Shape.Length == 0) continue;
            supplied++;
            if (ShapeMatchesDeclared(tensor, expected)) conforming++;
        }

        if (supplied == 0) return false;

        if (conforming == declared.Count)
        {
            // Register them: the tensors are this layer's real parameters now, and the optimizer,
            // checkpointer and streaming pool all discover parameters through the registry.
            for (int i = 0; i < declared.Count; i++)
            {
                var (tensor, _, role) = declared[i];
                if (tensor is not null) RegisterTrainableParameter(tensor, role);
            }
            return true;
        }

        throw new InvalidOperationException(
            $"{GetType().Name} parameters do not conform to the resolved shape. " +
            $"Expected {DescribeDeclaredShapes(declared, expected: true)}, " +
            $"but received {DescribeDeclaredShapes(declared, expected: false)}.");
    }

    /// <summary>
    /// Adopts restored tensors on a layer that cannot yet state its own shapes, taking the
    /// checkpoint as authoritative.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The three outcomes mirror <see cref="TryAdoptRestoredParameters"/> exactly, minus the shape
    /// comparison there is no shape to make: NOTHING supplied means initialize normally; EVERY
    /// tensor supplied means adopt them; a PARTIAL set is a broken lifecycle and is reported rather
    /// than half-applied. Dropping the partial case here would have reopened the hole that method's
    /// remarks describe, on the one path where the layer is least able to notice.
    /// </para>
    /// <para>
    /// Shapes are not validated because validating them is precisely what this layer cannot do. The
    /// alternative -- refuse the restore -- is strictly worse: it discards known-good trained values
    /// in favour of a shape the layer admits it does not know.
    /// </para>
    /// </remarks>
    private bool TryAdoptRestoredParametersUnresolved()
    {
        var tensors = DeclaredParameterTensors();
        if (tensors is null || tensors.Count == 0) return false;

        int supplied = 0;
        for (int i = 0; i < tensors.Count; i++)
        {
            var tensor = tensors[i].Tensor;

            // Rank zero is also "not supplied", for the reason recorded in the sibling method: a
            // rank-0 placeholder has Length 1 because the product of no dimensions is 1.
            if (tensor is null || tensor.Length == 0 || tensor.Shape.Length == 0) continue;
            supplied++;
        }

        if (supplied == 0) return false;

        if (supplied != tensors.Count)
        {
            // Naming the unresolved roles is the difference between "something is partial" and a
            // diagnosis. Without it a caller sees only "1 of 2" and cannot tell whether the
            // checkpoint is truly damaged or the layer simply has a lazily-shaped weight that no
            // forward pass has sized yet.
            var unresolved = new List<string>();
            for (int i = 0; i < tensors.Count; i++)
            {
                var (tensor, role) = tensors[i];
                if (tensor is null)
                {
                    unresolved.Add($"{role}=<null>");
                }
                else if (tensor.Length == 0 || tensor.Shape.Length == 0)
                {
                    unresolved.Add($"{role}=[{string.Join(",", tensor.Shape)}]");
                }
            }

            throw new InvalidOperationException(
                $"{GetType().Name} received a partial parameter restore: {supplied} of " +
                $"{tensors.Count} declared tensors were supplied (unresolved: " +
                $"{string.Join("; ", unresolved)}). The layer cannot resolve its own " +
                "shapes yet, so the checkpoint is the only description of them, and an incomplete " +
                "one cannot be completed from anywhere else.");
        }

        for (int i = 0; i < tensors.Count; i++)
        {
            var (tensor, role) = tensors[i];
            if (tensor is not null) RegisterTrainableParameter(tensor, role);
        }

        return true;
    }

    private static bool ShapeMatchesDeclared(Tensor<T> tensor, TensorShape expected)
    {
        var actual = tensor.Shape;
        if (actual.Length != expected.Length) return false;
        for (int i = 0; i < actual.Length; i++)
        {
            // -2 is an axis the layer adapts rather than fixes, written as * in the attribute.
            // FeedForwardLayer resizes the first axis of its weights when a caller's feature width
            // disagrees, so pinning that axis here reported a broken restore on a healthy layer.
            if (expected[i] == -2) continue;
            if (actual[i] != expected[i]) return false;
        }
        return true;
    }

    private static string DescribeDeclaredShapes(
        IReadOnlyList<(Tensor<T>? Tensor, TensorShape Expected, PersistentTensorRole Role)> declared,
        bool expected)
    {
        var sb = new System.Text.StringBuilder();
        for (int i = 0; i < declared.Count; i++)
        {
            if (i > 0) sb.Append(i == declared.Count - 1 ? " and " : ", ");
            var (tensor, shape, role) = declared[i];
            sb.Append(role.ToString().ToLowerInvariant()).Append(" [");
            if (expected)
            {
                for (int d = 0; d < shape.Length; d++)
                {
                    if (d > 0) sb.Append(", ");
                    sb.Append(shape[d]);
                }
            }
            else if (tensor is null)
            {
                sb.Append("none");
            }
            else
            {
                var actual = tensor.Shape;
                for (int d = 0; d < actual.Length; d++)
                {
                    if (d > 0) sb.Append(", ");
                    sb.Append(actual[d]);
                }
            }
            sb.Append(']');
        }
        return sb.ToString();
    }

    /// <summary>
    /// True while a constructor is bringing this layer up WITHOUT allocating weights.
    /// </summary>
    /// <remarks>
    /// The sibling of <see cref="IsResolvingShapesOnly"/>, which covers an external shape walker.
    /// Both answer the same question -- is the caller asking for dimensions or for weights -- and
    /// <see cref="BringUpDeclaredSubLayers"/> is the only place that needs to read either.
    /// </remarks>
    protected bool IsConstructingShapesOnly { get; private set; }

    /// <summary>
    /// True once <see cref="BringUpDeclaredSubLayers"/> has actually ALLOCATED the declared
    /// children, as opposed to merely resolving their shapes.
    /// </summary>
    /// <remarks>
    /// A composite guards its initializer on this in addition to its own "children exist" flag,
    /// which is what keeps the initializer RE-ENTERABLE: construction satisfies "children exist"
    /// and leaves this false, and the first caller that genuinely needs weights performs the
    /// allocation on a second entry.
    /// </remarks>
    protected bool DeclaredSubLayerWeightsMaterialized { get; private set; }

    /// <summary>
    /// Runs this layer's initializer in shape-only mode, for an eager constructor that knows its
    /// dimensions and must not pay for its weights yet.
    /// </summary>
    /// <remarks>
    /// Measured on the layer this was extracted from: one LLaVA-NeXT-Video decoder layer
    /// (heads 32, ff 16384, embed 4096) cost 3,457 MB and 1,974 ms to construct eagerly, against
    /// 0.5 MB and 16 ms to resolve only its shapes -- and the model stacks about 30 of them, which
    /// is the difference between constructing and OutOfMemoryException.
    /// </remarks>
    protected void InitializeShapesWithoutAllocating()
    {
        IsConstructingShapesOnly = true;
        try { EnsureInitializationSerialized(); }
        finally { IsConstructingShapesOnly = false; }
    }

    /// <summary>
    /// Brings every child from <see cref="DeclaredSubLayerShapes"/> up to shapes, or all the way
    /// to weights, according to who is asking. Returns true when weights were allocated.
    /// </summary>
    /// <remarks>
    /// WHO IS ASKING DECIDES. A shape walker and a constructor want dimensions; anything else --
    /// a real forward, SetParameters, ApplyParameterLayout -- is about to use the weights. The
    /// allocating branch goes through <see cref="ResolveAndMaterialize"/> rather than either call
    /// alone, because a child left shape-only declines to materialize and a child that already
    /// has its shape ignores a second resolve.
    /// </remarks>
    protected bool BringUpDeclaredSubLayers()
    {
        var declared = DeclaredSubLayerShapes();
        if (declared is null || declared.Count == 0) return false;

        bool shapesOnly = IsResolvingShapesOnly || IsConstructingShapesOnly;
        for (int i = 0; i < declared.Count; i++)
        {
            var (child, shape) = declared[i];
            if (child is null) continue;

            // The backing dimensions, NOT ToArray(). ResolveShapesOnly/ResolveFromShape take int[]
            // and ToArray() would clone one per child per call purely to hand it straight back --
            // the throwaway copy ADNPERF001 exists to reject. The field is internal and AiDotNet is
            // an InternalsVisibleTo friend, and a cached declaration is never mutated.
            int[] dims = shape._dims ?? System.Array.Empty<int>();
            if (dims.Length == 0) continue;

            if (shapesOnly) child.ResolveDeclaredSubLayerShapeOnly(dims);
            else ResolveAndMaterialize(child, dims);
        }

        if (shapesOnly) return false;
        DeclaredSubLayerWeightsMaterialized = true;
        return true;
    }

    /// <summary>
    /// Forces lazy parameter allocation now (the hook <see cref="MaterializeParameters"/> drives).
    /// </summary>
    /// <remarks>
    /// Default: routes through <see cref="EnsureInitialized"/> when the shape is resolved and the layer is
    /// not yet initialized. A layer whose deferred-weight mechanism is distinct from shape-lazy init — e.g.
    /// one whose <see cref="EnsureInitialized"/> is owned by the <c>[TrainableParameter]</c> source generator
    /// and therefore cannot be overridden — overrides this hook to allocate its weights directly.
    /// </remarks>
    protected virtual void EnsureParametersMaterialized()
    {
        EnsureOwnParametersMaterialized();
        InvalidateReboundDeclaredParameterComponents();

        // Then the children, because a composite's parameter surface IS its children's:
        // ParameterCount, GetParameters and SetParameters all fold GetSubLayers(). Materializing
        // only the parent leaves that surface partial in exactly the way a checkpoint cannot
        // tolerate -- a fresh TransformerEncoderLayer answered 36 where a trained one holds 576,
        // and the 540 restored values had nowhere to go. Recursing here is what lets a composite
        // stay correct with NO override of its own: the base already knows the children, so
        // asking each of them the same question is the whole implementation. EnsureInitialized
        // is idempotent, so re-entry through a diamond costs a branch.
        //
        // DECLARED children first. BringUpDeclaredSubLayers was written for exactly this moment and
        // nothing in this class called it -- two layers in the library invoked it by hand and every
        // other composite's [SubLayerInput] declaration was inert. That made declaring a width
        // actively HARMFUL: the chain below returns early once a declaration exists, so a layer that
        // gained one stopped materializing its children altogether and reported an empty parameter
        // surface from both sides. Agreeing at zero is not agreement, and a sweep comparing the two
        // surfaces cannot tell the difference -- SwinPatchMerging, ClozeAttention and
        // TransformerEncoderLayer all sat at 0 == 0 looking fixed.
        //
        // The chain stays as the fallback for composites that declare nothing, and still guards
        // itself on the declaration being empty, so the two never both run.
        BringUpDeclaredSubLayers();
        BringUpUndeclaredSubLayersByChain();

        var subs = GetSubLayers();
        if (subs is not null)
        {
            for (int i = 0; i < subs.Count; i++)
            {
                if (subs[i] is LayerBase<T> child) child.EnsureParametersMaterialized();
            }
        }

        TryApplyPendingParameterRestore();
    }

    /// <summary>
    /// Sizes an un-annotated composite's children by walking them in order, taking each one's input
    /// from the previous one's OUTPUT.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="DeclaredSubLayerShapes"/> stays authoritative and this runs only when it is empty:
    /// a composite that states which child receives which width has answered better than any
    /// traversal can. But the generator emits that declaration only from <c>[SubLayerInput]</c>,
    /// which exactly two layers in the library carry, so every other composite offered nothing and
    /// its children stayed placeholders — a fresh <c>TransformerEncoderBlock</c> held its attention
    /// and both norms but neither feed-forward projection, counting 16,704 against a saved 33,280.
    /// </para>
    /// <para>
    /// Reading OUTPUTS is what makes this exact rather than heuristic. A block's widths are not
    /// uniform — its feed-forward expands to the FFN width and contracts back — but each child's
    /// input is, by construction, whatever the child before it produced, so the walk derives the
    /// expansion without knowing such a thing exists.
    /// </para>
    /// <para>
    /// A child that refuses the shape is SKIPPED, not treated as the end of the walk. Attention
    /// declines a bare width and is also the first child of every transformer block, so aborting
    /// there stopped the traversal before it reached the projections that needed it — the walk went
    /// nowhere while looking like it ran. Its output width is still known, so the chain continues.
    /// </para>
    /// <para>
    /// Sequential composites are what this describes. A branching one resolves a child to the wrong
    /// width, produces the wrong total, and is reported by the caller's count check exactly as
    /// today: the failure stays loud, which matters more than breadth here.
    /// </para>
    /// </remarks>
    private void BringUpUndeclaredSubLayersByChain()
    {
        // A DECLARATION COVERS ITS OWN CHILDREN, NOT THE WHOLE COMPOSITE. Returning outright the
        // moment one existed made a PARTIAL declaration worse than none: VGGish can state the widths
        // of the two dense layers after its flatten and cannot state the convolutions', because its
        // own input is [-1, -1], and declaring the pair it knows silenced the walk for the ten it
        // does not -- so the count lost exactly those children. Chain the undeclared remainder
        // instead, and let a declared child contribute its output width to whatever follows it.
        var declared = DeclaredSubLayerShapes();

        // EMPTY MEANS TWO DIFFERENT THINGS and only HasDeclaredSubLayerStructure separates them. A
        // layer that declares widths returns empty while any declared child is still null, which is
        // the ordinary state PART-WAY THROUGH ITS OWN CONSTRUCTOR -- and registration happens there,
        // so the chain ran at exactly that moment, sized the children it could already see from this
        // layer's own input, and those wrong widths stuck. WordCharEmbedding's word projection came
        // up 7 wide, the packed id width, against the 10-wide vocabulary its checkpoint holds.
        // Waiting costs nothing: whoever needs the shapes asks again once the declaration is ready.
        if (declared is { Count: 0 } && HasDeclaredSubLayerStructure) return;

        var subs = GetSubLayers();
        if (subs is null || subs.Count == 0) return;

        bool IsDeclaredChild(ILayer<T> candidate)
        {
            if (declared is null) return false;
            for (int i = 0; i < declared.Count; i++)
            {
                if (ReferenceEquals(declared[i].Child, candidate)) return true;
            }
            return false;
        }

        int[] width;
        try
        {
            width = GetInputShape();
        }
        catch (Exception)
        {
            // A composite that cannot describe its own input cannot seed the walk.
            return;
        }

        if (width is null || width.Length == 0) return;

        for (int i = 0; i < subs.Count; i++)
        {
            if (subs[i] is not LayerBase<T> child) continue;

            bool isDeclared = IsDeclaredChild(subs[i]);

            if (!isDeclared && !child.IsShapeResolved && System.Array.TrueForAll(width, d => d > 0))
            {
                var batched = new int[width.Length + 1];
                batched[0] = 1;
                System.Array.Copy(width, 0, batched, 1, width.Length);

                foreach (var candidate in new[] { width, batched })
                {
                    try
                    {
                        child.ResolveFromShape(candidate);
                        break;
                    }
                    catch (Exception)
                    {
                        // Wrong convention, or a child that does not take a bare width at all.
                    }
                }
            }

            try
            {
                var produced = child.GetOutputShape();
                if (produced is { Length: > 0 } && System.Array.TrueForAll(produced, d => d > 0))
                    width = produced;
            }
            catch (Exception)
            {
                // Without this child's output the next input is unknown, so stop rather than
                // resolve the remaining children against a stale width.
                return;
            }
        }
    }

    /// <summary>
    /// Materializes only the state owned directly by this layer, leaving child layers deferred.
    /// The chunked model surface uses this boundary so asking for the first chunk does not bring an
    /// entire paper-scale hierarchy into memory before the iterator can yield.
    /// </summary>
    /// <summary>
    /// Finishes an initialization that <see cref="ResolveShapesOnly"/> deliberately left half-done,
    /// for a caller that is about to read or write the parameter surface.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="ResolveShapesOnly"/> resolves the dimensions WITHOUT allocating, because eager
    /// initialization would consume RNG state and perturb subsequent training. That leaves a state
    /// no other flag describes: <see cref="IsShapeResolved"/> is true while the weights are still
    /// placeholders, and <see cref="ResolveFromShape"/> — the one entry point that would allocate —
    /// returns immediately on exactly that condition. A restore then arrived at a Conv1DLayer whose
    /// shape claimed to be known and whose kernels were still [0,0,0,0], so the base compared 5,632
    /// incoming values against a surface of 0 and rejected the payload.
    /// </para>
    /// <para>
    /// Only on the parameter-surface path, never for ordinary shape queries — deferring allocation
    /// is the entire point of <see cref="ResolveShapesOnly"/> and this must not undo it. Here the
    /// RNG concern does not apply: the caller is about to overwrite these weights with restored
    /// values, so the freshly initialized ones never survive to influence training.
    /// </para>
    /// <para>
    /// Both shape conventions are tried because <see cref="InputShape"/> describes one sample for
    /// some layers and the full batched input for others: Conv1DLayer resolves to [channels, length]
    /// but reads <c>input.Shape[2]</c>, so the bare shape throws on rank and only the batched form
    /// initializes it. Asking the layer rather than assuming is what keeps this in the base.
    /// </para>
    /// </remarks>
    private void CompleteShapeOnlyResolutionIfPending()
    {
        if (!_shapeOnlyResolutionPendingFirstForward) return;

        var resolved = InputShape;
        if (resolved is null || resolved.Length == 0) return;
        for (int i = 0; i < resolved.Length; i++)
        {
            if (resolved[i] <= 0) return;
        }

        var batched = new int[resolved.Length + 1];
        batched[0] = 1;
        System.Array.Copy(resolved, 0, batched, 1, resolved.Length);

        foreach (var candidate in new[] { batched, resolved })
        {
            try
            {
                EnsureInitializedFromInput(ShapeProbeTensor(candidate));
                return;
            }
            catch (Exception)
            {
                // Wrong convention for this layer; try the other. If neither works the layer keeps
                // whatever it had and the caller's count check reports the shortfall as before.
            }
        }
    }

    /// <summary>
    /// Allocates weights the layer defers by a mechanism of its own (not shape-lazy initialization), so every walk of
    /// the layer's own parameter state sees them. Without it the read walk of a fresh layer skipped them while a walk
    /// that had gone through <see cref="EnsureParametersMaterialized"/> held them, and the two no longer lined up.
    /// </summary>
    private protected virtual void MaterializeDeferredOwnWeights()
    {
    }

    private void EnsureOwnParametersMaterialized()
    {
        MaterializeDeferredOwnWeights();
        // NOT gated on IsInitialized. The base declares `public virtual bool IsInitialized => true;`
        // and only 6 of ~201 layers override it, so `!IsInitialized` was false for almost every
        // layer in the library and this hook did nothing: measured 0 of VideoCLIP's 80 layers
        // materialized. That silence is what made the save side write a manifest describing fewer
        // tensors than a trained instance holds. EnsureInitialized is idempotent by contract --
        // every implementation latches on its own flag -- so calling it unconditionally is free
        // for a layer that is already up, and is the only thing that works for the 195 layers
        // that never told the base they were down.
        // A layer can know every PARAMETER dimension while leaving unrelated data axes dynamic.
        // ConvolutionalLayer.WithInputDepth is the canonical case: channel counts and kernel size
        // fully determine its weights, while image height/width correctly remain unresolved. Its
        // generated declaration is therefore a stronger readiness signal than IsShapeResolved.
        // This is an explicit value boundary, so materializing a countable declaration is expected;
        // bare ParameterCount remains allocation-free.
        bool hasCountableDeclaredParameters =
            TryGetOwnDeclaredParameterCount(out long declaredParameterCount, out _)
            && declaredParameterCount > 0;
        if (IsShapeResolved || ParametersAreConstructionSized || hasCountableDeclaredParameters)
        {
            CompleteShapeOnlyResolutionIfPending();
            EnsureInitializationSerialized();
            // #1715: register the just-materialized streaming weights with the pool so transparent
            // auto-eviction can page them out — the forward path does this via
            // EnsureInitializedFromInput → RegisterStreamingWeightsWithPool, but the
            // parameter-materialization path (GetParameterChunks on foundation-scale predictors)
            // reaches EnsureInitialized directly. Without registration, AllocateStreaming's
            // ReserveBytes finds nothing to evict and the full (~25 GB for FLUX) weight set
            // accumulates on the GC heap → OOM. No-op when streaming is inactive
            // (UseStreamingAllocator false) or the weights aren't streaming-backed (idempotent).
            RegisterStreamingWeightsWithPool(releasePoolEntryOnceMapped: true);
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Default implementation: a layer is shape-resolved when both InputShape and OutputShape
    /// are non-null and contain no <c>-1</c> placeholders. Lazy-shape layers (PyTorch-style
    /// LazyConv2d/LazyLinear analogs) override <see cref="OnFirstForward"/> to resolve dims
    /// from the actual input on the first forward call; this property flips false → true at
    /// that point.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// <para>
    /// A dynamic axis in the OUTPUT shape is a declaration, not an unfinished one: a convolution
    /// over a variable-length signal, or an attention block that preserves its input's sequence
    /// length, cannot name that axis and must not pretend to. Treating such a layer as permanently
    /// unresolved is what the paragraph on <c>_firstForwardRan</c> below warns about, and it broke
    /// two separate things: first-forward setup re-ran on every pass, and — because both the
    /// generated parameter accessors and the deserialization path gate on this property —
    /// <c>SetParameters</c> silently skipped such a layer, so a restored model came back with its
    /// trained weights dropped.
    /// </para>
    /// <para>
    /// The question this property answers is therefore whether the layer's PARAMETERS can be sized,
    /// and those are derived from the input shape alone. A dynamic output axis never becomes
    /// concrete no matter how long you wait, so including it here would make those layers
    /// permanently second-class. Callers that genuinely need concrete output dimensions ask for
    /// them explicitly through <see cref="LayerShape.TryGetConcrete"/> or
    /// <see cref="LayerShape.RequireConcrete"/>, which fail loudly rather than reading a sentinel
    /// as a size.
    /// </para>
    /// </remarks>
    public virtual bool IsShapeResolved =>
        InputShape is not null && OutputShape is not null
        // A layer that resolved while deliberately keeping a declared-free axis dynamic IS
        // resolved. Reading the surviving -1 as "not resolved yet" would re-run first-forward
        // setup on every pass and leave a sequence-length-agnostic block permanently unresolved.
        && (_resolvedWithDeclaredFreeAxes || !ShapeContainsSentinel(InputShape));

    /// <summary>
    /// <c>true</c> when this layer will have trainable parameters but cannot size them yet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The counterpart to PyTorch's <c>LazyModuleMixin.has_uninitialized_params()</c>. It exists so
    /// that "this layer has no parameters" (a LayerNormalization-free activation, a dropout) is
    /// distinguishable from "this layer's parameter count is not knowable yet" (a convolution whose
    /// input channel count arrives with the first input).
    /// </para>
    /// <para>
    /// Without this distinction the only way to keep a "models have learnable parameters" check
    /// passing before the first forward was for <see cref="ParameterCount"/> to invent a number,
    /// which then contradicted <see cref="GetParameters"/> — the count claimed weights the flat
    /// vector did not contain, and every caller pairing the two broke. PyTorch refuses the question
    /// instead: <c>UninitializedParameter.numel()</c> raises. Answering it honestly is strictly more
    /// useful than either lying or throwing, and costs nothing at runtime.
    /// </para>
    /// </remarks>
    public virtual bool HasUninitializedParameters => false;

    /// <summary>
    /// <c>true</c> once first-forward setup has run, whether or not every axis ended up concrete.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="EnsureInitializedFromInput"/> used to gate first-forward setup on
    /// <see cref="IsShapeResolved"/>, which asks whether every declared axis is a concrete
    /// number. That is a different question from "has this layer been set up", and the two come
    /// apart for any layer with a genuinely dynamic axis.
    /// </para>
    /// <para>
    /// A transformer decoder is the clear case: its parameters depend only on the embedding
    /// width, known as soon as it sees an input, but its OUTPUT length is the target length and
    /// changes call to call. Gating on "every axis concrete" forced it to choose between
    /// declaring a length it does not keep -- UDOP's decoder declared [4, 32] then produced
    /// [2, 32] -- and never counting as set up, re-running setup on every pass.
    /// </para>
    /// </remarks>
    private bool _firstForwardRan;

    // Shape-only resolution deliberately does not mean that a real input has been observed. The
    // network-level shape walker can only approximate a custom/branched forward as a sequential
    // chain, so a layer that derives runtime state from the input must get one reconciliation hook
    // before its first real compute. Without this distinction, a guessed shape can permanently size
    // LayerNorm parameters or structural output metadata even though _firstForwardRan is still false.
    private bool _shapeOnlyResolutionPendingFirstForward;

    /// <summary>
    /// Proactively declares this layer's parameter shapes WITHOUT requiring a forward pass.
    /// Returns <c>true</c> if the layer is in a state where shape-dependent post-processing
    /// (LoRA wrapping, parameter introspection, ONNX export prep) can run successfully —
    /// either because <see cref="IsShapeResolved"/> is already <c>true</c> OR because the
    /// override has materialised enough internal state (e.g. allocated weight matrices from
    /// constructor-known dims) for those downstream consumers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// AiDotNet#1370: lets <see cref="AiModelBuilder{T, TInput, TOutput}"/>'s LoRA wrap path
    /// skip its warmup forward when every layer in the network can declare shape from ctor
    /// args alone — matching PyTorch / HuggingFace PEFT's construction-time-shape model
    /// without giving up the lazy-shape flexibility AiDotNet needs for PyTorch-style
    /// <c>LazyConv2d</c> / <c>LazyLinear</c> analogs.
    /// </para>
    /// <para>
    /// <b>Default implementation:</b> returns <see cref="IsShapeResolved"/>. Layers whose
    /// constructor carries the full shape (e.g. <see cref="FullyConnectedLayer{T}"/>) already
    /// satisfy <see cref="IsShapeResolved"/> at construction time and need no override.
    /// </para>
    /// <para>
    /// <b>Layers that should override:</b> lazy-init layers whose constructor carries enough
    /// info to allocate their weight matrices (e.g. <see cref="MultiHeadAttentionLayer{T}"/>
    /// with <c>headCount × headDimension</c> known but sequence length unknown). The override
    /// should allocate weights, optionally call <see cref="ResolveShapes"/> if a usable input
    /// shape can be synthesised, and return <c>true</c>. Returning <c>true</c> while
    /// <see cref="IsShapeResolved"/> remains <c>false</c> is acceptable when the caller
    /// (LoRA wrap, etc.) needs weight shapes rather than full I/O shapes — document the
    /// asymmetry on the override.
    /// </para>
    /// <para>
    /// <b>Layers that CANNOT override to return true:</b> any layer whose output shape
    /// depends on input tensor properties beyond what the constructor captures (e.g.
    /// PyTorch-style <c>LazyConv2d</c> that infers <c>inChannels</c> from the first input).
    /// Those should leave the default behavior — the warmup forward stays as the fallback.
    /// </para>
    /// </remarks>
    /// <returns>
    /// <c>true</c> if the layer is ready for shape-dependent post-processing;
    /// <c>false</c> if a forward pass is still required to materialise shape.
    /// </returns>
    /// <remarks>
    /// Visibility: <c>internal</c>. This is shape-oracle orchestration plumbing
    /// for <see cref="AiModelBuilder"/> and other in-assembly callers (LoRA
    /// warmup elimination per #1370); end users interact with the builder/result
    /// API only and should not see this hook on the public layer surface.
    /// Per PR #1388 review.
    /// </remarks>
    internal virtual bool TryDeclareShape() => IsShapeResolved;

    /// <summary>
    /// Why this layer's training forward cannot be compiled once and replayed, or null when it can.
    /// </summary>
    /// <remarks>
    /// This is the layer-level source of <see cref="AiDotNet.Training.FusedTrainingStepRequest{T}.GraphBreakReason"/>. A
    /// network collects it from every layer at any depth, and a non-null reason keeps the step on the eager tape. The
    /// case it covers is a layer whose gradient is defined by a tape step the compiled plan cannot reproduce, such as
    /// a caller-supplied backward function. The plan differentiates the traced forward ops, so it would silently train
    /// on a different gradient.
    /// </remarks>
    internal virtual string? CompiledTrainingGraphBreakReason => null;

    /// <summary>
    /// Sub-layers whose tables are indexed by position (sequence position, 2-D coordinate) rather than by token. Optimizers
    /// that treat token embeddings specially (Muon's <c>OrthogonalizeEmbeddingAndHead</c>) keep these on their elementwise
    /// step whatever the layer types are named. Empty by default.
    /// </summary>
    internal virtual IEnumerable<ILayer<T>> PositionIndexedSubLayers => Array.Empty<ILayer<T>>();

    /// <summary>
    /// Why this layer's inference forward cannot be traced once and replayed, or null when it can.
    /// </summary>
    /// <remarks>
    /// A compiled inference plan records tensor operations. A layer that derives part of its computation from the
    /// input's VALUES on the host (for example hashed table indices computed from token ids) would replay the traced
    /// input's host result for every later input of the same shape. A network collects this from every layer at any
    /// depth, and a non-null reason keeps its predictions on the eager forward.
    /// </remarks>
    internal virtual string? CompiledInferenceGraphBreakReason => null;

    private static bool ShapeContainsSentinel(int[] shape)
    {
        for (int i = 0; i < shape.Length; i++)
        {
            if (shape[i] < 0) return true;
        }
        return false;
    }

    /// <summary>
    /// Hook fired once when a deferred-shape layer sees its first input. Override to
    /// read <paramref name="input"/>.Shape, compute the layer's output shape, allocate
    /// weights, and call <see cref="ResolveShapes"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// PyTorch-style lazy layers (e.g. a convolution constructed with only outputDepth + kernelSize)
    /// set their <see cref="InputShape"/> / <see cref="OutputShape"/> to placeholders containing
    /// <c>-1</c> in the dynamic axes. <see cref="EnsureInitializedFromInput"/> calls this hook
    /// before the rest of forward executes; the override resolves shapes and finishes weight
    /// initialization. Calls after the first are short-circuited by the <see cref="IsShapeResolved"/>
    /// gate, so the override only runs once per layer instance.
    /// </para>
    /// </remarks>
    /// <param name="input">The input tensor whose shape determines the deferred dims.</param>
    protected virtual void OnFirstForward(Tensor<T> input)
    {
        // Shape-preserving layers adopt the incoming shape. Everything else defers to its own
        // override; the base default stays a no-op so no existing layer changes behaviour.
        if (!IsShapePreserving) return;

        var shape = input.Shape.ToArray();
        if (shape.Length < 2) return;

        ResolveShapes(SampleShapeOf(shape), SampleShapeOf(shape));
    }

    /// <summary>
    /// The per-sample shape a rank-agnostic layer declares for <paramref name="inputShape"/>: the shape without its
    /// leading batch axis, or the whole shape when the shape being resolved already is one sample's
    /// (<see cref="ShapeProbeIsSampleShape"/>).
    /// </summary>
    private protected int[] SampleShapeOf(int[] inputShape)
    {
        // Only a layer that declares through this rule records the walk's per-sample shape as its declaration; a
        // layer with its own resolution (a transformer block keeping its sequence axis dynamic) declared something
        // else, and replacing that with the first input's concrete shape pinned an axis it never fixes.
        if (ShapeProbeIsSampleShape) _declaredFromSampleShapeProbe = true;
        if (ShapeProbeIsSampleShape || inputShape.Length < 2) return (int[])inputShape.Clone();
        var perSample = new int[inputShape.Length - 1];
        Array.Copy(inputShape, 1, perSample, 0, perSample.Length);
        return perSample;
    }

    /// <summary>
    /// True while <see cref="ResolveShapesOnlyFromSampleShape"/> is on the stack: the shape reaching
    /// <see cref="OnFirstForward"/> is one sample's, with no batch axis in front.
    /// </summary>
    /// <remarks>
    /// A layer that accepts any rank reads its sample shape as "the input without its leading axis", which is right
    /// for a real input and wrong for a per-sample shape: after a convolution reporting <c>[64, 32, 32]</c> an
    /// activation declared <c>[32, 32]</c>, the next layer rejected a rank-2 image, and the network's shape walk
    /// stopped there with every later layer unsized.
    /// </remarks>
    private protected bool ShapeProbeIsSampleShape { get; private set; }

    // Set when the rank-agnostic rule (SampleShapeOf) declared this layer from a per-sample shape during a shape-only
    // walk. That shape is the walk's inference, so the first real input replaces it, exactly as if the walk had not
    // run. A layer that resolves itself another way keeps its own declaration.
    private bool _declaredFromSampleShapeProbe;

    /// <summary>
    /// <see cref="ResolveShapesOnly"/> for a shape that describes one sample (another layer's
    /// <see cref="GetOutputShape"/>), not a batched input. Only layers that read
    /// <see cref="ShapeProbeIsSampleShape"/> treat it differently.
    /// </summary>
    internal void ResolveShapesOnlyFromSampleShape(int[] sampleShape)
    {
        if (IsShapeResolved) return;
        _declaredFromSampleShapeProbe = false;
        ShapeProbeIsSampleShape = true;
        try
        {
            ResolveShapesOnly(sampleShape);
        }
        finally
        {
            ShapeProbeIsSampleShape = false;
        }

        _declaredFromSampleShapeProbe &= IsShapeResolved;
    }

    /// <summary>
    /// Reconciles state derived during shape-only propagation with the first tensor the layer
    /// actually receives. The default is a no-op because constructor-sized and ordinary lazy
    /// layers have no runtime-only state to revise. Shape-polymorphic layers override this hook.
    /// </summary>
    /// <remarks>
    /// This hook is invoked only when <see cref="ResolveShapesOnly(int[])"/> ran before the first
    /// real forward. It does not weaken eager constructor contracts: an eagerly resolved layer
    /// that was never shape-walked continues to treat its construction-time dimensions as binding.
    /// </remarks>
    protected virtual void ReconcileShapeOnlyResolution(Tensor<T> input)
    {
    }

    /// <summary>
    /// <c>true</c> for layers whose output has exactly the same shape as their input.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Such layers declare wildcard shapes because they accept anything, and
    /// <see cref="GetOutputShape"/> returns the DECLARED shape — so without this they keep
    /// reporting <c>[-1]</c> even after being resolved. Anything that walks a layer list deriving
    /// each layer's input from the previous layer's output then hits a wildcard and stops, which
    /// leaves every subsequent layer lazy.
    /// </para>
    /// <para>
    /// Keras takes the opposite default: <c>Layer.compute_output_shape</c> returns the input shape
    /// unchanged unless a layer overrides it. This flag is the opt-in equivalent — nothing changes
    /// for a layer that does not set it.
    /// </para>
    /// </remarks>
    protected virtual bool IsShapePreserving => false;

    /// <summary>
    /// Verifies, once, that what <see cref="Forward"/> actually produced matches the shape this
    /// layer reports.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Neither PyTorch nor Keras does this. PyTorch has no static shape contract to check; Keras
    /// computes output shapes but never reconciles them against a real forward. A layer that
    /// reports one shape and produces another is silently wrong, and the damage shows up far from
    /// the cause.
    /// </para>
    /// <para>
    /// Every defect of this class found while stabilising the generated model suites was exactly
    /// that disagreement, and each took hours to locate by hand: ABINet reporting 1,718,624
    /// parameters where the same model after a forward reported 4,281,376; ReshapeLayer counting
    /// 256 elements against a 131072-element target; APNet2's restored clone predicting
    /// differently from the model it was cloned from. This turns all of them into an immediate,
    /// named failure at the layer that caused it.
    /// </para>
    /// <para>
    /// Runs only on the first forward after resolution, so it costs one shape comparison per layer
    /// per model instance.
    /// </para>
    /// </remarks>
    /// <param name="output">The tensor <see cref="Forward"/> returned.</param>
    /// <summary>
    /// How this layer's output shape follows from its input shape. <see cref="ShapeRelationKind.Unknown"/>
    /// by default, which checks nothing.
    /// </summary>
    /// <remarks>
    /// Declaring one turns a shape mismatch from "this layer's number is wrong" into a statement
    /// about WHERE the wrong number came from — see <see cref="ShapeRelationKind"/>. Opt-in on
    /// purpose: a layer that has not declared a relation behaves exactly as before.
    /// </remarks>
    protected internal virtual ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Unknown;

    /// <summary>
    /// Given this layer's DECLARED output shape and its relation, the input shape that declaration
    /// implies — or <c>null</c> when the relation cannot be inverted.
    /// </summary>
    /// <remarks>
    /// Only relations that preserve the axes in question are invertible. Identity inverts exactly;
    /// ChannelOnly inverts on the spatial axes but says nothing about the channel count; the
    /// convolution formula is not invertible without the original extent, so it returns null rather
    /// than guessing.
    /// </remarks>
    internal int[]? ImpliedInputShape(int[] declaredOutput)
    {
        switch (OutputShapeRelation)
        {
            case ShapeRelationKind.Identity:
                return (int[])declaredOutput.Clone();

            case ShapeRelationKind.ChannelOnly:
            {
                // Channel axis is the layer's own choice, so mark it unconstrained (-1) and keep
                // the spatial axes, which this relation promises are carried through untouched.
                var implied = (int[])declaredOutput.Clone();
                if (implied.Length > 0) implied[0] = -1;
                return implied;
            }

            case ShapeRelationKind.FeatureOnly:
            {
                // Mirror image of ChannelOnly: the layer fixes the TRAILING feature width and
                // carries every leading axis through, so only that last axis is unconstrained.
                var implied = (int[])declaredOutput.Clone();
                if (implied.Length > 0) implied[implied.Length - 1] = -1;
                return implied;
            }

            default:
                return null;
        }
    }

    /// <summary>
    /// The single axis this layer's own parameters are sized by — the one number in a declared
    /// shape that is genuinely the layer's claim. Returns <c>-1</c> when no relation is declared.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Three of the four relations are channel-first, putting that axis at 0;
    /// <see cref="ShapeRelationKind.FeatureOnly"/> is feature-last and puts it at the end. Reading
    /// a feature-last layer with the channel-first assumption inverts the question exactly: it
    /// asserts the sequence length, which no transformer block fixes, and exempts the feature
    /// width, which every one of them does.
    /// </para>
    /// </remarks>
    private int ParameterizedAxisIndex(int rank) => OutputShapeRelation switch
    {
        ShapeRelationKind.Identity => 0,
        ShapeRelationKind.ChannelOnly => 0,
        ShapeRelationKind.Convolutional => 0,
        ShapeRelationKind.FeatureOnly => rank - 1,
        _ => -1,
    };

    internal void VerifyReportedOutputShape(Tensor<T> output) => VerifyReportedOutputShape(output, actualInput: null);

    internal void VerifyReportedOutputShape(Tensor<T> output, Tensor<T>? actualInput)
    {
        if (_reportedOutputShapeVerified) return;
        _reportedOutputShapeVerified = true;

        var reported = GetOutputShape();
        if (reported is null || reported.Length == 0) return;

        var actual = output.Shape.ToArray();
        // Reported shapes exclude the batch axis; compare against the actual per-sample shape.
        if (actual.Length != reported.Length + 1) return;

        for (int i = 0; i < reported.Length; i++)
        {
            // A -1 axis is a genuine "any size here" declaration, so only the axes the layer
            // commits to are checked. Checking the concrete axes of a PARTIAL shape is the point:
            // those are exactly the layers a shape inference has to reason about, and skipping
            // any shape containing a sentinel would exempt all of them.
            if (reported[i] < 0) continue;

            // Axes the sequential walk inferred are not this layer's claim. ResolveLazyLayerShapes
            // fills them in from the architecture's input, which is only correct when the model's
            // real forward IS that chain; for a custom forward it writes numbers the layer never
            // agreed to. Asserting them blames the layer for someone else's inference, which is
            // exactly what the MaskAdapter / Mask2Former / SlimSAM cluster was reporting. The
            // parameterized axis is still checked — that one the layer genuinely determines, and
            // it sits at the END for feature-last layers, not always at 0. A layer relaxed through its
            // IShapeContract keeps every axis the contract fixes from configuration.
            if (_spatialAxesWerePropagated && !IsClaimedAxis(i, reported.Length)) continue;

            if (reported[i] == actual[i + 1]) continue;

            throw new InvalidOperationException(
                $"{GetType().Name} reports an output shape of [{string.Join(", ", reported)}] but its forward " +
                $"produced [{string.Join(", ", actual)}] (per-sample [{string.Join(", ", actual.Skip(1))}]). " +
                "A layer whose declared shape disagrees with what it computes corrupts every consumer " +
                "that sizes itself from the declaration — parameter-vector slicing, chain resolution and " +
                "ONNX export all read it." +
                DescribeDeclarationProvenance(reported, actualInput));
        }
    }

    /// <summary>
    /// Uses this layer's shape relation to say whether the LAYER or the DECLARATION is at fault.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Without a relation the failure text can only report two disagreeing numbers, which reads as
    /// "this layer is broken" — and for the whole MaskAdapter / Mask2Former / SlimSAM cluster that
    /// reading is wrong. Those layers computed correctly; something upstream wrote a declaration
    /// describing an input they never received.
    /// </para>
    /// <para>
    /// With a relation the declaration becomes a falsifiable claim about the input. A layer that
    /// preserves shape and declares <c>[8, 32, 32]</c> is asserting it was fed <c>[8, 32, 32]</c>;
    /// if it actually received <c>[8, 8, 8]</c>, the declaration is provably not describing this
    /// forward, and the message says so and names the usual author.
    /// </para>
    /// </remarks>
    private string DescribeDeclarationProvenance(int[] reported, Tensor<T>? actualInput)
    {
        if (actualInput is null || OutputShapeRelation == ShapeRelationKind.Unknown)
            return string.Empty;

        var implied = ImpliedInputShape(reported);
        if (implied is null) return string.Empty;

        var actualIn = actualInput.Shape.ToArray();
        // Reported/implied shapes exclude the batch axis.
        if (actualIn.Length != implied.Length + 1) return string.Empty;

        bool inputContradicts = false;
        for (int i = 0; i < implied.Length; i++)
        {
            if (implied[i] < 0) continue;
            if (implied[i] != actualIn[i + 1]) { inputContradicts = true; break; }
        }

        if (!inputContradicts) return string.Empty;

        return
            $" This layer's shape relation is {OutputShapeRelation}, so the declared output asserts an " +
            $"input of [{string.Join(", ", implied)}] — but the input it actually received was " +
            $"[{string.Join(", ", actualIn.Skip(1))}]. The layer computed correctly for the input it was " +
            "given; the DECLARATION is what does not describe this forward. Declarations for lazy layers " +
            $"are written by {nameof(NeuralNetworkBase<T>)}.ResolveLazyLayerShapes, which walks Layers " +
            "sequentially from the architecture's input shape — so a model whose real forward is not that " +
            "sequential chain (a custom forward, a downsampling path, or branches) will have concrete " +
            "dimensions pinned onto layers that never receive them.";
    }

    /// <summary>
    /// True when this layer's spatial axes were filled in by the sequential shape walk rather than
    /// determined by the layer, so they are not a claim it stands behind.
    /// </summary>
    private bool _spatialAxesWerePropagated;

    /// <summary>
    /// For a layer relaxed through its <see cref="IShapeContract"/>, which declared output axes it determines
    /// itself; null when its <see cref="ShapeRelationKind"/> decides instead.
    /// </summary>
    private bool[]? _claimedAxes;

    /// <summary>Whether declared output axis <paramref name="axis"/> is a claim this layer makes.</summary>
    private bool IsClaimedAxis(int axis, int rank) =>
        _claimedAxes is { } claimed && claimed.Length == rank
            ? claimed[axis]
            : axis == ParameterizedAxisIndex(rank);

    /// <summary>
    /// The declared output axes this layer's <see cref="IShapeContract"/> fixes from its configuration, or null
    /// when it has no contract for its input rank or the contract does not line up with the declared output.
    /// </summary>
    /// <param name="outputRank">The declared per-sample output rank.</param>
    private bool[]? AxesClaimedByContract(int outputRank)
    {
        if (this is not IShapeContract shapeContract || InputShape is null) return null;
        var contract = shapeContract.OutputAxesFor(InputShape.Length);
        if (contract is null) return null;

        // Declared shapes exclude the batch axis; a contract may name it.
        var perSample = contract.Where(axis => axis.Axis != AiDotNet.Enums.TensorAxis.Batch).ToList();
        if (perSample.Count != outputRank) return null;

        var claimed = new bool[outputRank];
        for (int i = 0; i < outputRank; i++)
            claimed[i] = perSample[i].Relation.Kind == AxisRelation.Form.Fixed;
        return claimed;
    }

    /// <summary>
    /// Set when <see cref="ResolveShapes"/> accepted an input shape that keeps a declared-free
    /// axis dynamic, so <see cref="IsShapeResolved"/> can tell that state apart from "never
    /// resolved" — both of which show up in the shape array as a bare <c>-1</c>.
    /// </summary>
    private bool _resolvedWithDeclaredFreeAxes;

    /// <summary>
    /// True when every dynamic entry in <paramref name="resolvedInput"/> is an axis this layer
    /// already declared dynamic and its relation preserves.
    /// </summary>
    private bool DeclaredFreeAxesOnly(int[] resolvedInput)
    {
        // Pre-resolution, InputShape still holds the constructor's declaration — the record of
        // what this layer said it accepts before anything tried to narrow it.
        var declared = InputShape;
        if (declared is null || declared.Length != resolvedInput.Length) return false;
        if (OutputShapeRelation == ShapeRelationKind.Unknown) return false;

        int parameterized = ParameterizedAxisIndex(resolvedInput.Length);
        for (int i = 0; i < resolvedInput.Length; i++)
        {
            if (resolvedInput[i] >= 0) continue;
            if (declared[i] >= 0) return false;   // was concrete; resolution may not un-fix it
            if (i == parameterized) return false; // the layer's own width is never "free"
        }

        return true;
    }

    private bool _reportedOutputShapeVerified;

    /// <summary>
    /// Resolves a deferred-shape layer's input and output shapes. Call from inside an
    /// <see cref="OnFirstForward"/> override after computing the concrete dims.
    /// </summary>
    /// <param name="resolvedInputShape">The fully-resolved input shape (no <c>-1</c> entries).</param>
    /// <param name="resolvedOutputShape">The fully-resolved output shape (no <c>-1</c> entries).</param>
    /// <exception cref="ArgumentNullException">Thrown when either shape array is null.</exception>
    /// <exception cref="ArgumentException">Thrown when either shape still contains a <c>-1</c> placeholder.</exception>
    protected void ResolveShapes(int[] resolvedInputShape, int[] resolvedOutputShape)
    {
        if (resolvedInputShape is null) throw new ArgumentNullException(nameof(resolvedInputShape));
        if (resolvedOutputShape is null) throw new ArgumentNullException(nameof(resolvedOutputShape));
        if (ShapeContainsSentinel(resolvedInputShape))
        {
            // ...unless every dynamic entry is an axis this layer ALWAYS declared free and its
            // relation carries through untouched. A transformer block is the case that forces
            // this: it is defined to preserve the sequence axis, so S is not its to fix, and
            // demanding a concrete value left it only the option of pinning whichever length the
            // first input happened to carry. That pin then contradicted every later batch of a
            // different length — the block declared [8, 16] while its own forward, correctly,
            // produced [S, 16] for whatever S arrived.
            //
            // The rule is deliberately narrow: an axis may stay dynamic only if it was dynamic at
            // construction AND is not the axis the layer's parameters are sized by. You cannot
            // invent dynamism during resolution, only decline to pin what you always said was
            // free — so "this layer never got resolved" stays distinguishable from "this axis is
            // genuinely free", which is the distinction a bare -1 could not previously express.
            if (!DeclaredFreeAxesOnly(resolvedInputShape))
            {
                throw new ArgumentException(
                    $"Resolved input shape [{string.Join(", ", resolvedInputShape)}] still contains a -1 " +
                    $"placeholder on an axis {GetType().Name} has not declared free. An axis may stay " +
                    $"dynamic through resolution only when it was declared dynamic at construction and " +
                    $"the layer's {nameof(OutputShapeRelation)} passes it through unchanged.",
                    nameof(resolvedInputShape));
            }

            _resolvedWithDeclaredFreeAxes = true;
        }
        // The OUTPUT may legitimately keep a dynamic axis. A layer whose output length is decided
        // by something other than its own input -- a decoder emitting one position per TARGET
        // token, cross-attention emitting one per query -- has no honest concrete value to give,
        // and forcing one is what produced declarations the forward then contradicted.
        //
        // The INPUT still must be concrete: it is the shape actually being handed to this layer,
        // so a dynamic entry there means the caller does not know what it is passing.
        //
        // Keras allows exactly this asymmetry, returning None per axis from compute_output_shape
        // while build(input_shape) receives a real shape. See LayerShape for the richer form,
        // where a dynamic axis can also be NAMED so two of them can be asserted equal.

        InputShape = resolvedInputShape;
        InputShapes = new[] { resolvedInputShape };
        OutputShape = resolvedOutputShape;
        _cachedInputPorts = null;
        // Lazy weight allocation often happens immediately after
        // ResolveShapes (subclass OnFirstForward). Invalidate the
        // parameter-count cache so the next query reflects the newly-
        // allocated tensors instead of the pre-resolution stale value.
        _cachedParameterCount = -1;
        BumpParameterEpoch();
    }

    /// <summary>
    /// Routes lazy-layer weight allocation through the streaming pool's
    /// reservation-then-allocate path when this layer's parent network
    /// has engaged weight streaming, falling back to a plain
    /// <c>new Tensor&lt;T&gt;(shape)</c> otherwise. Set by
    /// <c>NeuralNetworkBase&lt;T&gt;.ConfigureWeightLifetime</c> when it
    /// engages streaming, propagated to layers iterated under
    /// <c>Layers</c> + the composite-network override hooks.
    /// </summary>
    /// <remarks>
    /// <para>Layers themselves don't track their parent network, so the
    /// flag is mutated externally rather than read from a parent
    /// reference. Internal setter so external code can't desync the
    /// pool's accounting by enabling streaming on a layer whose parent
    /// hasn't called Configure.</para>
    /// </remarks>
    internal bool UseStreamingAllocator { get; set; }

    /// <summary>
    /// Applies the network's streaming-allocation mode to this layer and every currently registered
    /// descendant. Composite children may own the actual lazy weights, so setting only the outer
    /// layer leaves those allocations on the ordinary GC heap.
    /// </summary>
    internal void SetStreamingAllocatorRecursively(bool useStreamingAllocator)
    {
        // Use the repository comparer rather than the .NET 5+ BCL comparer so this shared base
        // path compiles for the net471 target as well as modern runtimes.
        var visited = new HashSet<LayerBase<T>>(TensorReferenceComparer<LayerBase<T>>.Instance);
        SetStreamingAllocatorRecursively(useStreamingAllocator, visited);
    }

    private void SetStreamingAllocatorRecursively(
        bool useStreamingAllocator,
        HashSet<LayerBase<T>> visited)
    {
        if (!visited.Add(this)) return;
        UseStreamingAllocator = useStreamingAllocator;
        foreach (var subLayer in GetSubLayers())
        {
            if (subLayer is LayerBase<T> child)
                child.SetStreamingAllocatorRecursively(useStreamingAllocator, visited);
        }
    }

    /// <summary>
    /// Inference-only: keep this layer's large weight matrices RESIDENT at half precision (fp16) and
    /// upcast to the compute type transiently per forward. Halves resident weight memory for a
    /// foundation-scale tower (a 5.75B-param DiT: 23 GB fp32 → ~11.5 GB fp16) so it fits a memory-
    /// bounded host — the industry-standard "store low / compute high" lever — WITHOUT the disk-backed
    /// streaming pool (pages, ~1,670× slower) and WITHOUT Half arithmetic (scalar-slow on CPU). Set by
    /// a foundation-scale predictor before the first forward; a no-op when the compute type is not
    /// float. Must NOT be set while a gradient tape is active — training needs the fp32 master.
    /// </summary>
    internal bool LowPrecisionResident { get; set; }

    /// <summary>
    /// Thread-static, shape-keyed reuse pool for the transient full-precision upcast of an fp16-resident
    /// weight (see <see cref="UpcastResidentWeight"/>). SHARED across every fp16-resident layer on this
    /// thread: a foundation tower has only a handful of distinct weight shapes, so this holds ~that many
    /// buffers, reused every layer and every forward step. Without reuse a fresh upcast tensor per layer
    /// accumulates to the whole model (the GC can't reclaim ~hundreds of large tensors fast enough inside
    /// one forward) → OOM. It must NOT be per-instance (one buffer per layer would equal the full fp32
    /// model resident). Sequential forward makes in-place reuse safe — each matmul consumes its buffer
    /// before the next same-shape weight overwrites it.
    /// </summary>
    [ThreadStatic]
    private static Dictionary<string, Tensor<T>>? s_residentUpcastScratch;

    /// <summary>
    /// Rounds every value just written to an fp16-resident master to the binary16 value it stands for. On
    /// net471/net462/netstandard2.0 <c>System.Half</c> is a polyfill that keeps the full float, so the bulk
    /// <c>ToHalfSpan</c> stores unrounded values there, while a scalar write (which rounds through
    /// <see cref="AiDotNet.MixedPrecision.BitConverterHelper.Fp16RoundTrip"/>) does not: without this, the same
    /// weight read back differed with the write path, and a parameter round trip changed resident weights. A
    /// no-op where the framework's own Half exists, so the vectorized path is unchanged there.
    /// </summary>
    internal static void RoundLegacyHalfSpan(Span<Half> values)
    {
#if AIDN_LEGACY_TFM
        for (int i = 0; i < values.Length; i++)
            values[i] = (Half)AiDotNet.MixedPrecision.BitConverterHelper.Fp16RoundTrip((float)values[i]);
#endif
    }

    /// <summary>
    /// Returns the full-precision (T) form of an fp16-resident weight for use in one matmul, without
    /// keeping a full-precision copy resident. On the first call it SIMD-downcasts <paramref name="full"/>
    /// into the resident fp16 master <paramref name="half"/> (via <see cref="IVectorizedOperations{T}.ToHalfSpan"/>)
    /// and frees the full-precision tensor; every call then SIMD-upcasts the half master into a reused,
    /// shape-keyed scratch tensor (via <see cref="IVectorizedOperations{T}.FromHalfSpan"/>) — no per-call
    /// allocation and no per-element loop. Generic over T through <see cref="NumOps"/> (the vectorized-ops
    /// contract), so it is correct for any T; for float it routes to TensorPrimitives. The caller must
    /// consume the returned tensor in its matmul before invoking this again for a same-shape weight, which
    /// the sequential Q/K/V (and MLP) forward order guarantees.
    /// </summary>
    protected Tensor<T> UpcastResidentWeight(ref Tensor<T> full, ref Tensor<Half>? half)
    {
        if (half is null)
        {
            int frank = full.Rank;
            int[] hdims = new int[frank];
            for (int i = 0; i < frank; i++) hdims[i] = full.Shape[i];
            var master = new Tensor<Half>(hdims);
            NumOps.ToHalfSpan(full.AsSpan(), master.AsWritableSpan());
            RoundLegacyHalfSpan(master.AsWritableSpan());
            half = master;
            // Drop the trainable-parameter registry's reference to the fp32 tensor BEFORE replacing it:
            // _registeredTensors (and the engine's persistent-tensor list) pin the original array, so
            // without this the full-precision weights are never GC'd and accumulate to the whole model
            // (the OOM this fp16-resident path exists to prevent). Inference-only — the tape is inactive.
            UnregisterTrainableParameter(full);
            full = new Tensor<T>([0, 0]); // free the full-precision copy; only the fp16 master stays resident
        }

        Tensor<Half> resident = half;
        int rank = resident.Rank;
        int[] dims = new int[rank];
        for (int i = 0; i < rank; i++) dims[i] = resident.Shape[i];

        s_residentUpcastScratch ??= new Dictionary<string, Tensor<T>>();
        string dimsKey = string.Join(",", dims);
        if (!s_residentUpcastScratch.TryGetValue(dimsKey, out var scratch) || scratch is null)
        {
            scratch = new Tensor<T>(dims);
            s_residentUpcastScratch[dimsKey] = scratch;
        }

        NumOps.FromHalfSpan(resident.AsSpan(), scratch.AsWritableSpan());
        return scratch;
    }

    /// <summary>Shape of the weight this thread most recently TRIED to allocate.</summary>
    /// <remarks>
    /// Recorded BEFORE the attempt, and deliberately not inside an exception handler. A diagnostic
    /// built after an OutOfMemoryException has to allocate its own message -- string interpolation,
    /// string.Join -- at the one moment the heap has nothing left, so it dies re-throwing OOM and
    /// reports nothing. Measured: an InvalidOperationException naming the shape never surfaced once
    /// across RT2, SEEDX, SkyworkR1V and VideoChat2. Storing the caller's existing array reference
    /// costs no allocation, so it survives the failure it is meant to describe.
    /// </remarks>
    [ThreadStatic]
    internal static int[]? LastAttemptedWeightShape;

    /// <summary>Name of the layer type that owns <see cref="LastAttemptedWeightShape"/>.</summary>
    [ThreadStatic]
    internal static string? LastAttemptedWeightOwner;

    /// <summary>
    /// Allocates a lazy-init weight tensor of the given shape, routing
    /// through <see cref="WeightRegistry.AllocateStreaming{T}"/> when
    /// <see cref="UseStreamingAllocator"/> is true (so the pool can
    /// pre-evict competing weights to disk before this allocation hits
    /// the GC heap), or via the caller's <paramref name="nonStreamingAllocator"/>
    /// fallback when streaming is off. The fallback defaults to plain
    /// <c>new Tensor&lt;T&gt;(shape)</c>; layers like
    /// <see cref="DenseLayer{T}"/> that already use
    /// <c>TensorAllocator.Rent</c> for weights pass that delegate so
    /// the arena fast-path is preserved when streaming is inactive.
    /// </summary>
    /// <remarks>
    /// <para>Lazy layers' <see cref="OnFirstForward"/> overrides should
    /// call this instead of <c>new Tensor&lt;T&gt;(shape)</c> for any
    /// trainable weight large enough to matter for peak-GC-heap
    /// occupancy (Q/K/V/O matrices, dense kernels, conv kernels,
    /// embeddings). Tiny scratch tensors don't need to route through
    /// the pool — the lookup overhead exceeds the benefit.</para>
    /// </remarks>
    protected Tensor<T> AllocateLazyWeight(int[] shape, Func<Tensor<T>>? nonStreamingAllocator = null)
    {
        LastAttemptedWeightShape = shape;
        LastAttemptedWeightOwner = GetType().Name;

        // Persistent weights must own contiguous storage outside any step/inference TensorArena so
        // WeightRegistry streaming never encounters arena slab views (IsView == true).
        using var _ = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        // Nor inside a TensorScope: a first forward run in one (a detached training forward, a sizing forward) would
        // have its scope free the weight's device copy with the activations, before the step that reads it.
        using var noScope = AiDotNet.Tensors.Engines.TensorScope.Suspend();
        if (UseStreamingAllocator) return WeightRegistry.AllocateStreaming<T>(shape);
        return nonStreamingAllocator?.Invoke() ?? new Tensor<T>(shape);
    }

    /// <summary>
    /// True when <paramref name="weight"/> is already allocated with EXACTLY the given
    /// <paramref name="expectedShape"/>. Lazy layers use this in <see cref="OnFirstForward"/> to make
    /// weight allocation IDEMPOTENT: when a clone/deserialize path (SetParameters /
    /// SetTrainableParameters / copy-on-write CloneShared) has already installed correctly-shaped
    /// TRAINED weights before the first forward, the layer must NOT re-allocate and re-initialize
    /// them — doing so overwrites the restored/shared weights with fresh random ones and silently
    /// drops the training (the #1221 Clone_AfterTraining failure class). Guard the allocation with
    /// <c>if (!WeightsAlreadyAllocated(_field, ...expectedShape)) { allocate + init + register }</c>.
    /// </summary>
    protected static bool WeightsAlreadyAllocated(Tensor<T>? weight, params int[] expectedShape)
    {
        if (weight is null || weight.Rank != expectedShape.Length)
            return false;
        for (int i = 0; i < expectedShape.Length; i++)
        {
            if (weight.Shape[i] != expectedShape[i])
                return false;
        }
        return true;
    }

    /// <summary>
    /// Runs <paramref name="build"/>, which constructs and registers child layers after this layer's constructor has
    /// returned, so each child is seeded from this layer's own seed.
    /// </summary>
    /// <param name="build">The code that constructs the children and calls <see cref="RegisterSubLayer"/>.</param>
    /// <remarks>
    /// A child built after construction draws its seed from whatever construction scope the thread holds by then,
    /// which depends on what else ran on the thread. Inside this call <see cref="RegisterSubLayer"/> replaces such a
    /// seed with one derived from this layer's seed and the child's registration position; a seed a caller gave the
    /// child outright is kept. Every route into <see cref="OnFirstForward"/> (the first real forward, the
    /// shape-inference walk and <see cref="ResolveShapesOnly"/>) runs through it. A layer that rebuilds its children
    /// elsewhere, for example when its forward sees a new input width, must call it too.
    /// </remarks>
    protected void BuildLateSubLayers(Action build)
    {
        if (build is null) throw new ArgumentNullException(nameof(build));
        bool previous = _resolvingOnFirstForward;
        _resolvingOnFirstForward = true;
        try
        {
            build();
        }
        finally
        {
            _resolvingOnFirstForward = previous;
        }
    }

    /// <summary>
    /// Resolves and initializes this layer from <paramref name="input"/> as its first forward would, without running
    /// the forward: for a caller that computes the layer's result another way (a fused readout loss) and needs its
    /// weights to exist first.
    /// </summary>
    internal void InitializeFromInputWithoutForward(Tensor<T> input) => EnsureInitializedFromInput(input);

    /// <summary>
    /// Convenience helper for deferred-shape layers: invokes <see cref="OnFirstForward"/>
    /// (if shapes are not yet resolved) followed by <see cref="EnsureInitialized"/>. Lazy
    /// layer Forward overrides should call this instead of <see cref="EnsureInitialized"/>
    /// directly so weight allocation always happens after shape resolution.
    /// </summary>
    /// <param name="input">The input tensor whose shape resolves the deferred dims.</param>
    protected void EnsureInitializedFromInput(Tensor<T> input)
    {
        lock (InitializationLock)
        {
            if (_disposed)
                throw new ObjectDisposedException(GetType().Name,
                    "A disposed layer cannot execute a forward pass.");
            if (!_firstForwardRan)
            {
                _resolvingOnFirstForward = true;
                try
                {
                    if (!IsShapeResolved)
                    {
                        OnFirstForward(input);
                    }
                    else if (_shapeOnlyResolutionPendingFirstForward)
                    {
                        // Any rank: SampleShapeOf keeps a rank-one input whole and drops the batch axis otherwise,
                        // so an unbatched vector after a [1, n] probe reports [n] like the output it produces.
                        if (_declaredFromSampleShapeProbe)
                        {
                            var actual = SampleShapeOf(input.Shape.ToArray());
                            ResolveShapes(actual, actual);
                        }

                        ReconcileShapeOnlyResolution(input);
                    }
                }
                finally
                {
                    _resolvingOnFirstForward = false;
                }

                _firstForwardRan = true;
                _shapeOnlyResolutionPendingFirstForward = false;
                RegisterStreamingWeightsWithPool();
            }
            EnsureInitializationCore();
            TryApplyPendingParameterRestore();
        }
    }

    /// <summary>
    /// Replays a deferred flat restore exactly once after its manifest has materialized. The pending
    /// slot is cleared only after every value has been distributed successfully, making replay
    /// atomic from the caller's perspective.
    /// </summary>
    private bool TryApplyPendingParameterRestore()
    {
        if (_pendingParameterRestore is null || _applyingPendingParameterRestore) return false;

        int concreteCount = FillParameters(null, 0);
        if (concreteCount != _pendingParameterRestore.Length)
        {
            // Before shape resolution there is deliberately nothing to validate against. Once the
            // real shape has materialized, however, retaining an incompatible restore would hide a
            // corrupt checkpoint indefinitely. Fail at that boundary instead of running with the
            // layer's freshly initialized values.
            if (IsShapeResolved || ParametersAreConstructionSized)
            {
                throw new ArgumentException(
                    $"Deferred restore for {GetType().Name} contains {_pendingParameterRestore.Length} " +
                    $"parameters, but its resolved manifest requires {concreteCount}.",
                    "parameters");
            }

            return false;
        }

        _applyingPendingParameterRestore = true;
        try
        {
            ApplyConcreteParameterVector(_pendingParameterRestore);
            _pendingParameterRestore = null;
            return true;
        }
        finally
        {
            _applyingPendingParameterRestore = false;
        }
    }

    /// <summary>
    /// Registers this layer's just-materialized streaming weight tensors with
    /// the process-wide <see cref="WeightRegistry"/> so they become evictable
    /// LRU entries the moment they exist — not in a batched post-forward sweep.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Lazy layers in a foundation-scale model allocate their weights through
    /// <see cref="AllocateLazyWeight"/> → <c>WeightRegistry.AllocateStreaming</c>
    /// during the FIRST forward. That call only <em>reserves</em> pool budget; it
    /// does not register the tensor, so the weight is resident-on-heap but absent
    /// from the pool's eviction LRU. Without this hook, every layer's weight
    /// accumulates on the GC heap as the forward walks the stack — the pool has
    /// nothing registered to evict — and a multi-GB model OOMs mid-forward on a
    /// memory-bounded runner even though weight streaming is "enabled". The
    /// previous registration path only ran AFTER the full forward (and is bypassed
    /// entirely by models with a custom <c>Predict</c>), i.e. far too late.
    /// </para>
    /// <para>
    /// Registering here adds the freshly-initialized weight to the LRU and drops
    /// its resident copy to the backing store. This hook then materializes the
    /// current layer's weights as one execution-residency boundary; the next layer's
    /// allocation may evict them again once the resident budget is crossed — keeping
    /// the resident set bounded across the whole forward. No-op unless streaming
    /// was enabled for this layer (<see cref="UseStreamingAllocator"/>);
    /// idempotent via the already-registered handle gate.
    /// </para>
    /// </remarks>
    private void RegisterStreamingWeightsWithPool(bool releasePoolEntryOnceMapped = false)
    {
        if (!UseStreamingAllocator) return;
        foreach (var tensor in GetTrainableParameters())
        {
            if (tensor is null || tensor.Length == 0) continue;
            // Only streaming-allocated tensors carry Lifetime.Streaming; skip
            // resident tensors that are not managed by the streaming pool.
            if (tensor.Lifetime != WeightLifetime.Streaming) continue;

            // A weight whose storage is already a writable file mapping is resident by definition and
            // its mapping is the only copy (see below). Registering it again would serialize it into the
            // pool and drop the mapping, and the next Materialize would map a SECOND slice of the
            // parameter file -- every parameter walk would then grow the file by the whole model.
            if (tensor.IsWritableMmapAliased)
            {
                // Mapped earlier by a path that keeps the pool entry (a first forward); the parameter
                // path still owes the release described below.
                if (releasePoolEntryOnceMapped && tensor.StreamingPoolHandle >= 0)
                    WeightRegistry.UnregisterWeight(tensor);
                continue;
            }

            if (tensor.StreamingPoolHandle < 0)
                WeightRegistry.RegisterWeight(tensor);

            // RegisterWeight replaces the resident vector with Vector.Empty. Most kernels call
            // AsSpan/GetFlat and therefore page it back transparently, but view-only operations
            // such as Reshape can inspect the storage before either guard runs. A layer is the
            // correct residency boundary: make all of its managed weights resident immediately
            // before its computation, while the next layer remains free to evict them.
            WeightRegistry.Materialize(tensor);

            // #2447: on the parameter path (GetParameterChunks / SetParameterChunks / GetParameters /
            // Clone) Materialize maps the weight writably into the registry's parameter file, so the
            // mapping is the weight's canonical storage and writes land in place. The pool entry it was
            // copied from is then a stale duplicate -- and the pool's backing file is append-only: a
            // dirty entry is appended on every eviction and its old slice is never reused. Kept, that
            // entry put a second copy of the model on disk (and, through the owner write-back that
            // preceded the mapping, one more per parameter walk): a FLUX round-trip wrote ~5.9x its
            // 48 GB weight set and filled the CI runner's 76 GB /tmp. Releasing it here leaves exactly one
            // on-disk copy of a weight that parameter IO is the first to touch: it is mapped while still
            // resident and its pool entry was never written. A weight that a FORWARD registered and the
            // pool has already paged out is different: its slice of the append-only pool file is not
            // reclaimed by unregistering, so forward-then-parameter-IO can hold that weight on disk twice
            // (once in the pool file, once in the parameter file) until the pool is reset. It no longer
            // grows with every walk, which was the defect.
            if (releasePoolEntryOnceMapped && tensor.IsWritableMmapAliased && tensor.StreamingPoolHandle >= 0)
                WeightRegistry.UnregisterWeight(tensor);
        }
    }

    // ── Shape-inference mode (single source of truth for lazy shape resolution) ─────
    // When active, a leaf layer's Forward resolves its shape from the input (OnFirstForward)
    // and returns a correctly-shaped, zero-filled placeholder WITHOUT materialising weights
    // or running compute. A model can then run its real forward topology in this mode to
    // resolve every layer's true shape exactly as the forward would (including skip
    // concatenation, reshapes, etc.) — making ParameterCount / GetParameters / SetParameters
    // / forward all agree, with no weight allocation. ThreadStatic: the resolution forward is
    // synchronous and single-threaded, and normal forwards must never see it set.
    [ThreadStatic]
    private static bool _shapeInferenceActive;

    /// <summary>
    /// Whether the current thread is running a shape-only resolution forward. Leaf-layer
    /// <c>Forward</c> overrides check this and return <see cref="ShapeInferenceOutput"/>
    /// instead of materialising weights and computing. Off during all real forwards.
    /// </summary>
    internal static bool IsInferringShapes
    {
        get => _shapeInferenceActive;
        set => _shapeInferenceActive = value;
    }

    /// <summary>
    /// Resolves this layer's shape from <paramref name="input"/> (without allocating weights)
    /// and returns a zero-filled tensor of the resulting forward output shape
    /// (<c>[batch, ...OutputShape]</c>). Leaf layers call this at the top of <c>Forward</c>
    /// when <see cref="IsInferringShapes"/> is set, so shapes propagate through the real
    /// forward topology with no materialisation.
    /// </summary>
    protected virtual Tensor<T> ShapeInferenceOutput(Tensor<T> input)
    {
        if (!IsShapeResolved)
        {
            BuildLateSubLayers(() => OnFirstForward(input));
            // This is the topology-aware counterpart of ResolveShapesOnly: OnFirstForward saw a
            // zero-filled shape probe, not a real activation. Custom forwards and preprocessing
            // pipelines can legitimately feed a different extent at execution time, so the first
            // real forward must be allowed to reconcile any state derived from this estimate.
            // Without this provenance marker, Flatten/Transpose/normalization layers remained
            // permanently bound to the shape-inference probe and failed far from the pre-walk.
            _shapeOnlyResolutionPendingFirstForward = true;
        }

        // A shape-preserving layer's strongest contract is the concrete input itself. Its
        // construction-time OutputShape may intentionally describe a capacity (attention sequence
        // length is the common case), so rebuilding from that declaration can expand a shorter
        // runtime input during shape traversal. Returning an equal-shaped placeholder is exact and
        // avoids requiring every normalization/attention/activation leaf to repeat this override.
        if (IsShapePreserving)
            return new Tensor<T>(input.Shape.ToArray());

        // Default: forward output is [batch, ...OutputShape] — correct for layers like
        // Conv/Deconv whose OutputShape carries the full per-sample output dims. Layers
        // with a different shape contract (e.g. a rank-agnostic Dense that maps only the
        // last axis) override this.
        // A declared OutputShape may carry -1 on axes the layer cannot fix at construction
        // time -- MultiHeadAttentionLayer declares [-1, headCount * headDimension] because its
        // sequence length is only known once a real input arrives. Tensor allocation rejects a
        // -1 outright, so the declaration must be reconciled against the concrete input before
        // either branch below builds a tensor from it. Shape inference is exactly the phase where
        // that input is available, so the substitution is exact rather than a guess.
        int[] outShape = ResolvePlaceholderAxes(OutputShape, input);

        // An input of the SAME rank as OutputShape carries no batch axis, and the real Forward
        // returns OutputShape unchanged for it. Prepending regardless -- and reading
        // input.Shape[0] as the batch size -- turned an unbatched [C, H, W] into
        // [C, outC, outH, outW]: rank inflated, with the CHANNEL count standing in for the
        // batch. Measured on a plain conv, input [8,8,8] inferred [8,16,8,8] where the real
        // forward returns [16,8,8], so inference disagreed with the pass it exists to model.
        //
        // Rank EQUALITY, deliberately, not 'rank != outShape.Length + 1': a rank-agnostic layer
        // maps only the last axis, so a Dense with a rank-1 OutputShape legitimately takes
        // rank-3 [batch, seq, features], and treating that as unbatched would drop two axes.
        if (input.Shape.Length == outShape.Length)
        {
            return new Tensor<T>(outShape);
        }

        int batch = input.Shape.Length > 0 ? input.Shape[0] : 1;
        var full = new int[outShape.Length + 1];
        full[0] = batch;
        System.Array.Copy(outShape, 0, full, 1, outShape.Length);
        return new Tensor<T>(full);
    }

    /// <summary>
    /// Substitutes every <c>-1</c> placeholder axis in <paramref name="declared"/> with the
    /// corresponding concrete extent from <paramref name="input"/>, aligning the two shapes at
    /// their TRAILING axis.
    /// </summary>
    /// <param name="declared">A layer's declared shape, possibly carrying -1 placeholders.</param>
    /// <param name="input">The concrete input driving this shape-resolution forward.</param>
    /// <returns>
    /// <paramref name="declared"/> itself when it holds no placeholder -- the common case stays
    /// allocation-free and behaviourally identical -- otherwise a resolved copy.
    /// </returns>
    /// <remarks>
    /// <para>
    /// Right alignment, not left: a layer names its trailing FEATURE axes and leaves the leading
    /// batch/sequence axes unfixed, so axis k counted from the end of the declaration is the same
    /// axis as k from the end of the concrete input. That holds for both callers -- a rank-equal
    /// declaration aligns 1:1, and a declaration that will have a batch axis prepended sits one
    /// axis to the right of the input's leading axis, which is precisely the offset below.
    /// </para>
    /// <para>
    /// A placeholder whose source axis falls outside the input is deliberately LEFT as -1 rather
    /// than guessed. Tensor allocation then rejects it exactly as it did before this method
    /// existed, so this resolution can only ever turn a throw into a correct shape -- it cannot
    /// change the result of any call that already succeeded.
    /// </para>
    /// </remarks>
    private static int[] ResolvePlaceholderAxes(int[] declared, Tensor<T> input)
    {
        bool hasPlaceholder = false;
        for (int i = 0; i < declared.Length; i++)
        {
            if (declared[i] < 0)
            {
                hasPlaceholder = true;
                break;
            }
        }

        if (!hasPlaceholder) return declared;

        var resolved = (int[])declared.Clone();
        int offset = input.Shape.Length - declared.Length;
        for (int i = 0; i < resolved.Length; i++)
        {
            if (resolved[i] >= 0) continue;

            int sourceAxis = i + offset;
            if (sourceAxis >= 0 && sourceAxis < input.Shape.Length)
            {
                resolved[i] = input.Shape[sourceAxis];
            }
        }

        return resolved;
    }

    /// <summary>
    /// Runs <paramref name="resolve"/> with shape-inference mode active, guaranteeing the flag
    /// is cleared afterward even on exception. Models call this around a dummy forward to
    /// resolve all layer shapes as the single source of truth.
    /// </summary>
    internal static void RunShapeInference(Action resolve)
    {
        bool prior = _shapeInferenceActive;
        _shapeInferenceActive = true;
        try
        {
            resolve();
        }
        finally
        {
            _shapeInferenceActive = prior;
        }
    }

    /// <summary>
    /// Eagerly resolves a lazy layer's shape (and allocates its weights) from a known
    /// input shape, without running an actual forward pass. Parent wrappers that already
    /// know their child layer's input shape at construction time call this so that
    /// <see cref="GetParameters"/>, <see cref="SetParameters"/>, <c>ParameterCount</c>,
    /// and ONNX export work correctly on a freshly constructed model — i.e. before any
    /// real <c>Forward</c> has fired.
    /// </summary>
    /// <param name="inputShape">
    /// Concrete (no <c>-1</c>) shape that this layer would receive on its first forward.
    /// Each dim must be positive.
    /// </param>
    /// <remarks>
    /// Idempotent: returns immediately if the layer's shape has already been resolved.
    /// The dummy tensor allocated here is discarded; only the shape is consumed.
    /// </remarks>
    public void ResolveFromShape(int[] inputShape)
    {
        if (IsShapeResolved) return;
        if (inputShape == null) throw new ArgumentNullException(nameof(inputShape));
        for (int i = 0; i < inputShape.Length; i++)
        {
            if (inputShape[i] <= 0)
            {
                throw new ArgumentException(
                    $"ResolveFromShape requires concrete positive dims; got {inputShape[i]} at axis {i}.",
                    nameof(inputShape));
            }
        }
        var dummy = ShapeProbeTensor(inputShape);
        EnsureInitializedFromInput(dummy);
    }

    /// <summary>
    /// Resolves a reconstructed layer from the shape that the source layer published through
    /// <see cref="GetInputShape"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A published layer shape normally describes one sample, while <see cref="ResolveFromShape"/>
    /// deliberately accepts the tensor shape seen by the first forward. Those are not interchangeable
    /// for a batch-aware structural layer. A resolved <see cref="FlattenLayer{T}"/>, for example,
    /// publishes <c>[channels, height, width]</c>; replaying that directly makes it interpret channels
    /// as the batch and silently flatten only height by width.
    /// </para>
    /// <para>
    /// <see cref="IBatchAwareShapeContract"/> is the type-safe declaration that the distinction changes
    /// the layer's result, so those layers receive an explicit singleton batch. Other layers retain the
    /// established bare-first behavior, with a batched retry for layers such as Conv1D whose forward
    /// requires a batch even though their published shape omits it.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Moves an already-resolved layer to a different concrete input shape whose parameters it can keep,
    /// updating the output shape with it.
    /// </summary>
    /// <param name="inputShape">The concrete input shape the restored payload was resolved at.</param>
    /// <returns><see langword="true"/> when both shapes now describe <paramref name="inputShape"/>;
    /// <see langword="false"/> when the layer cannot rebind, in which case only the input shape is updated.</returns>
    /// <remarks>
    /// Deserialize uses this when a payload was resolved at a different shape than the layer it is read
    /// into. Updating only the input shape leaves the output shape at the old resolution, so a layer whose
    /// output geometry follows its input (a convolution's spatial extent) restores as a mixed-shape node.
    /// A clone is the common case: the fresh copy resolves against a small shape probe, the source against
    /// the real input, and the copy-on-write clone rejected the mismatch and fell back to an eager copy.
    /// </remarks>
    internal virtual bool TryRebindResolvedInputShape(int[] inputShape) => false;

    internal void ResolveFromPublishedShape(int[] publishedShape)
    {
        if (publishedShape is null) throw new ArgumentNullException(nameof(publishedShape));

        if (this is IBatchAwareShapeContract)
        {
            ResolveFromShape(LayerCloning.WithBatchAxis(publishedShape));
            return;
        }

        try
        {
            ResolveFromShape(publishedShape);
        }
        catch (Exception ex) when (
            (ex is ArgumentException || ex is InvalidOperationException)
            && !IsShapeResolved)
        {
            ResolveFromShape(LayerCloning.WithBatchAxis(publishedShape));
        }
    }

    /// <summary>
    /// A tensor that carries <paramref name="shape"/> for shape resolution, without paying for the
    /// storage that shape implies.
    /// </summary>
    /// <remarks>
    /// Shape resolution only ever READS the shape — <see cref="OnFirstForward"/> and
    /// <see cref="EnsureInitializedFromInput"/> derive dimensions from it and never look at values,
    /// which they could not anyway since the old dummy was uniformly zero. Allocating the full
    /// tensor to say "this is the shape" cost the whole activation: cloning a 512x512 VAE decoder
    /// allocated 67,108,864 doubles (537MB) PER CHILD inside LayerCloning.CopyChildren, which is a
    /// large part of what pushed the 339-layer clone sweep into OutOfMemoryException.
    ///
    /// A one-element tensor expanded to the target shape reports identical Shape and Rank while
    /// backing it with a single element, because ExpandTo produces a stride-0 view rather than a
    /// copy. Never write through it.
    /// </remarks>
    private static Tensor<T> ShapeProbeTensor(int[] shape)
    {
        var unit = new int[shape.Length];
        for (int i = 0; i < unit.Length; i++) unit[i] = 1;
        return new Tensor<T>(unit).ExpandTo(shape);
    }

    /// <summary>
    /// Resolves a lazy layer's <see cref="InputShape"/> and <see cref="OutputShape"/> from a
    /// concrete input shape WITHOUT allocating or initializing weights. Use this when a caller
    /// (e.g. a chain-walker reading <see cref="ParameterCount"/> or <see cref="GetOutputShape"/>)
    /// needs to know the resolved dimensions but must not consume RNG state — eager weight
    /// initialization here would shift the random stream and perturb subsequent training.
    /// </summary>
    /// <param name="inputShape">Fully-resolved input shape (no <c>-1</c> entries; all dims &gt; 0).</param>
    public void ResolveShapesOnly(int[] inputShape)
    {
        if (IsShapeResolved) return;
        if (inputShape == null) throw new ArgumentNullException(nameof(inputShape));
        for (int i = 0; i < inputShape.Length; i++)
        {
            if (inputShape[i] <= 0)
            {
                throw new ArgumentException(
                    $"ResolveShapesOnly requires concrete positive dims; got {inputShape[i]} at axis {i}.",
                    nameof(inputShape));
            }
        }
        var dummy = ShapeProbeTensor(inputShape);
        IsResolvingShapesOnly = true;
        try
        {
            BuildLateSubLayers(() => OnFirstForward(dummy));
        }
        finally
        {
            IsResolvingShapesOnly = false;
        }
        _shapeOnlyResolutionPendingFirstForward = true;
        // Intentionally NOT calling EnsureInitialized — weights stay deferred until
        // the first real forward pass so RNG state is preserved.
    }

    /// <summary>
    /// Resolves shapes and constructs a composite layer's child-layer graph
    /// without allocating trainable tensors. Used by copy-on-write cloning so
    /// a lazy destination exposes the same child structure as its materialized
    /// source before shared tensors are installed.
    /// </summary>
    internal void ResolveStructureShapesOnly(int[] inputShape)
    {
        ResolveShapesOnly(inputShape);
        IsResolvingShapesOnly = true;
        try
        {
            EnsureInitializationSerialized();
        }
        finally
        {
            IsResolvingShapesOnly = false;
        }
    }

    /// <summary>
    /// True only while <see cref="ResolveShapesOnly"/> is on the stack. Lazy
    /// layers that would normally allocate weights from <c>OnFirstForward</c>
    /// (e.g. <c>MultiHeadAttentionLayer</c>'s Q/K/V/O) can read this flag to
    /// short-circuit allocation when only shape resolution is requested,
    /// keeping <c>InferenceOptimizer.ResolveLazyLayers</c> RNG-neutral and
    /// allocation-free without breaking <c>ResolveFromShape</c> (which DOES
    /// expect weights to be allocated).
    /// </summary>
    protected bool IsResolvingShapesOnly { get; private set; }

    /// <summary>
    /// True when <see cref="ResolveShapesOnly"/> is consuming a composite owner's explicit
    /// <c>[SubLayerInput]</c> declaration rather than a network-level speculative chain walk.
    /// </summary>
    /// <remarks>
    /// A child may safely commit parameter geometry supplied by its owner: the owner knows the
    /// actual internal topology. The same is not true of a public architecture shape projected
    /// through a custom model's flat <c>Layers</c> list. Keeping this provenance in the base lets
    /// every generated composite make that distinction without layer or model-name exemptions.
    /// </remarks>
    protected bool IsResolvingDeclaredSubLayerShapeOnly { get; private set; }

    private void ResolveDeclaredSubLayerShapeOnly(int[] inputShape)
    {
        IsResolvingDeclaredSubLayerShapeOnly = true;
        try
        {
            ResolveShapesOnly(inputShape);
        }
        finally
        {
            IsResolvingDeclaredSubLayerShapeOnly = false;
        }
    }

    /// <summary>
    /// Gets a value indicating whether this layer supports training.
    /// </summary>
    /// <value>
    /// <c>true</c> if the layer has trainable parameters and supports backpropagation; otherwise, <c>false</c>.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property indicates whether the layer can be trained through backpropagation.
    /// Layers with trainable parameters such as weights and biases typically return true, while layers
    /// that only perform fixed transformations (like pooling or activation layers) typically return false.
    /// </para>
    /// <para><b>For Beginners:</b> This property tells you if the layer can learn from data.
    /// 
    /// A value of true means:
    /// - The layer has parameters that can be adjusted during training
    /// - It will improve its performance as it sees more data
    /// - It participates in the learning process
    /// 
    /// A value of false means:
    /// - The layer doesn't have any adjustable parameters
    /// - It performs the same operation regardless of training
    /// - It doesn't need to learn (but may still be useful)
    /// </para>
    /// </remarks>
    public abstract bool SupportsTraining { get; }

    /// <summary>
    /// Gets or sets a value indicating whether this layer uses automatic differentiation for backward passes.
    /// </summary>
    /// <value>
    /// <c>true</c> if the layer should use autodiff; <c>false</c> if it uses manual backward implementation. Default is <c>false</c>.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property controls whether the layer uses the automatic differentiation system (autodiff) or
    /// manual backward pass implementations during training. Manual backward passes are typically faster
    /// but require explicit gradient computation code. Autodiff is more flexible and can be useful for:
    /// - Custom layer implementations where manual gradients are complex
    /// - Research and experimentation with novel architectures
    /// - Rapid prototyping of new layer types
    /// </para>
    /// <para><b>For Beginners:</b> This controls how the layer computes gradients during training.
    ///
    /// Two modes are available:
    /// - <b>Manual (default, false):</b> Uses hand-written, optimized gradient code. Faster but requires careful implementation.
    /// - <b>Autodiff (true):</b> Uses automatic differentiation to compute gradients. Slower but more flexible and less error-prone.
    ///
    /// Most users should leave this as false (default) for best performance. Set to true only for:
    /// - Custom layers with complex gradients
    /// - Experimental or research purposes
    /// - When you need guaranteed correct gradients for a new operation
    ///
    /// <b>Note:</b> Autodiff support must be implemented by the specific layer type. Not all layers support autodiff mode yet.
    /// </para>
    /// </remarks>
    public bool UseAutodiff { get; set; } = false;

    /// <summary>
    /// #1624 escape hatch / test hook. When true, layers populate their manual-
    /// backward activation caches (cached Input/Output/pre-activation/statistics)
    /// EVEN under tape autodiff. Default false: under a recording
    /// <see cref="GradientTape{T}"/> the tape captures each op's own state, so the
    /// manual caches are write-only dead weight that pins a SECOND reference to
    /// every activation — the deep-model activation set behind the #1624 training-
    /// scale OOM. Shared across all layer types, but backed by an
    /// <see cref="System.Threading.AsyncLocal{T}"/> so the value is flow-local:
    /// flipping it on one async flow (a test, or a single train/inference path)
    /// never races with same-typed layers running on other threads/flows. A
    /// plain static would let one parallel path flip cache behavior process-wide
    /// for every <see cref="LayerBase{T}"/>.
    /// </summary>
    private static readonly System.Threading.AsyncLocal<bool> _keepActivationCacheUnderTape = new();

    /// <summary>#1624 escape hatch / test hook — see <see cref="ShouldCacheActivationsForManualBackward"/>.</summary>
    internal static bool KeepActivationCacheUnderTape
    {
        get => _keepActivationCacheUnderTape.Value;
        set => _keepActivationCacheUnderTape.Value = value;
    }

    /// <summary>
    /// True when the layer should populate its manual-backward activation caches:
    /// only when NO <see cref="GradientTape{T}"/> is recording (the tape-less
    /// manual-autodiff path may read them) or when <see cref="KeepActivationCacheUnderTape"/>
    /// forces it, AND we are not inside an <see cref="InferenceMode"/> scope. Under a
    /// recording tape the caches are never read — the tape backward walks the tape,
    /// not the layers — and during inference no backward runs at all, so skipping
    /// them frees the redundant activation reference (and, in a multi-forward arena
    /// loop, prevents aliasing recycled scratch — issue #1668).
    /// </summary>
    protected static bool ShouldCacheActivationsForManualBackward
        => !InferenceMode.IsActive
        && (GradientTape<T>.Current is null || KeepActivationCacheUnderTape);

    /// <summary>
    /// Saves an activation for this layer's manual backward, or drops it when no backward will read
    /// it. The single place that decision is made.
    /// </summary>
    /// <typeparam name="TValue">The cached value's type (a tensor, or an array of them).</typeparam>
    /// <param name="field">The backing field, passed by reference.</param>
    /// <param name="value">The activation to save.</param>
    /// <remarks>
    /// <para>
    /// Modelled on PyTorch's <c>ctx.save_for_backward</c>. The important part of that design is not
    /// the name, it is WHERE the lifetime lives: PyTorch never stores activations on the module, it
    /// hands them to the autograd node, so they die with the graph and <c>no_grad</c> /
    /// <c>inference_mode</c> retain nothing by construction. A raw <c>_lastInput = input</c> puts the
    /// lifetime on the layer instead, where it outlives the pass and nothing central can see it.
    /// </para>
    /// <para>
    /// Routing the write through here restores the property that matters: the policy is in ONE
    /// place, and a layer states its intent rather than reimplementing the decision. When no
    /// backward will read the value the field is actively cleared, so a stale activation from an
    /// earlier training pass cannot be pinned alive through an inference one.
    /// </para>
    /// <para>
    /// Why this rather than releasing scratch centrally after the forward: <c>[Scratch]</c> marks
    /// "derived state, not a parameter", which also covers memoized tables that every later forward
    /// depends on — PositionalEncodingLayer's <c>encodings</c> is built once and reused. Releasing on
    /// that attribute NullReferences the next forward. Only the write site knows a value is per-pass,
    /// which is exactly why the decision belongs at the write.
    /// </para>
    /// </remarks>
    protected void SaveForBackward<TValue>(ref TValue? field, TValue value) where TValue : class
    {
        field = ShouldCacheForBackward ? value : null;
    }

    /// <summary>
    /// True when this layer should populate its per-layer manual-backward activation
    /// caches (the bespoke <c>_lastInput</c> / pre-activation fields a layer's own
    /// eager <see cref="Backward(Tensor{T})"/> reads). This is the canonical guard
    /// every such cache write should be gated on:
    /// <code>if (ShouldCacheForBackward) _lastInput = input;</code>
    /// It is false whenever no eager manual backward will read the caches —
    /// under a recording <see cref="GradientTape{T}"/> (unless <see cref="KeepActivationCacheUnderTape"/>),
    /// while a compiled training plan is being traced (the plan differentiates its recorded graph and never calls a
    /// layer's manual backward), in eval mode (<see cref="IsTrainingMode"/> is false), or inside an
    /// <see cref="InferenceMode"/> scope — so the redundant reference is dropped and the
    /// inference caching allocator can safely recycle the buffer (issue #1668).
    /// <para>
    /// A layer that picks its forward by this flag (attention keeps its weights for a manual backward, or runs the
    /// fused kernel) must not take the caching branch inside a compiled trace: grouped-query attention did, and its
    /// compiled step materialized the [B, H, S, S] weights and uploaded a causal mask every step (4874 ms/step against
    /// 186.5 eager on a 16-layer, 256-wide model).
    /// </para>
    /// </summary>
    protected bool ShouldCacheForBackward
        => IsTrainingMode
        && !InferenceMode.IsActive
        && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
        && (GradientTape<T>.Current is null || KeepActivationCacheUnderTape);

    /// <summary>
    /// Initializes a new instance of the <see cref="LayerBase{T}"/> class with the specified input and output shapes.
    /// </summary>
    /// <param name="inputShape">The shape of the input tensor.</param>
    /// <param name="outputShape">The shape of the output tensor.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Layer with the specified input and output shapes. It initializes
    /// an empty parameter vector and sets up the single input shape.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new layer with the specified data shapes.
    /// 
    /// When creating a layer, you need to define:
    /// - The shape of data coming in (inputShape)
    /// - The shape of data going out (outputShape)
    /// 
    /// This helps the layer organize its operations and connect properly with other layers.
    /// </para>
    /// </remarks>
    protected LayerBase(int[] inputShape, int[] outputShape)
    {
        _instanceId = Interlocked.Increment(ref _instanceCounter);
        AssignInitializationSeedFromScope();
        InputShape = inputShape;
        InputShapes = [inputShape];
        OutputShape = outputShape;
        Parameters = Vector<T>.Empty();
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="LayerBase{T}"/> class with the specified shapes and element-wise activation function.
    /// </summary>
    /// <param name="inputShape">The shape of the input tensor.</param>
    /// <param name="outputShape">The shape of the output tensor.</param>
    /// <param name="scalarActivation">The element-wise activation function to apply.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Layer with the specified input and output shapes and element-wise activation function.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new layer with a standard activation function.
    /// 
    /// In addition to the shapes, this also sets up:
    /// - A scalar activation function that processes each value independently
    /// - The foundation for a layer that transforms data in a specific way
    /// 
    /// For example, you might create a layer with a ReLU activation function,
    /// which turns all negative values to zero while keeping positive values.
    /// </para>
    /// </remarks>
    protected LayerBase(int[] inputShape, int[] outputShape, IActivationFunction<T> scalarActivation)
        : this(inputShape, outputShape)
    {
        ScalarActivation = scalarActivation;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="LayerBase{T}"/> class with the specified shapes and vector activation function.
    /// </summary>
    /// <param name="inputShape">The shape of the input tensor.</param>
    /// <param name="outputShape">The shape of the output tensor.</param>
    /// <param name="vectorActivation">The vector activation function to apply.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Layer with the specified input and output shapes and vector activation function.
    /// Vector activation functions operate on entire vectors rather than individual elements.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new layer with an advanced vector-based activation.
    /// 
    /// This constructor:
    /// - Sets up the layer's input and output shapes
    /// - Configures a vector activation that processes groups of values together
    /// - Marks the layer as using vector activation
    /// 
    /// Vector activations like Softmax are important for specific tasks like
    /// classification, where outputs need to be interpreted as probabilities.
    /// </para>
    /// </remarks>
    protected LayerBase(int[] inputShape, int[] outputShape, IVectorActivationFunction<T> vectorActivation)
        : this(inputShape, outputShape)
    {
        VectorActivation = vectorActivation;
        UsingVectorActivation = true;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="LayerBase{T}"/> class with multiple input shapes and a specified output shape.
    /// </summary>
    /// <param name="inputShapes">The shapes of the input tensors.</param>
    /// <param name="outputShape">The shape of the output tensor.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Layer that accepts multiple inputs with different shapes. This is
    /// useful for layers that combine multiple inputs, such as concatenation or addition layers.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a layer that can handle multiple input sources.
    /// 
    /// When creating a layer that combines different data sources:
    /// - You need to specify the shape of each input source
    /// - The layer needs to know how to handle multiple inputs
    /// - The output shape defines what comes out after combining them
    /// 
    /// For example, a layer that combines features from images and text would
    /// need to know the shape of both the image and text data.
    /// </para>
    /// </remarks>
    protected LayerBase(int[][] inputShapes, int[] outputShape)
    {
        _instanceId = Interlocked.Increment(ref _instanceCounter);
        AssignInitializationSeedFromScope();
        InputShapes = inputShapes;
        // For multi-input layers, use the first input shape as the primary input shape
        // This ensures GetInputShape() always returns a valid (non-empty) shape
        InputShape = inputShapes.Length > 0 ? inputShapes[0] : [];
        OutputShape = outputShape;
        Parameters = Vector<T>.Empty();
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="LayerBase{T}"/> class with multiple input shapes, a specified output shape, and an element-wise activation function.
    /// </summary>
    /// <param name="inputShapes">The shapes of the input tensors.</param>
    /// <param name="outputShape">The shape of the output tensor.</param>
    /// <param name="scalarActivation">The element-wise activation function to apply.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Layer that accepts multiple inputs with different shapes and applies
    /// an element-wise activation function to the output.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a layer that handles multiple inputs and applies a standard activation.
    /// 
    /// This constructor:
    /// - Sets up the layer to accept multiple input sources
    /// - Defines the shape of the combined output
    /// - Adds a scalar activation function that processes each output value independently
    /// 
    /// This is useful for creating complex networks that merge data from different sources.
    /// </para>
    /// </remarks>
    protected LayerBase(int[][] inputShapes, int[] outputShape, IActivationFunction<T> scalarActivation)
        : this(inputShapes, outputShape)
    {
        ScalarActivation = scalarActivation;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="LayerBase{T}"/> class with multiple input shapes, a specified output shape, and a vector activation function.
    /// </summary>
    /// <param name="inputShapes">The shapes of the input tensors.</param>
    /// <param name="outputShape">The shape of the output tensor.</param>
    /// <param name="vectorActivation">The vector activation function to apply.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Layer that accepts multiple inputs with different shapes and applies
    /// a vector activation function to the output.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a layer that handles multiple inputs and applies a vector-based activation.
    /// 
    /// This constructor:
    /// - Sets up the layer to accept multiple input sources
    /// - Defines the shape of the combined output
    /// - Adds a vector activation function that processes groups of output values together
    /// - Marks the layer as using vector activation
    /// 
    /// This combines the flexibility of multiple inputs with the power of vector activations.
    /// </para>
    /// </remarks>
    protected LayerBase(int[][] inputShapes, int[] outputShape, IVectorActivationFunction<T> vectorActivation)
        : this(inputShapes, outputShape)
    {
        VectorActivation = vectorActivation;
        UsingVectorActivation = true;
    }

    /// <summary>
    /// Sets whether the layer is in training mode or inference mode.
    /// </summary>
    /// <param name="isTraining"><c>true</c> to set the layer to training mode; <c>false</c> to set it to inference mode.</param>
    /// <remarks>
    /// <para>
    /// This method sets the layer's mode to either training or inference (evaluation). Some layers behave
    /// differently during training versus inference, such as Dropout or BatchNormalization. This method
    /// only has an effect if the layer supports training.
    /// </para>
    /// <para><b>For Beginners:</b> This method switches the layer between learning mode and prediction mode.
    /// 
    /// Setting this mode:
    /// - Tells the layer whether to optimize for learning or for making predictions
    /// - Changes behavior in layers like Dropout (which randomly ignores neurons during training)
    /// - Has no effect in layers that don't support training
    /// 
    /// It's important to set this correctly before using a network - training mode for learning,
    /// inference mode for making predictions.
    /// </para>
    /// </remarks>
    public virtual void SetTrainingMode(bool isTraining)
    {
        // Always set training mode, regardless of SupportsTraining.
        // Layers like GaussianNoiseLayer and DropoutLayer need training mode
        // to control their behavior even though they have no trainable parameters.
        bool leavingTraining = IsTrainingMode && !isTraining;
        IsTrainingMode = isTraining;
        if (leavingTraining)
            ReleaseInPlaceRewriteMarksOnBuffers();
        // Propagate to registered sub-layers so composite layers
        // (ResidualLayer, BasicBlock, BottleneckBlock, MultiHeadAttention,
        // etc.) put their internal Conv / BN / Dropout / Attention layers
        // into the same mode. Without this, a BasicBlock in eval mode
        // still has its embedded BN computing batch stats from a single
        // sample (variance = 0 → output saturates to beta), defeating
        // model.eval()'s purpose. Mirrors PyTorch nn.Module.train(mode)
        // which walks self.children() recursively.
        for (int i = 0; i < _registeredSubLayers.Count; i++)
        {
            _registeredSubLayers[i].SetTrainingMode(isTraining);
        }
    }

    /// <summary>
    /// Tells the tensor engine that this layer's registered buffers (for example BatchNorm's running
    /// statistics) are no longer rewritten in place on every execution.
    /// </summary>
    /// <remarks>
    /// A compiled training plan updates these buffers in place without a per-write notice, so it marks
    /// their backing arrays as rewritten on every run. Inference plans then refuse to cache anything
    /// computed from them (such as a convolution folded with its BatchNorm) and run the unfused steps.
    /// The mark outlived training: a trained network predicted through the unfused path while a
    /// saved-and-reloaded copy of it, whose buffers were never marked, predicted through the folded path,
    /// so the two disagreed in the last bits. Once the layer leaves training mode nothing rewrites
    /// these buffers, so the mark is cleared; clearing also advances the arrays' versions, so every cache
    /// built from them is recomputed from the final values. Every later switch out of training mode
    /// clears it again, so no inference cache keeps values a training run rewrote.
    /// </remarks>
    private void ReleaseInPlaceRewriteMarksOnBuffers()
    {
        lock (_bufferRegistrationLock)
        {
            for (int i = 0; i < _registeredBuffers.Count; i++)
            {
                if (_registeredBuffers[i].Tensor.GetBackingArrayForCacheLookupUnsafe() is { } backing)
                    AiDotNet.Tensors.Engines.Simd.SimdGemm.NoteArrayReused(backing);
            }
        }
    }

    /// <summary>
    /// Sets <see cref="DeterministicForward"/> on this layer and recursively on every registered
    /// sub-layer (mirrors <see cref="SetTrainingMode"/>'s propagation), so a composite layer can put
    /// its embedded layers on the unfused, train/eval-identical forward path with a single call.
    /// </summary>
    public virtual void SetDeterministicForward(bool deterministic)
    {
        DeterministicForward = deterministic;
        for (int i = 0; i < _registeredSubLayers.Count; i++)
        {
            (_registeredSubLayers[i] as LayerBase<T>)?.SetDeterministicForward(deterministic);
        }
    }

    /// <summary>
    /// Gets the gradients of all trainable parameters in this layer.
    /// </summary>
    /// <returns>A vector containing the gradients of all trainable parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the gradients of all trainable parameters in the layer. If the gradients
    /// haven't been calculated yet, it initializes a new vector of the appropriate size.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides the current adjustment values for all parameters.
    /// 
    /// The parameter gradients:
    /// - Show how each parameter should be adjusted during training
    /// - Are calculated during the backward pass
    /// - Guide the optimization process
    /// 
    /// These gradients are usually passed to an optimizer like SGD or Adam,
    /// which uses them to update the parameters in a way that reduces errors.
    /// </para>
    /// </remarks>
    public Vector<T> GetParameterGradients()
    {
        // EMPTY MEANS "NEVER COMPUTED", AND MUST NOT BE FAKED. This used to allocate a fresh zero
        // vector on read, so a gradient that was never written was indistinguishable from one that
        // genuinely came out zero. Training moved to the autodiff tape and only 1 of ~200 layers
        // still wrote this field, so the accessor answered manufactured zeros for essentially every
        // model -- 612 assertions, 24% of every CI failure in run 31356312540, all reporting
        // "ALL EXACTLY ZERO after a training step". Callers now get an honest empty vector, and
        // ScatterParameterGradients fills it from the tape after each backward pass.
        if (ParameterGradients is null)
        {
            return new Vector<T>(0);
        }

        return ParameterGradients;
    }

    /// <summary>
    /// Clears all parameter gradients in this layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets all parameter gradients to zero. This is typically called at the beginning of
    /// each batch during training to ensure that gradients from previous batches don't affect the current batch.
    /// </para>
    /// <para><b>For Beginners:</b> This method resets all adjustment values to zero to start fresh.
    /// 
    /// Clearing gradients:
    /// - Erases all previous adjustment information
    /// - Prepares the layer for a new training batch
    /// - Prevents old adjustments from interfering with new ones
    /// 
    /// This is typically done at the start of processing each batch of training data
    /// to ensure clean, accurate gradient calculations.
    /// </para>
    /// </remarks>
    public virtual void ClearGradients()
    {
        if (ParameterGradients != null)
        {
            ParameterGradients.Fill(NumOps.Zero);
        }
    }

    /// <summary>
    /// Gets the input shape for this layer.
    /// </summary>
    /// <returns>The input shape as an array of integers.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the input shape of the layer. If the layer has multiple input shapes,
    /// it returns the first one.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you what shape of data the layer expects.
    /// 
    /// The input shape:
    /// - Shows the dimensions of data this layer processes
    /// - Is needed to connect this layer with previous layers
    /// - Helps verify the network structure is correct
    /// 
    /// For layers with multiple inputs, this returns just the first input shape.
    /// </para>
    /// </remarks>
    public virtual int[] GetInputShape() =>
        InputShape != null && InputShape.Length > 0 ? InputShape : InputShapes[0];


    /// <summary>
    /// Gets all input shapes for this layer.
    /// </summary>
    /// <returns>An array of input shapes.</returns>
    /// <remarks>
    /// <para>
    /// This method returns all input shapes of the layer. This is particularly useful for layers that
    /// accept multiple inputs with different shapes.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you the shapes of all data sources this layer can accept.
    /// 
    /// For layers that combine multiple inputs:
    /// - This returns all the input shapes in an array
    /// - Each shape defines the dimensions of one input source
    /// - Helpful for understanding complex network connections
    /// 
    /// This is most useful for layers like concatenation or merge layers.
    /// </para>
    /// </remarks>
    public virtual int[][] GetInputShapes() => InputShapes;

    /// <summary>
    /// Gets the output shape for this layer.
    /// </summary>
    /// <returns>The output shape as an array of integers.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the output shape of the layer, which defines the dimensions of the tensor
    /// that will be produced when data flows through this layer.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you what shape of data the layer produces.
    /// 
    /// The output shape:
    /// - Shows the dimensions of data after this layer processes it
    /// - Is needed to connect this layer with the next layer
    /// - Helps verify that data flows correctly through the network
    /// 
    /// For example, a convolutional layer might change the number of channels in the data,
    /// which would be reflected in the output shape.
    /// </para>
    /// </remarks>
    public int[] GetOutputShape() => OutputShape;

    /// <summary>
    /// Drops the concrete spatial dimensions from this layer's DECLARED output shape, leaving the
    /// axes it genuinely determines. Called by the shape propagation after it resolves a lazy layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="NeuralNetworkBase{T}.ResolveLazyLayerShapes"/> derives a shape for each lazy layer
    /// by walking <c>Layers</c> in order from the architecture's input. That is only valid when the
    /// model's real forward IS that sequential chain. When it is not — a custom forward, a
    /// downsampling path, branches — the walk pins spatial dimensions onto layers that never receive
    /// them, and the layer then reports a size it does not produce.
    /// </para>
    /// <para>
    /// The channel axis survives because it is usually the layer's own choice (a convolution's
    /// OutputDepth) rather than an echo of the input, so it carries real information and a wrong one
    /// is still worth catching. The spatial axes are the ones the walk cannot verify, and for a
    /// shape-preserving layer they add nothing at all: the relation already says "same as input", so
    /// writing numbers there is pure risk. Declaring them dynamic (-1) is honest — the layer accepts
    /// any spatial extent — and <see cref="VerifyReportedOutputShape(Tensor{T})"/> skips dynamic axes,
    /// so no real check is lost.
    /// </para>
    /// <para>
    /// A layer with a <see cref="ShapeRelationKind"/> keeps claiming its one parameterized axis. A layer
    /// without one but with an <see cref="IShapeContract"/> keeps claiming exactly the axes its contract
    /// marks <see cref="AxisRelation.Form.Fixed"/>, the ones set by its configuration; every other axis
    /// is derived from the input, so the number the walk wrote there is the walk's, not the layer's.
    /// Before the contract was read here, a max-pooling layer (channels same, spatial axes windowed,
    /// no coarse kind) kept PSENet's 640-pixel declaration and threw on a 128-pixel page. A layer with
    /// neither is left exactly as before.
    /// </para>
    /// </remarks>
    internal void RelaxPropagatedSpatialAxes()
    {
        if (OutputShape is null || OutputShape.Length < 2) return;
        if (OutputShapeRelation == ShapeRelationKind.Unknown)
        {
            var claimed = AxesClaimedByContract(OutputShape.Length);
            if (claimed is null) return;
            _claimedAxes = claimed;
        }

        // Keep the NUMBERS — the declared shape is load-bearing: tensor allocation reads it and
        // rejects a -1 outright ("Shape dimension 2 must be non-negative"). Record instead that the
        // spatial axes were inferred by the walk rather than determined by this layer, so the shape
        // contract stops treating them as a claim the layer made.
        _spatialAxesWerePropagated = true;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Built from the declared <see cref="OutputShape"/>, whose -1 entries denote axes this layer
    /// cannot fix. Layers that can name those axes -- so two of them can be asserted equal at
    /// runtime -- override this to supply the names.
    /// </remarks>
    public virtual LayerShape GetOutputLayerShape() => new LayerShape(OutputShape);


    /// <summary>
    /// Gets the weight matrix for layers that have trainable weights.
    /// </summary>
    /// <returns>The weight matrix, or null if the layer has no weights.</returns>
    /// <remarks>
    /// <para>
    /// This method provides access to the layer's weight matrix for layers that use weights
    /// during computation. Layers without weights (like pooling or activation layers) return null.
    /// </para>
    /// <para><b>For Beginners:</b> Weights are the learnable parameters that define how a layer transforms data.
    ///
    /// For example:
    /// - Dense layers use a weight matrix to transform inputs
    /// - Convolutional layers use filters (which are weights) to detect patterns
    /// - Pooling layers have no weights, so they return null
    ///
    /// This method lets you inspect or modify the weights after training.
    /// </para>
    /// </remarks>
    public virtual Tensor<T>? GetWeights() => null;

    /// <summary>
    /// Gets the bias tensor for layers that have trainable biases.
    /// </summary>
    /// <returns>The bias tensor, or null if the layer has no biases.</returns>
    /// <remarks>
    /// <para>
    /// This method provides access to the layer's bias tensor for layers that use biases
    /// during computation. Layers without biases return null.
    /// </para>
    /// <para><b>For Beginners:</b> Biases are learnable offsets added to the layer's output.
    ///
    /// Think of biases as a starting point:
    /// - Without bias: output = weights × input
    /// - With bias: output = weights × input + bias
    ///
    /// Biases help the network learn more flexible patterns by shifting the activation function.
    /// </para>
    /// </remarks>
    public virtual Tensor<T>? GetBiases() => null;

    /// <summary>
    /// Declares the named input ports this layer accepts.
    /// Default: single port named "input" with the layer's input shape.
    /// Override for multi-input layers (e.g., DiffusionResBlock, CrossAttention).
    /// </summary>
    private IReadOnlyList<LayerPort>? _cachedInputPorts;
    public virtual IReadOnlyList<LayerPort> InputPorts =>
        _cachedInputPorts ??=
        [
            new LayerPort(
                "input",
                GetInputShape(),
                ValueDomain: GetInputDomain(GetInputShape()),
                Role: TensorPortRole.Features)
        ];

    /// <summary>
    /// Declares the named output ports this layer produces.
    /// Default: single port named "output" with the layer's output shape.
    /// </summary>
    private IReadOnlyList<LayerPort>? _cachedOutputPorts;
    public virtual IReadOnlyList<LayerPort> OutputPorts =>
        _cachedOutputPorts ??=
        [
            new LayerPort(
                "output",
                GetOutputShape(),
                ValueDomain: PropagatesInputDomain
                    ? LayerInputDomain.Unspecified
                    : LayerInputDomain.Continuous,
                Role: TensorPortRole.Features)
        ];

    /// <summary>
    /// Returns the canonical generated/runtime input contract for this layer. Ordinary layers
    /// inherit a single continuous input; specialized and composite layers are populated from
    /// <c>[TensorPort]</c> declarations by the source generator.
    /// </summary>
    public virtual InputContractManifest GetInputContract(int[]? inputShape = null)
    {
        IReadOnlyList<LayerPort> ports = InputPorts;
        if (inputShape is not null && ports.Count > 0)
        {
            bool primaryBound = false;
            ports = ports.Select(port =>
            {
                if (port.Source != TensorPortSource.External)
                    return port;
                bool isPrimary = !primaryBound;
                primaryBound = true;
                if (!isPrimary) return port;
                return new LayerPort(
                    port.Name,
                    inputShape,
                    port.Required,
                    GetInputDomain(inputShape),
                    port.Role,
                    port.StableId,
                    port.Source,
                    port.Variant,
                    port.ShapeConstraint);
            }).ToArray();
        }

        return new InputContractManifest(GetType().Name, ports, OutputPorts);
    }

    /// <summary>Binds this layer's input contract to a concrete primary-input shape.</summary>
    public BoundInputContract BindInputContract(int[] inputShape, string variant = "default") =>
        GetInputContract(inputShape).Bind(inputShape, GetInputDomain(inputShape), variant);

    /// <summary>
    /// Multi-input forward pass. Receives inputs by name, enabling layers that
    /// need multiple distinct tensors (time embeddings, conditioning, Q/K/V, etc.).
    /// </summary>
    /// <param name="inputs">Named input tensors matching <see cref="InputPorts"/>.</param>
    /// <returns>Output tensor.</returns>
    public Tensor<T> Forward(IReadOnlyDictionary<string, Tensor<T>> inputs)
    {
        var contractShape = inputs.Values.FirstOrDefault()?.Shape.ToArray() ?? GetInputShape();
        var manifest = GetInputContract(contractShape);
        string variant = manifest.ResolveVariant(inputs.Keys);
        var inputShapes = inputs.ToDictionary(
            pair => pair.Key,
            pair => pair.Value.Shape.ToArray(),
            StringComparer.Ordinal);
        inputs = manifest.Bind(inputShapes, variant)
            .ValidateForGraph(inputs);

        var observer = LayerForwardObserver<T>.Current;
        if (observer is null) return ForwardTracedPorts(inputs);

        foreach (var pair in inputs)
        {
            if (pair.Value is not null) observer.ValidateInput(this, pair.Value, pair.Key);
        }

        var output = ForwardTracedPorts(inputs);

        // Record EVERY input against the one output. ResolveProducers() scans backward for the
        // nearest producer of each recorded input, so N records for one layer become N parent
        // edges - which is the whole point: these are the layers that CREATE branching, and
        // until now they were the ones tracing could not see.
        foreach (var input in inputs.Values)
        {
            if (input is not null) observer.Record(this, input, output);
        }

        return output;
    }

    /// <summary>
    /// Named multi-port computation. Multi-port layers override THIS, not <see cref="Forward(IReadOnlyDictionary{string, Tensor{T}})"/>.
    /// </summary>
    /// <param name="inputs">Input tensors keyed by port name.</param>
    /// <returns>The layer's output.</returns>
    /// <remarks>
    /// <para>
    /// The multi-input counterpart of <see cref="ForwardTraced(Tensor{T})"/>, and it exists for a
    /// reason the single-input split did not have to argue for: a layer with several inputs is
    /// exactly a layer where the graph BRANCHES. Leaving this surface unrecorded meant tracing
    /// reconstructed topology perfectly for the straight-line stretches and silently lost every
    /// join - Add, Concatenate, Multiply, cross-attention, memory read/write. A tracer blind to
    /// joins is not recovering a graph, it is recovering a list.
    /// </para>
    /// <para>
    /// Named rather than an overload of <c>ForwardTraced</c> because C# overload resolution would
    /// make a single-tensor call ambiguous for layers that implement both, and a layer picking the
    /// wrong one would be a silent behaviour change rather than a compile error.
    /// </para>
    /// </remarks>
    protected virtual Tensor<T> ForwardTracedPorts(IReadOnlyDictionary<string, Tensor<T>> inputs)
    {
        // Only use single-tensor shortcut for true single-port layers.
        // Multi-port layers must override this method to handle all their inputs.
        if (InputPorts.Count <= 1)
        {
            if (inputs.TryGetValue("input", out var input))
                return Forward(input);

            if (inputs.Count == 1)
                return Forward(inputs.Values.First());
        }

        var missing = InputPorts
            .Where(p => p.Required && !inputs.ContainsKey(p.Name))
            .Select(p => p.Name)
            .ToList();

        if (missing.Count > 0)
            throw new ArgumentException(
                $"{GetType().Name} requires input ports: {string.Join(", ", missing)}. " +
                $"Provided: {string.Join(", ", inputs.Keys)}.");

        throw new NotSupportedException(
            $"{GetType().Name} has {InputPorts.Count} input ports but does not override " +
            $"Forward(IReadOnlyDictionary). Override it to handle: " +
            $"{string.Join(", ", InputPorts.Select(p => p.Name))}.");
    }

    /// <summary>
    /// GPU multi-input forward pass: the same computation as <see cref="Forward(IReadOnlyDictionary{string, Tensor{T}})"/>,
    /// which runs on the device the inputs live on.
    /// </summary>
    public Tensor<T> ForwardGpu(IReadOnlyDictionary<string, Tensor<T>> inputs) => Forward(inputs);


    /// <summary>
    /// Performs the forward pass of the layer.
    /// </summary>
    /// <param name="input">The input tensor to process.</param>
    /// <returns>The output tensor after processing.</returns>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to define the forward pass of the layer.
    /// The forward pass transforms the input tensor according to the layer's operation and activation function.
    /// </para>
    /// <para><b>For Beginners:</b> This method processes your data through the layer.
    /// 
    /// The forward pass:
    /// - Takes input data from the previous layer or the network input
    /// - Applies the layer's specific transformation (like convolution or matrix multiplication)
    /// - Applies any activation function
    /// - Passes the result to the next layer
    /// 
    /// This is where the actual data processing happens during both training and prediction.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// <para>
    /// NOT ABSTRACT ANY MORE, and not the method a layer implements. This is the single point every
    /// forward call passes through, which is what makes graph TRACING possible: with an observer
    /// attached it records which layer produced the tensor that becomes which layer's input, and the
    /// model's real dataflow falls out of one forward pass. The topology was always expressed - in each
    /// model's forward method, in imperative C# - it just was not readable by anything. Now it is.
    /// </para>
    /// <para>
    /// The split mirrors PyTorch's <c>__call__</c> / <c>forward</c> separation and exists for the same
    /// reason: a framework needs one place to stand between the caller and the computation. Layers
    /// override <see cref="ForwardTraced"/>; nothing should override this.
    /// </para>
    /// <para>
    /// MIGRATION: it stays virtual only until every layer moves to ForwardTraced. A layer that still
    /// overrides Forward keeps working and is simply invisible to tracing - a silent coverage hole, so
    /// ADNSHAPE004 reports each one at build time and the count only goes down. Sealing it is the last
    /// step, once that diagnostic reads zero.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> Forward(Tensor<T> input)
    {
        // Most internal layer calls are the ordinary single, unconstrained continuous case. The
        // tensor type already guarantees that such a value has a shape, so rebuilding and binding
        // a manifest on every layer of every training step would add allocations without adding a
        // check. Semantic domains (indices/masks/custom), generated shape rules and multi-port
        // contracts still take the strict path. Public model boundaries validate unconditionally.
        if (RequiresForwardInputValidation)
            input = BindInputContract(input.Shape.ToArray()).ValidateForGraph(input);

        // Shape-only model traversal must stop at leaves. Composite layers still execute their
        // real topology so every child receives the exact runtime shape, but executing a leaf can
        // only materialize weights and perform arithmetic that cannot reveal any additional graph
        // structure. Keeping this boundary in the framework means a new leaf layer automatically
        // participates in allocation-free manifest discovery; authors only describe their unique
        // output shape through OutputShape / OnFirstForward / ShapeInferenceOutput.
        if (IsInferringShapes && GetSubLayers().Count == 0)
            return ShapeInferenceOutput(input);

        if (UseStreamingAllocator)
        {
            var declared = DeclaredParameterTensors();
            if (declared is not null)
            {
                for (int i = 0; i < declared.Count; i++)
                {
                    var tensor = declared[i].Tensor;
                    if (tensor is not null && tensor.StreamingPoolHandle >= 0)
                        WeightRegistry.MaterializeForForward(tensor, Engine);
                }
            }
            else if (GetSubLayers().Count == 0)
            {
                var own = GetTrainableParametersWithoutMaterialization();
                for (int i = 0; i < own.Count; i++)
                {
                    var tensor = own[i];
                    if (tensor is not null && tensor.StreamingPoolHandle >= 0)
                        WeightRegistry.MaterializeForForward(tensor, Engine);
                }
            }
        }

        var observer = LayerForwardObserver<T>.Current;
        var tap = ForwardTap;
        if (observer is null)
        {
            var plain = ForwardTraced(input);
            if (!IsInferringShapes) WeightsInUse = true;
            tap?.Invoke(input, plain);
            return plain;
        }

        observer.ValidateInput(this, input, InputPorts.Count > 0 ? InputPorts[0].Name : null);

        var output = ForwardTraced(input);
        if (!IsInferringShapes) WeightsInUse = true;
        observer.Record(this, input, output);
        tap?.Invoke(input, output);
        return output;
    }

    /// <summary>
    /// Training-time hook called with (input, output) after each <see cref="Forward"/> call, or null. A training-only
    /// objective that needs an activation of the network's own forward (for example multi-token prediction reading the
    /// trunk's final hidden state) takes it from here, on the same tape, instead of running the layers a second time
    /// (which would apply stateful updates such as batch-norm running statistics twice).
    /// </summary>
    internal Action<Tensor<T>, Tensor<T>>? ForwardTap { get; set; }

    /// <summary>
    /// Whether this layer has answered an input, or holds weights that were loaded or set. Until then its weights are an
    /// untouched random draw, which a layer may draw again for another input width; afterwards they must be kept.
    /// </summary>
    internal bool WeightsInUse { get; set; }

    /// <summary>
    /// Whether a layer that sizes itself on its input must build its weights for <paramref name="width"/> features now.
    /// </summary>
    /// <param name="built">Whether the layer has weights.</param>
    /// <param name="builtWidth">The number of features those weights are for.</param>
    /// <param name="width">The number of features of the input.</param>
    /// <exception cref="Exceptions.TensorShapeMismatchException">
    /// The weights are in use and are for another width: building again would replace them with random ones.
    /// </exception>
    private protected bool MustBuildForWidth(bool built, int builtWidth, int width)
    {
        if (!built) return true;
        if (builtWidth == width) return false;
        if (!WeightsInUse) return true;
        throw new Exceptions.TensorShapeMismatchException(
            new[] { builtWidth }, new[] { width }, GetType().Name,
            $"the forward pass (its weights are in use and read {builtWidth} input columns, but this input has {width})");
    }

    internal bool RequiresForwardInputValidation
    {
        get
        {
            var ports = InputPorts;
            return ports.Count != 1 || ports[0].Source != TensorPortSource.External ||
                ports[0].ValueDomain.Kind != LayerInputDomainKind.Continuous || ports[0].ShapeConstraint.IsConstrained;
        }
    }

    /// <summary>
    /// The layer's actual computation. Override THIS, not <see cref="Forward"/>.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>The transformed tensor.</returns>
    /// <remarks>
    /// Virtual rather than abstract purely so the migration off <see cref="Forward"/> can proceed one
    /// layer at a time without a broken build in between. The default throws, because a layer that
    /// implements neither has no computation at all - that is a bug, not a default worth inventing.
    /// <see cref="NotSupportedException"/> rather than <see cref="NotImplementedException"/>: the type
    /// does not support this call at all, and never will without an override; NotImplementedException
    /// promises a later implementation that is not coming.
    /// </remarks>
    protected virtual Tensor<T> ForwardTraced(Tensor<T> input)
        => throw new NotSupportedException(
            $"{GetType().Name} implements neither Forward nor ForwardTraced. Layers must override "
            + "ForwardTraced with their computation.");

    #region Mixed Precision Support

    /// <summary>
    /// Gets the name of this layer for mixed-precision policy lookup.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This name is used to determine whether the layer should
    /// use full precision (FP32) or reduced precision (FP16/FP8) during mixed-precision training.
    ///
    /// Layers like BatchNorm, LayerNorm, and Softmax typically need full precision for stability.
    /// The name is matched against patterns in <see cref="MixedPrecision.LayerPrecisionPolicy"/>.
    /// </para>
    /// </remarks>
    public virtual string LayerName => GetType().Name;

    /// <summary>
    /// Gets the category classification for this layer, used by automated per-layer tools
    /// like quantizers, pruners, pipeline partitioners, and LoRA adapters.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Different types of layers (dense, convolution, attention, etc.)
    /// often need different treatment. For example, a quantizer might keep attention layers at
    /// higher precision while reducing dense layers to lower precision.</para>
    ///
    /// <para>This method classifies the layer based on its type name. Subclasses can override
    /// this to return a more specific category if the default name-based classification
    /// is not accurate.</para>
    /// </remarks>
    /// <returns>The <see cref="LayerCategory"/> that best describes this layer type.</returns>
    public virtual LayerCategory GetLayerCategory()
    {
        var typeName = GetType().Name;

        // Remove generic arity suffix (e.g., "`1")
        int backtickIndex = typeName.IndexOf('`');
        if (backtickIndex >= 0)
        {
            typeName = typeName[..backtickIndex];
        }

        // Attention layers
        if (typeName.Contains("Attention", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Transformer", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Attention;
        }

        // Graph layers
        if (typeName.Contains("Graph", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("MessagePassing", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Mesh", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Graph;
        }

        // Convolution layers (check before Dense since some names overlap)
        if (typeName.Contains("Conv", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Deconv", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Convolution;
        }

        // Recurrent layers
        if (typeName.Contains("LSTM", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("GRU", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Recurrent", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Bidirectional", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Recurrent;
        }

        // Normalization layers
        if (typeName.Contains("Norm", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("BatchNorm", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Normalization;
        }

        // Pooling layers
        if (typeName.Contains("Pool", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Pooling;
        }

        // Activation layers
        if (typeName.Contains("Activation", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("GatedLinearUnit", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Activation;
        }

        // Embedding layers
        if (typeName.Contains("Embedding", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Positional", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Embedding;
        }

        // Regularization layers
        if (typeName.Contains("Dropout", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("GaussianNoise", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Regularization;
        }

        // Residual/skip layers
        if (typeName.Contains("Residual", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Highway", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("SqueezeAndExcitation", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Residual;
        }

        // Feed-forward / MLP block layers
        if (typeName.Contains("FeedForward", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("MixtureOfExperts", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Expert", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.FeedForward;
        }

        // Structural layers
        if (typeName.Contains("Flatten", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Reshape", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Concatenate", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Split", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Add", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Multiply", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Cropping", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Padding", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Upsampling", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("PixelShuffle", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Mean", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("SequenceLast", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Structural;
        }

        // Input layers
        if (typeName.Contains("Input", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Input;
        }

        // Dense/fully-connected layers
        if (typeName.Contains("Dense", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("FullyConnected", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Linear", StringComparison.OrdinalIgnoreCase) ||
            typeName.Contains("Readout", StringComparison.OrdinalIgnoreCase))
        {
            return LayerCategory.Dense;
        }

        return LayerCategory.Other;
    }

    /// <summary>
    /// Estimates the computational cost (FLOPs) for a single forward pass through this layer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> FLOPs (Floating-Point Operations) measure how much
    /// computation this layer requires. Pipeline schedulers use this to distribute layers
    /// evenly across GPUs so no single GPU is a bottleneck.</para>
    ///
    /// <para>The default implementation estimates based on parameter count. Dense layers
    /// override this with <c>2 * inputSize * outputSize</c>. Subclasses should override
    /// for more accurate estimates.</para>
    /// </remarks>
    /// <returns>Estimated FLOPs for one forward pass.</returns>
    public virtual long EstimateFlops()
    {
        // Default: roughly 2 FLOPs per parameter (multiply + accumulate)
        return 2L * ParameterCount;
    }

    /// <summary>
    /// Estimates the activation memory (in bytes) needed during a forward pass.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> During training, each layer saves its output (activation)
    /// so the backward pass can compute gradients. This method estimates how much memory
    /// that output will consume.</para>
    ///
    /// <para>Selective activation checkpointing uses this to decide which layers to
    /// recompute versus which to keep in memory.</para>
    /// </remarks>
    /// <returns>Estimated activation memory in bytes.</returns>
    public virtual long EstimateActivationMemory()
    {
        // Default: output shape elements * sizeof(T)
        var outputShape = GetOutputShape();
        long elements = 1;
        foreach (var dim in outputShape)
        {
            elements *= dim;
        }

        int bytesPerElement = GetBytesPerElement();
        return elements * bytesPerElement;
    }

    /// <summary>
    /// Gets the number of bytes per element for the numeric type <typeparamref name="T"/>.
    /// </summary>
    private static int GetBytesPerElement()
    {
        if (typeof(T) == typeof(double))
            return 8;
        if (typeof(T) == typeof(float))
            return 4;
        if (typeof(T) == typeof(decimal))
            return 16;
        if (typeof(T) == typeof(Half))
            return 2;

        // Fallback: try System.Runtime.InteropServices.Marshal.SizeOf
        try
        {
            return System.Runtime.InteropServices.Marshal.SizeOf<T>();
        }
        catch (ArgumentException)
        {
            System.Diagnostics.Debug.WriteLine(
                $"[LayerBase] Marshal.SizeOf<{typeof(T).Name}>() failed; defaulting to 4 bytes.");
            return 4; // Default to 4 bytes if Marshal.SizeOf can't determine the size for T
        }
    }

    /// <summary>
    /// Gets whether mixed-precision training is currently active.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Check this property to see if the network is currently
    /// running in mixed-precision mode. When true, you may need to handle precision
    /// conversions in your layer implementation.
    /// </para>
    /// </remarks>
    protected static bool IsMixedPrecisionActive => MixedPrecision.MixedPrecisionScope.Current != null;

    /// <summary>
    /// Gets whether this layer should use full precision (FP32) even during mixed-precision training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Some layers need higher precision to work correctly:
    /// - Normalization layers (BatchNorm, LayerNorm) compute mean/variance
    /// - Softmax involves exponentials that can overflow in low precision
    /// - Loss computation needs accuracy
    ///
    /// This property checks the current mixed-precision policy to determine if this layer
    /// is one that should stay in full precision.
    /// </para>
    /// </remarks>
    protected bool ShouldUseFP32
    {
        get
        {
            var scope = MixedPrecision.MixedPrecisionScope.Current;
            return scope?.ShouldUseFP32(LayerName) ?? false;
        }
    }

    /// <summary>
    /// Gets the precision type this layer should use based on the current mixed-precision policy.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This returns the specific precision type (FP16, FP32, FP8, etc.)
    /// that this layer should use according to the current training configuration.
    /// </para>
    /// </remarks>
    protected Enums.MixedPrecisionType CurrentPrecision
    {
        get
        {
            var scope = MixedPrecision.MixedPrecisionScope.Current;
            return scope?.GetLayerPrecision(LayerName) ?? Enums.MixedPrecisionType.None;
        }
    }

    /// <summary>
    /// Performs a forward pass with automatic mixed-precision handling.
    /// </summary>
    /// <param name="input">The input tensor to process.</param>
    /// <returns>The output tensor after processing with appropriate precision.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method wraps the standard Forward pass with
    /// automatic precision handling for mixed-precision training.
    ///
    /// When mixed-precision is active:
    /// - If the layer should use FP32 (like BatchNorm), it processes in full precision
    /// - If the layer can use lower precision, the scope tracks tensor versions
    /// - The precision policy determines which layers need full precision
    ///
    /// This enables faster training on modern GPUs while maintaining numerical stability.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> ForwardWithPrecisionCheck(Tensor<T> input)
    {
        var scope = MixedPrecision.MixedPrecisionScope.Current;

        // If no scope is active, use standard forward pass
        if (scope == null)
        {
            return Forward(input);
        }

        // Check if this layer requires full precision
        bool requiresFP32 = scope.ShouldUseFP32(LayerName);

        if (requiresFP32)
        {
            // Layer needs FP32 - register the input so it can be retrieved if needed
            // For T=float, this is a no-op in terms of precision but tracks the tensor
            string tensorName = $"{LayerName}_input";
            if (typeof(T) == typeof(float) && !scope.HasTensor(tensorName))
            {
                // Only register if it's a float tensor (standard case)
                var floatInput = input as Tensor<float>;
                if (floatInput != null)
                {
                    scope.RegisterAndCastToFP16(tensorName, floatInput);
                }
            }
        }

        // Perform the forward pass
        // The actual precision handling is done at the network level
        // This method allows layers to be aware of the precision context
        return Forward(input);
    }

    #endregion

    /// <summary>
    /// Maps the layer's activation function to a <see cref="FusedActivationType"/> for GPU-fused operations.
    /// </summary>
    /// <returns>
    /// The corresponding <see cref="FusedActivationType"/> for the layer's activation function,
    /// or <see cref="FusedActivationType.None"/> if no activation is configured or the activation
    /// type is not supported for GPU fusion.
    /// </returns>
    /// <remarks>
    /// <para>
    /// This method is used by GPU-optimized layers to determine which fused activation kernel to use.
    /// Fused operations combine matrix multiplication, bias addition, and activation into a single
    /// GPU kernel, reducing memory bandwidth and improving performance.
    /// </para>
    /// <para><b>For Beginners:</b> When running on a GPU, combining multiple operations (like
    /// matrix multiply and activation) into one step is faster than doing them separately.
    /// This method tells the GPU which activation function to include in the combined operation.
    /// </para>
    /// </remarks>
    protected FusedActivationType MapActivationToFused()
    {
        // Check scalar activation first, then vector activation
        if (ScalarActivation is not null)
        {
            return MapActivationInstanceToFused(ScalarActivation);
        }

        if (VectorActivation is not null)
        {
            return MapActivationInstanceToFused(VectorActivation);
        }

        return FusedActivationType.None;
    }

    /// <summary>
    /// Maps an activation function instance to its corresponding <see cref="FusedActivationType"/>.
    /// </summary>
    /// <param name="activation">The activation function instance to map.</param>
    /// <returns>The corresponding fused activation type.</returns>
    private static FusedActivationType MapActivationInstanceToFused(object activation)
    {
        return activation switch
        {
            // A parametric activation whose parameter the fused kernel cannot reproduce (LeakyReLU with a slope other
            // than the kernel's 0.01, ELU with another alpha) declines fusion, so the layer applies it unfused instead
            // of silently getting the kernel's default parameter (#3096).
            AiDotNet.ActivationFunctions.Fused.IFusedActivation declined when !declined.TryGetFusedActivation(out _)
                => FusedActivationType.None,
            ReLUActivation<T> => FusedActivationType.ReLU,
            GELUActivation<T> => FusedActivationType.GELU,
            SigmoidActivation<T> => FusedActivationType.Sigmoid,
            TanhActivation<T> => FusedActivationType.Tanh,
            LeakyReLUActivation<T> => FusedActivationType.LeakyReLU,
            SwishActivation<T> => FusedActivationType.Swish,
            ELUActivation<T> => FusedActivationType.ELU,
            SELUActivation<T> => FusedActivationType.SELU,
            SoftPlusActivation<T> => FusedActivationType.Softplus,
            SoftmaxActivation<T> => FusedActivationType.Softmax,
            MishActivation<T> => FusedActivationType.Mish,
            HardSwishActivation<T> => FusedActivationType.HardSwish,
            HardSigmoidActivation<T> => FusedActivationType.HardSigmoid,
            HardTanhActivation<T> => FusedActivationType.HardTanh,
            IdentityActivation<T> => FusedActivationType.None,
            _ => FusedActivationType.None
        };
    }

    // Backward() removed — tape-based autodiff via ITrainableLayer<T> replaces manual backward.

    #region GPU Training Infrastructure

    /// <summary>
    /// Gets whether this layer has full GPU training support (forward, backward, and parameter updates).
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property indicates whether the layer can perform its entire training cycle on GPU
    /// without downloading data to CPU. A layer has full GPU training support when:
    /// <list type="bullet">
    /// <item><description>ForwardGpu is implemented</description></item>
    /// <item><description>BackwardGpu is implemented</description></item>
    /// <item><description>UpdateParametersGpu is implemented (for layers with trainable parameters)</description></item>
    /// <item><description>GPU weight/bias/gradient buffers are properly managed</description></item>
    /// </list>
    /// </para>
    /// <para><b>For Beginners:</b> This tells you if training can happen entirely on GPU.
    /// 
    /// GPU-resident training is much faster because:
    /// - Data stays on GPU between forward and backward passes
    /// - No expensive CPU-GPU transfers during each training step
    /// - GPU kernels handle all gradient computation
    /// 
    /// Only layers that return true here can participate in fully GPU-resident training.
    /// </para>
    /// </remarks>
    public virtual bool SupportsGpuTraining => false;

    /// <summary>
    /// Gets whether this layer can execute its forward pass on GPU.
    /// </summary>
    /// <remarks>
    /// <para>
    /// True whenever a GPU engine is current. A layer has no GPU-specific forward code: <see cref="Forward(Tensor{T})"/>
    /// runs on the engine that is current, which executes each operation on the device its tensors live on.
    /// </para>
    /// <para><b>For Beginners:</b> Every layer runs on the GPU when the GPU engine is active; this tells you whether it is.
    /// </para>
    /// </remarks>
    public bool CanExecuteOnGpu => Engine is DirectGpuTensorEngine;

    /// <summary>
    /// Gets whether this layer can execute GPU training (forward, backward, parameter update).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Returns true when both the layer supports GPU training AND a GPU engine is currently active. It is false for
    /// <c>double</c>, which the GPU kernels would compute in single precision.
    /// </para>
    /// <para><b>For Beginners:</b> Check this before attempting GPU-resident training.
    /// If false, training will fall back to CPU operations.
    /// </para>
    /// </remarks>
    public virtual bool CanTrainOnGpu => SupportsGpuTraining && DeviceKernelEngine is not null;

    /// <summary>
    /// The GPU engine when this layer may call its device-only methods (<c>SgdMomentumUpdateGpu</c> and the like), or
    /// null when it must use the ordinary engine operations. Those methods compute in single precision and have no CPU
    /// version, so they refuse <c>double</c>; the ordinary operations compute it on the CPU.
    /// </summary>
    private protected DirectGpuTensorEngine? DeviceKernelEngine =>
        GpuTensorHelper.NarrowsToSinglePrecision<T>() ? null : Engine as DirectGpuTensorEngine;

    /// <summary>
    /// Performs the forward pass of the layer on GPU: the same computation as <see cref="Forward(Tensor{T}[])"/>.
    /// </summary>
    /// <param name="inputs">The input tensor(s), usually GPU-resident.</param>
    /// <returns>The output tensor.</returns>
    /// <remarks>
    /// <para>
    /// There is no separate GPU implementation to keep in step with the CPU one. Tensors carry their device, and
    /// the current engine runs each operation where its operands live, so <see cref="Forward(Tensor{T}[])"/> on
    /// GPU-resident inputs with the GPU engine current stays on the GPU. The per-layer GPU overrides this used to
    /// dispatch to computed different outputs from <see cref="Forward(Tensor{T})"/> (ResNet-50 and VGG-16 inference
    /// disagreed with CPU by more than their own output magnitude), so they were removed.
    /// </para>
    /// <para><b>For Beginners:</b> This is Forward(); with the GPU engine active it runs on the graphics card.
    /// </para>
    /// </remarks>
    public Tensor<T> ForwardGpu(params Tensor<T>[] inputs) => Forward(inputs);

    /// <summary>
    /// Updates the layer's parameters on GPU using the specified optimizer configuration.
    /// </summary>
    /// <param name="config">The GPU optimizer configuration specifying the update algorithm and hyperparameters.</param>
    /// <exception cref="NotSupportedException">Thrown when the layer does not support GPU training.</exception>
    /// <remarks>
    /// <para>
    /// This method updates weights and biases directly on GPU using the optimizer specified in the config.
    /// Supported optimizers include SGD, Adam, AdamW, RMSprop, Adagrad, NAG, LARS, and LAMB.
    /// </para>
    /// <para><b>For Beginners:</b> This updates the layer's learned values entirely on GPU.
    /// 
    /// The config determines which optimizer algorithm to use:
    /// - SGD: Simple gradient descent with optional momentum
    /// - Adam: Adaptive learning rates with moment estimates (most popular)
    /// - AdamW: Adam with proper weight decay (recommended for transformers)
    /// 
    /// Using this method keeps all training computation on the GPU for maximum speed.
    /// </para>
    /// </remarks>
    public virtual void UpdateParametersGpu(IGpuOptimizerConfig config)
    {
        throw new NotSupportedException(
            $"GPU parameter updates are not supported by {GetType().Name}. Use UpdateParameters() instead or check CanTrainOnGpu first.");
    }

    /// <summary>
    /// Uploads the layer's weights and biases to GPU memory for GPU-resident training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Call this before starting GPU training to initialize GPU weight buffers.
    /// The CPU weights are copied to GPU and remain there until DownloadWeightsFromGpu is called.
    /// </para>
    /// <para><b>For Beginners:</b> This copies the layer's learned values to the GPU.
    /// 
    /// Call this once at the start of training to:
    /// - Create GPU buffers for weights and biases
    /// - Copy current values from CPU to GPU
    /// - Create GPU buffers for gradients and optimizer states (momentum, etc.)
    /// 
    /// After this, all training can happen on GPU without CPU involvement.
    /// </para>
    /// </remarks>
    public virtual void UploadWeightsToGpu()
    {
        // Default implementation does nothing - layers without trainable parameters don't need this.
        // Layers with parameters should override to upload their specific weight tensors.
    }

    /// <summary>
    /// Downloads the layer's weights and biases from GPU memory back to CPU.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Call this after GPU training to sync weights back to CPU for:
    /// <list type="bullet">
    /// <item><description>Model checkpointing / saving</description></item>
    /// <item><description>CPU inference</description></item>
    /// <item><description>Inspection of trained weights</description></item>
    /// </list>
    /// </para>
    /// <para><b>For Beginners:</b> This copies learned values back from GPU to CPU.
    /// 
    /// During GPU training, weights are modified on GPU and the CPU copy is stale.
    /// Call this to:
    /// - Save the model to disk
    /// - Switch to CPU inference
    /// - Examine what the layer learned
    /// 
    /// This is relatively expensive, so only do it when necessary (not every batch).
    /// </para>
    /// </remarks>
    public virtual void DownloadWeightsFromGpu()
    {
        // Default implementation does nothing - layers without trainable parameters don't need this.
        // Layers with parameters should override to download their specific weight tensors.
    }

    /// <summary>
    /// Resets the GPU gradient accumulators to zero.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Call this at the start of each training batch to clear accumulated gradients from the previous batch.
    /// </para>
    /// <para><b>For Beginners:</b> This clears the "how to improve" information from the last batch.
    /// 
    /// Each batch computes new gradients. Before processing a new batch, you need to:
    /// - Clear the old gradients
    /// - Compute fresh gradients for the current batch
    /// - Update weights based on the new gradients
    /// 
    /// If you forget to zero gradients, they accumulate and training goes wrong!
    /// </para>
    /// </remarks>
    public virtual void ZeroGradientsGpu()
    {
        // Default implementation does nothing.
        // Layers with GPU training should override to zero their gradient buffers.
    }

    #endregion

    /// <summary>
    /// Updates the parameters of the layer using the calculated gradients.
    /// </summary>
    /// <param name="learningRate">The learning rate to use for the parameter updates.</param>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to define how the layer's parameters
    /// are updated during training. The learning rate controls the size of the parameter updates.
    /// </para>
    /// <para><b>For Beginners:</b> This method updates the layer's internal values during training.
    /// 
    /// When updating parameters:
    /// - The weights, biases, or other parameters are adjusted to reduce prediction errors
    /// - The learning rate controls how big each update step is
    /// - Smaller learning rates mean slower but more stable learning
    /// - Larger learning rates mean faster but potentially unstable learning
    /// 
    /// This is how the layer "learns" from data over time, gradually improving
    /// its ability to extract useful patterns from inputs.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// <para>
    /// Concrete and INTENTIONALLY EMPTY. This is a legacy hook: tape-based autodiff drives
    /// parameter updates through the engine's optimizer integration, so by the time anything could
    /// call this, the tape's backward pass has already accumulated and applied gradients to the
    /// registered trainable tensors. 75 layers already implement it as an explicit no-op for
    /// exactly that reason; making the base do the same lets them stop restating it.
    /// </para>
    /// <para>
    /// A base that performed the obvious SGD step would be actively WRONG here — it would apply
    /// gradients the tape has already applied, double-stepping every parameter. That failure mode
    /// is not hypothetical: double-updating a composite's children is what collapsed HiFiGAN to
    /// uniform output earlier in this work, with an L2 distance of exactly zero between distinct
    /// inputs after training.
    /// </para>
    /// <para>
    /// Layers implementing a genuine manual step (DenseLayer's velocity/GPU path,
    /// FullyConnectedLayer's direct descent) continue to override, and 254 do. The change is only
    /// that an empty body no longer has to be written out to satisfy an abstract member.
    /// </para>
    /// </remarks>
    public virtual void UpdateParameters(T learningRate)
    {
    }

    /// <summary>
    /// Gets the types of activation functions used by this layer.
    /// </summary>
    /// <returns>An enumerable of activation function types.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the types of activation functions used by this layer. This is useful for
    /// serialization and debugging purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you what kinds of activation functions the layer uses.
    /// 
    /// This information:
    /// - Helps identify what non-linearities are applied in the layer
    /// - Is useful for saving/loading models
    /// - Helps with debugging and visualization
    /// 
    /// The information is returned as standardized activation types (like ReLU, Sigmoid, etc.)
    /// rather than the actual function objects.
    /// </para>
    /// </remarks>
    public virtual IEnumerable<ActivationFunction> GetActivationTypes()
    {
        if (ScalarActivation != null)
        {
            yield return GetActivationTypeFromFunction(ScalarActivation);
        }

        if (VectorActivation != null)
        {
            yield return GetActivationTypeFromFunction(VectorActivation);
        }
    }

    /// <summary>
    /// Gets the standardized activation function type from an activation function object.
    /// </summary>
    /// <param name="activationFunction">The activation function object.</param>
    /// <returns>The standardized activation function type.</returns>
    /// <remarks>
    /// <para>
    /// This method determines the standardized type of an activation function from its runtime type.
    /// This allows the layer to expose a consistent interface for activation function types.
    /// </para>
    /// <para><b>For Beginners:</b> This method converts a specific activation function to its standard type.
    /// 
    /// This conversion:
    /// - Takes an actual activation function object
    /// - Identifies what kind of function it is (ReLU, Sigmoid, etc.)
    /// - Returns a standardized identifier for that function type
    /// 
    /// This helps with saving models and making the network structure more understandable.
    /// </para>
    /// </remarks>
    private static ActivationFunction GetActivationTypeFromFunction(object activationFunction)
    {
        return activationFunction switch
        {
            SoftmaxActivation<T> => ActivationFunction.Softmax,
            SigmoidActivation<T> => ActivationFunction.Sigmoid,
            ReLUActivation<T> => ActivationFunction.ReLU,
            TanhActivation<T> => ActivationFunction.Tanh,
            IdentityActivation<T> => ActivationFunction.Identity,
            LeakyReLUActivation<T> => ActivationFunction.LeakyReLU,
            ELUActivation<T> => ActivationFunction.ELU,
            SELUActivation<T> => ActivationFunction.SELU,
            SoftPlusActivation<T> => ActivationFunction.Softplus,
            SoftSignActivation<T> => ActivationFunction.SoftSign,
            SwishActivation<T> => ActivationFunction.Swish,
            GELUActivation<T> => ActivationFunction.GELU,
            ActivationFunctions.ExactGELUActivation<T> => ActivationFunction.GELU,
            LiSHTActivation<T> => ActivationFunction.LiSHT,
            _ => ActivationFunction.Identity
        };
    }

    /// <summary>
    /// Performs the forward pass of the layer with multiple input tensors.
    /// </summary>
    /// <param name="inputs">The input tensors to process.</param>
    /// <returns>The output tensor after processing.</returns>
    /// <exception cref="ArgumentException">Thrown when no input tensors are provided or when input tensors have incompatible shapes.</exception>
    /// <remarks>
    /// <para>
    /// This method implements a default forward pass for layers that accept multiple inputs. By default,
    /// it concatenates the inputs along the channel dimension. Derived classes can override this method
    /// to implement more specific behavior for multiple inputs.
    /// </para>
    /// <para><b>For Beginners:</b> This method handles processing multiple inputs through the layer.
    /// 
    /// When a layer needs to combine multiple data sources:
    /// - This method takes all the input tensors
    /// - By default, it combines them by stacking them along the channel dimension
    /// - It checks that the inputs are compatible (same shape except for channels)
    /// - It then passes the combined data forward
    /// 
    /// For example, if combining features from two sources each with 10 channels,
    /// this would create a tensor with 20 channels by default.
    /// 
    /// Specialized layers can override this to combine inputs in different ways.
    /// </para>
    /// </remarks>
    /// <summary>
    /// True when this layer's single-tensor <see cref="Forward(Tensor{T})"/> cannot serve it, and every
    /// caller must reach it with the separate inputs instead.
    /// </summary>
    /// <remarks>
    /// AddLayer, MultiplyLayer and ConcatenateLayer throw from the single-input path, because "add" is
    /// not defined for one tensor. That throw is the correct contract, but it is only discoverable by
    /// triggering it -- so a caller holding an <c>ILayer&lt;T&gt;</c> (LayerGraph, executing a join) had
    /// no way to know it must not pass one combined tensor, and the failure surfaced as a
    /// NotSupportedException at the first forward. This makes the requirement something a caller can
    /// ask about beforehand. It is declared here rather than on <c>ILayer&lt;T&gt;</c> because the
    /// project still targets net471, where a default interface member is not available.
    /// </remarks>
    public virtual bool RequiresMultipleInputs => false;

    public Tensor<T> Forward(params Tensor<T>[] inputs)
    {
        if (inputs is null)
            throw new ArgumentNullException(nameof(inputs));

        var observer = LayerForwardObserver<T>.Current;
        if (observer is null) return ForwardTracedMany(inputs);

        for (int i = 0; i < inputs.Length; i++)
        {
            if (inputs[i] is null) continue;
            string? portName = i < InputPorts.Count ? InputPorts[i].Name : null;
            observer.ValidateInput(this, inputs[i], portName);
        }

        var output = ForwardTracedMany(inputs);

        // One record per input, same as the named-port path - N records become N parent edges.
        // Guarded on Length > 1: a single-element call delegates to Forward(Tensor<T>) below,
        // which records it itself, and recording here too would duplicate the edge.
        if (inputs.Length > 1)
        {
            foreach (var input in inputs)
            {
                if (input is not null) observer.Record(this, input, output);
            }
        }

        return output;
    }

    /// <summary>
    /// Positional multi-input computation. Multi-input layers override THIS, not
    /// <see cref="Forward(Tensor{T}[])"/>.
    /// </summary>
    /// <param name="inputs">Input tensors in port order.</param>
    /// <returns>The layer's output.</returns>
    /// <remarks>
    /// The positional counterpart of <see cref="ForwardTracedPorts"/>. Both exist because the
    /// codebase already had both calling conventions; unifying them would be a wide, behaviour-
    /// changing refactor of every multi-input layer, whereas making each one traceable is not.
    /// </remarks>
    protected virtual Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs == null || inputs.Length == 0)
        {
            throw new ArgumentException("At least one input tensor is required.");
        }

        if (inputs.Length == 1)
        {
            // If there's only one input, use the standard Forward method
            return Forward(inputs[0]);
        }

        // Default behavior: concatenate along the channel dimension (assuming NCHW format)
        int channelDimension = 1;

        // Ensure all input tensors have the same shape except for the channel dimension
        for (int i = 1; i < inputs.Length; i++)
        {
            if (inputs[i].Rank != inputs[0].Rank)
            {
                throw new ArgumentException($"All input tensors must have the same rank. Tensor at index {i} has a different rank.");
            }

            for (int dim = 0; dim < inputs[i].Rank; dim++)
            {
                if (dim != channelDimension && inputs[i].Shape[dim] != inputs[0].Shape[dim])
                {
                    throw new ArgumentException($"Input tensors must have the same dimensions except for the channel dimension. Mismatch at dimension {dim} for tensor at index {i}.");
                }
            }
        }

        // Calculate the total number of channels
        int totalChannels = inputs.Sum(t => t.Shape[channelDimension]);

        // Create the output shape
        int[] outputShape = new int[inputs[0].Rank];
        Array.Copy(inputs[0].Shape.ToArray(), outputShape, inputs[0].Rank);
        outputShape[channelDimension] = totalChannels;

        // Create the output tensor
        Tensor<T> output = new Tensor<T>(outputShape);

        // Copy data from input tensors to the output tensor
        int channelOffset = 0;
        for (int i = 0; i < inputs.Length; i++)
        {
            int channels = inputs[i].Shape[channelDimension];
            for (int c = 0; c < channels; c++)
            {
                var slice = inputs[i].Slice(channelDimension, c, c + 1);
                output.SetSlice(channelDimension, channelOffset + c, slice);
            }

            channelOffset += channels;
        }

        return output;
    }

    /// <summary>
    /// Cached pre-activation input from the most recent ApplyActivation call.
    /// Used by ApplyActivationDerivativeFromOutput when the activation doesn't implement
    /// IOutputDerivative (e.g., GELU, SiLU, ELU). Without this, the fallback computes
    /// f'(f(x)) instead of the correct f'(x).
    /// </summary>
    [Scratch]
    private readonly Stack<Tensor<T>> _preActivationCache = new();

    /// <summary>
    /// Applies the activation function to a tensor and caches the pre-activation input
    /// for correct derivative computation in the backward pass.
    /// </summary>
    /// <param name="input">The input tensor to activate.</param>
    /// <returns>The activated tensor.</returns>
    protected Tensor<T> ApplyActivation(Tensor<T> input)
    {
        // The push/pop discipline only balances on the eager-backward path,
        // where every ApplyActivation call from Forward is matched by an
        // ApplyActivationDerivativeFromOutput call from Backward. Cases where
        // the pop never runs leak one Tensor<T> per layer per forward call:
        //
        //   - Tape-based training (Transformer.Train -> TrainWithTape):
        //     backward goes through the autodiff graph, not through
        //     ApplyActivationDerivativeFromOutput. Issue #1227 documented this
        //     at ~13 tensors/call (~775 KB/call) on a 4-encoder-layer
        //     Transformer (4 MHA + 8 Dense + 1 output dense).
        //
        //   - Inference / eval (IsTrainingMode == false): no backward runs at
        //     all, so the push is pure dead weight that accumulates one entry
        //     per Forward call indefinitely.
        //
        //   - A NoGradScope with training mode on: no tape records and no eager backward follows, so each forward
        //     pushed one tensor per layer for good. A finite-difference gradient check (thousands of training-mode
        //     objective evaluations under NoGradScope) grew DemucsNoise past 13 GB and killed the CI runner.
        //
        //   - A compiled-plan trace (GraphMode): the forward is recorded into a plan whose backward runs the
        //     engine's own backward functions, never ApplyActivationDerivativeFromOutput. DDPM's trace pushed one
        //     batch-sized pre-activation per activating layer and kept them for the model's life: about 1.4 GB of
        //     a 6.7 GB step at batch 64.
        //
        // Only push when we know the eager backward will drain it: training
        // mode ON, not tracing a compiled plan, not inside an inference or no-grad scope, no tape recording.
        // The tape path already preserves the pre-activation reference through its
        // recorded GradFn closures, and an InferenceMode scope guarantees no backward
        // at all — both make the cache redundant (and leaving it set would alias arena
        // scratch across a denoise-loop Reset — issue #1668).
        bool eagerBackwardWillRun =
            IsTrainingMode
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && !InferenceMode.IsActive
            && !NoGradScope<T>.IsSuppressed
            && GradientTape<T>.Current is null;
        if (eagerBackwardWillRun)
        {
            _preActivationCache.Push(input);
        }

        // Route through the central ActivationHelper dispatch so the activation runs
        // on tape-connected Engine kernels (the previous direct .Activate(Tensor)
        // calls rebuild the tensor element-wise and detach the autodiff graph,
        // stopping gradients reaching this layer's trainable parameters under
        // tape-based training).
        if (VectorActivation != null)
        {
            return ActivationHelper.ApplyActivation(VectorActivation, input, Engine);
        }

        if (ScalarActivation != null)
        {
            return ActivationHelper.ApplyActivation(ScalarActivation, input, Engine);
        }

        return input;
    }

    /// <summary>
    /// Applies the activation function to a vector.
    /// </summary>
    /// <param name="input">The input vector to activate.</param>
    /// <returns>The activated vector.</returns>
    /// <remarks>
    /// <para>
    /// This method applies the layer's activation function to a vector. It uses the vector activation function
    /// if one is specified, or applies the scalar activation function element-wise if no vector activation is available.
    /// </para>
    /// <para><b>For Beginners:</b> This method applies the activation function to a vector of values.
    /// 
    /// This method:
    /// - First checks if a vector activation function is available (processes all elements together)
    /// - If not, uses the scalar activation function (processes each element independently)
    /// - If neither is available, returns the input unchanged (identity function)
    /// 
    /// This flexibility allows the layer to use the most appropriate activation method 
    /// based on what was specified during creation.
    /// </para>
    /// </remarks>
    protected Vector<T> ApplyActivation(Vector<T> input)
    {
        if (VectorActivation != null)
        {
            // Use centralized ActivationHelper for optimized activation dispatch
            return ActivationHelper.ApplyActivation(VectorActivation, input, Engine);
        }
        else if (ScalarActivation != null)
        {
            return input.Transform(ScalarActivation.Activate);
        }
        else
        {
            return input; // Identity activation
        }
    }

    /// <summary>
    /// Applies a scalar activation function to each element of a tensor.
    /// </summary>
    /// <param name="activation">The scalar activation function to apply.</param>
    /// <param name="input">The input tensor to activate.</param>
    /// <returns>The activated tensor.</returns>
    /// <remarks>
    /// <para>
    /// This helper method applies a scalar activation function to each element of a tensor. If the activation
    /// function is null, it returns the input tensor unchanged.
    /// </para>
    /// <para><b>For Beginners:</b> This method applies an activation function to each value in a tensor.
    /// 
    /// Activation functions:
    /// - Transform values in specific ways (like sigmoid squeezes values between 0 and 1)
    /// - Add non-linearity, which helps neural networks learn complex patterns
    /// - Are applied individually to each number in the data
    /// 
    /// If no activation function is provided, the values pass through unchanged.
    /// </para>
    /// </remarks>
    protected Tensor<T> ActivateTensor(IActivationFunction<T>? activation, Tensor<T> input)
    {
        if (activation == null)
        {
            return input;
        }

        return input.Transform((x, _) => activation.Activate(x));
    }

    /// <summary>
    /// Applies a vector activation function to a tensor.
    /// </summary>
    /// <param name="activation">The vector activation function to apply.</param>
    /// <param name="input">The input tensor to activate.</param>
    /// <returns>The activated tensor.</returns>
    /// <remarks>
    /// <para>
    /// This helper method applies a vector activation function to a tensor. If the activation function is null,
    /// it returns the input tensor unchanged. Vector activation functions operate on entire tensors at once,
    /// which can be more efficient than element-wise operations.
    /// </para>
    /// <para><b>For Beginners:</b> This method applies an activation function to an entire tensor at once.
    /// 
    /// Vector activation functions:
    /// - Process entire groups of values simultaneously
    /// - Can be more efficient than processing one value at a time
    /// - Provide the same mathematical result but often faster
    /// 
    /// If no activation function is provided, the values pass through unchanged.
    /// </para>
    /// </remarks>
    protected Tensor<T> ActivateTensor(IVectorActivationFunction<T>? activation, Tensor<T> input)
    {
        if (activation == null)
        {
            return input;
        }

        return activation.Activate(input);
    }

    /// <summary>
    /// Calculates a standard input shape for 2D data with batch size of 1.
    /// </summary>
    /// <param name="inputDepth">The depth (number of channels) of the input.</param>
    /// <param name="height">The height of the input.</param>
    /// <param name="width">The width of the input.</param>
    /// <returns>An array representing the input shape [batch, depth, height, width].</returns>
    /// <remarks>
    /// <para>
    /// This helper method calculates a standard input shape for 2D data (like images) with a batch size of 1.
    /// The shape follows the NCHW (batch, channels, height, width) format.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a standard shape for image-like data.
    /// 
    /// When working with images or similar 2D data:
    /// - This creates a standard shape array in the format [batch, channels, height, width]
    /// - The batch dimension is set to 1 (processing one item at a time)
    /// - The other dimensions come from the parameters
    /// 
    /// For example, for a 28x28 grayscale image, you might use inputDepth=1, height=28, width=28,
    /// resulting in a shape of [1, 1, 28, 28].
    /// </para>
    /// </remarks>
    protected static int[] CalculateInputShape(int inputDepth, int height, int width)
    {
        return [1, inputDepth, height, width];
    }

    /// <summary>
    /// Calculates a standard output shape for 2D data with batch size of 1.
    /// </summary>
    /// <param name="outputDepth">The depth (number of channels) of the output.</param>
    /// <param name="outputHeight">The height of the output.</param>
    /// <param name="outputWidth">The width of the output.</param>
    /// <returns>An array representing the output shape [batch, depth, height, width].</returns>
    /// <remarks>
    /// <para>
    /// This helper method calculates a standard output shape for 2D data (like images) with a batch size of 1.
    /// The shape follows the NCHW (batch, channels, height, width) format.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a standard shape for image-like output data.
    /// 
    /// When defining the output shape for 2D data:
    /// - This creates a standard shape array in the format [batch, channels, height, width]
    /// - The batch dimension is set to 1 (producing one output at a time)
    /// - The other dimensions come from the parameters
    /// 
    /// For example, if a convolutional layer produces 16 feature maps of size 14x14,
    /// you might use outputDepth=16, outputHeight=14, outputWidth=14.
    /// </para>
    /// </remarks>
    protected static int[] CalculateOutputShape(int outputDepth, int outputHeight, int outputWidth)
    {
        return [1, outputDepth, outputHeight, outputWidth];
    }

    /// <summary>
    /// Creates a complete, independent copy of this layer.
    /// </summary>
    /// <returns>A reconstructed instance carrying the layer's configuration and learned state.</returns>
    /// <remarks>
    /// <para>
    /// This method routes through the generated construction-state factory and the common tensor-state
    /// installer. Derived layers should declare their constructor and tensor state; they should not
    /// override this method.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a duplicate of this layer.
    /// 
    /// When copying a layer:
    /// - Basic properties like shapes are duplicated
    /// - Activation functions are cloned
    /// - The new layer works independently from the original
    /// 
    /// This is useful for:
    /// - Creating similar layers with small variations
    /// - Implementing complex network architectures with repeated patterns
    /// - Saving a layer's state before making changes
    /// </para>
    /// </remarks>
    public virtual LayerBase<T> Clone()
        => (LayerBase<T>)LayerCloning.Clone(this, CloneOptions.Full);

    /// <inheritdoc />
    LayerBase<T> AiDotNet.Interfaces.ICloneable<LayerBase<T>>.DeepCopy() => Clone();

    /// <summary>
    /// Rebuilds only this layer's constructor-owned structure for an enclosing configuration clone.
    /// </summary>
    /// <remarks>
    /// CloneEngine restores the enclosing model's learned state after construction. Using the public
    /// full clone contract for a layer held inside a constructor container would read and materialize
    /// the source layer's lazy weights merely to build that temporary graph, then transfer the same
    /// state again at the parent boundary. The configuration contract keeps that construction phase
    /// structural and allocation-free; the parent's shared state transfer remains authoritative.
    /// </remarks>
    object AiDotNet.Models.IConfigurationCloneable.CloneConfiguration()
        => LayerCloning.Clone(this, CloneOptions.Architecture);

    /// <summary>
    /// Calculates the derivative of a scalar activation function for each element of a tensor.
    /// </summary>
    /// <param name="activation">The scalar activation function.</param>
    /// <param name="input">The input tensor.</param>
    /// <returns>A tensor containing the derivatives.</returns>
    /// <remarks>
    /// <para>
    /// This helper method calculates the derivative of a scalar activation function for each element of a tensor.
    /// If the activation function is null, it returns a tensor filled with ones, representing the derivative of
    /// the identity function.
    /// </para>
    /// <para><b>For Beginners:</b> This method calculates how sensitive each value is to changes.
    /// 
    /// The derivative:
    /// - Measures how much the output changes when the input changes slightly
    /// - Is essential for the backpropagation algorithm during training
    /// - Helps determine how to adjust weights to reduce errors
    /// 
    /// If no activation function is provided, it assumes the identity function (y = x),
    /// which has a derivative of 1 everywhere.
    /// </para>
    /// </remarks>
    protected Tensor<T> DerivativeTensor(IActivationFunction<T>? activation, Tensor<T> input)
    {
        if (activation == null)
        {
            return Tensor<T>.CreateDefault(input._shape, NumOps.One);
        }

        return activation.Derivative(input);
    }

    /// <summary>
    /// Applies the derivative of the activation function to a single value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <param name="outputGradient">The output gradient.</param>
    /// <returns>The input gradient after applying the activation derivative.</returns>
    /// <remarks>
    /// <para>
    /// This method applies the derivative of the layer's activation function to a single value during the
    /// backward pass. It multiplies the derivative of the activation function at the input value by the
    /// output gradient.
    /// </para>
    /// <para><b>For Beginners:</b> This calculates how a small change in one value affects the output.
    /// 
    /// During backpropagation:
    /// - We need to know how sensitive each value is to changes
    /// - This method calculates that sensitivity for a single value
    /// - It multiplies the activation derivative by the incoming gradient
    /// 
    /// This helps determine how much each individual value should be adjusted during training.
    /// </para>
    /// </remarks>
    protected T ApplyActivationDerivative(T input, T outputGradient)
    {
        if (ScalarActivation != null)
        {
            return NumOps.Multiply(ScalarActivation.Derivative(input), outputGradient);
        }
        else
        {
            // Identity activation: derivative is just the output gradient
            return outputGradient;
        }
    }

    /// <summary>
    /// Applies the derivative of the activation function to a tensor.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <param name="outputGradient">The output gradient tensor.</param>
    /// <returns>The input gradient tensor after applying the activation derivative.</returns>
    /// <exception cref="ArgumentException">
    /// Thrown when the input and output gradient tensors have different ranks AND different element counts.
    /// When ranks differ but element counts match (e.g., a layer reshapes 1D to 2D internally),
    /// the output gradient is automatically reshaped to match the input rank.
    /// </exception>
    /// <remarks>
    /// <para>
    /// This method applies the derivative of the layer's activation function to a tensor during the
    /// backward pass. It multiplies the derivative of the activation function at each point in the input tensor
    /// by the corresponding output gradient. If the input and output gradient have different ranks but the same
    /// total element count, the gradient is reshaped to match the input — this handles layers that reshape
    /// internally (e.g., DenseLayer and RecurrentLayer promoting 1D input to 2D).
    /// </para>
    /// <para><b>For Beginners:</b> This calculates how small changes in values affect the output.
    ///
    /// During backpropagation:
    /// - This method handles tensors (multi-dimensional arrays of values)
    /// - It applies the correct derivative calculation based on the activation type
    /// - If the gradient shape doesn't match the input shape but has the same number of elements,
    ///   it automatically reshapes the gradient (this happens when layers change dimensionality internally)
    /// - For vector activations, it uses the specialized derivative method
    /// - For scalar activations, it applies the derivative to each value independently
    ///
    /// This is a key part of the math that allows neural networks to learn through backpropagation.
    /// </para>
    /// </remarks>
    protected Tensor<T> ApplyActivationDerivative(Tensor<T> input, Tensor<T> outputGradient)
    {
        // Reshape outputGradient to match input rank if they differ but have the same total elements.
        // This happens when a layer reshapes internally (e.g., 1D→2D in DenseLayer, RecurrentLayer).
        if (input.Rank != outputGradient.Rank && input.Length == outputGradient.Length)
        {
            outputGradient = outputGradient.Reshape(input._shape);
        }
        else if (input.Rank != outputGradient.Rank)
        {
            throw new ArgumentException(
                $"Input rank {input.Rank} and output gradient rank {outputGradient.Rank} differ " +
                $"with different element counts ({input.Length} vs {outputGradient.Length}).");
        }

        if (VectorActivation != null)
        {
            var derivative = VectorActivation.Derivative(input);

            if (derivative.Rank == input.Rank)
            {
                return derivative.ElementwiseMultiply(outputGradient);
            }

            if (derivative.Rank != input.Rank + 1)
            {
                throw new ArgumentException("Vector activation derivative tensor has an unexpected rank.");
            }

            int vectorLength = input.Shape[input.Shape.Length - 1];
            int batchElements = input.Length / vectorLength;
            var flatDerivative = derivative.Reshape(new[] { batchElements, vectorLength, vectorLength });
            var flatOutputGrad = outputGradient.Reshape(new[] { batchElements, vectorLength, 1 });

            // Batched matrix-vector multiply: inputGrad[i] = derivative[i] @ gradient[i]. The result is a
            // fresh buffer, detached from the tape as the per-row copy into a new tensor was.
            Tensor<T> flatInputGrad;
            using (new NoGradScope<T>())
            {
                flatInputGrad = Engine.TensorBatchMatMul(flatDerivative, flatOutputGrad);   // [batch, V, 1]
            }

            return flatInputGrad.Reshape(input._shape);
        }
        else if (ScalarActivation != null)
        {
            // Element-wise application of scalar activation derivative
            // Optimized to use Tensor operations
            return ScalarActivation.Derivative(input).ElementwiseMultiply(outputGradient);
        }
        else
        {
            // Identity activation: derivative is just the output gradient
            return outputGradient;
        }
    }

    /// <summary>
    /// Applies activation derivative given the POST-activation output value.
    /// Use this when you have the output (y = f(x)) instead of the pre-activation input (x).
    /// For sigmoid: derivative = y * (1 - y). For tanh: derivative = 1 - y^2.
    /// Falls back to using the cached pre-activation input if the activation doesn't implement
    /// IOutputDerivative (e.g., GELU, SiLU, ELU, CELU).
    /// </summary>
    protected Tensor<T> ApplyActivationDerivativeFromOutput(Tensor<T> output, Tensor<T> outputGradient)
    {
        if (ScalarActivation is IOutputDerivative<T> outputDeriv)
        {
            var deriv = outputDeriv.DerivativeFromOutput(output);
            // Reshape derivative to match gradient shape if needed (e.g., CapsuleNet
            // flattened reconstruction layer outputs different rank than gradient)
            if (deriv.Length == outputGradient.Length && deriv.Rank != outputGradient.Rank)
            {
                deriv = deriv.Reshape(outputGradient._shape);
            }
            // Pop the cached pre-activation to keep cache balanced
            if (_preActivationCache.Count > 0) _preActivationCache.Pop();
            return Engine.TensorMultiply(deriv, outputGradient);
        }
        // Use cached pre-activation input if available, otherwise fall back to output.
        // This prevents computing f'(f(x)) instead of f'(x) for activations like GELU
        // that don't implement IOutputDerivative.
        var preActivationInput = _preActivationCache.Count > 0
            ? _preActivationCache.Pop()
            : output;
        return ApplyActivationDerivative(preActivationInput, outputGradient);
    }

    /// <summary>
    /// Computes the Jacobian matrix of the activation function for a given input vector.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <returns>The Jacobian matrix of the activation function at the input.</returns>
    /// <remarks>
    /// <para>
    /// This method computes the Jacobian matrix of the activation function, which represents how each
    /// output element changes with respect to each input element. For vector activation functions,
    /// it uses the function's derivative method. For scalar activation functions, it creates a diagonal
    /// matrix with the derivatives.
    /// </para>
    /// <para><b>For Beginners:</b> This calculates a matrix that shows how changes in inputs affect outputs.
    /// 
    /// The Jacobian matrix:
    /// - Shows how each output value depends on each input value
    /// - For scalar activations, it's a diagonal matrix (each output depends only on the corresponding input)
    /// - For vector activations, it can have off-diagonal elements (outputs depend on multiple inputs)
    /// 
    /// This is an advanced concept used in certain optimization techniques and for 
    /// precise gradient calculations.
    /// </para>
    /// </remarks>
    protected Matrix<T> ComputeActivationJacobian(Vector<T> input)
    {
        if (VectorActivation != null)
        {
            return VectorActivation.Derivative(input);
        }
        else if (ScalarActivation != null)
        {
            // Create a diagonal matrix with the derivatives
            Vector<T> derivatives = input.Transform(ScalarActivation.Derivative);
            return Matrix<T>.CreateDiagonal(derivatives);
        }
        else
        {
            // Identity function: Jacobian is the identity matrix
            return Matrix<T>.CreateIdentity(input.Length);
        }
    }

    /// <summary>
    /// Applies the derivative of the activation function to a vector.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <param name="outputGradient">The output gradient vector.</param>
    /// <returns>The input gradient vector after applying the activation derivative.</returns>
    /// <remarks>
    /// <para>
    /// This method applies the derivative of the activation function to a vector during the backward pass.
    /// It computes the Jacobian matrix of the activation function and multiplies it by the output gradient.
    /// </para>
    /// <para><b>For Beginners:</b> This calculates how changes in a vector of values affect the output.
    /// 
    /// For vector operations:
    /// - This method computes the full matrix of relationships between inputs and outputs
    /// - It then multiplies this matrix by the incoming gradient
    /// - The result shows how each input value should be adjusted
    /// 
    /// This is a more comprehensive approach than the element-wise method,
    /// accounting for cases where each output depends on multiple inputs.
    /// </para>
    /// </remarks>
    protected Vector<T> ApplyActivationDerivative(Vector<T> input, Vector<T> outputGradient)
    {
        Matrix<T> jacobian = ComputeActivationJacobian(input);
        return jacobian.Multiply(outputGradient);
    }

    /// <summary>
    /// Updates the parameters of the layer with the given vector of parameter values.
    /// </summary>
    /// <param name="parameters">A vector containing all parameters to set.</param>
    /// <exception cref="ArgumentException">Thrown when the parameters vector has incorrect length.</exception>
    /// <remarks>
    /// <para>
    /// This method sets all the parameters of the layer from a single vector of parameters.
    /// The parameters vector must have the correct length to match the total number of parameters in the layer.
    /// </para>
    /// <para><b>For Beginners:</b> This method updates all the learnable values in the layer at once.
    /// 
    /// When updating parameters:
    /// - The input must be a vector with the correct length
    /// - This replaces all the current parameters with the new ones
    /// - Throws an error if the input doesn't match the expected number of parameters
    /// 
    /// This is useful for:
    /// - Optimizers that work with all parameters at once
    /// - Applying parameters from another source
    /// - Setting parameters to specific values for testing
    /// </para>
    /// </remarks>
    public virtual void UpdateParameters(Vector<T> parameters)
    {
        if (parameters.Length != ParameterCount)
        {
            throw new ArgumentException($"Expected {ParameterCount} parameters, but got {parameters.Length}");
        }

        SetParameters(parameters);
    }

    /// <summary>
    /// Gets the total number of parameters in this layer.
    /// </summary>
    /// <value>
    /// The total number of trainable parameters.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property returns the total number of trainable parameters in the layer. By default, it returns
    /// the length of the Parameters vector, but derived classes can override this to calculate the number
    /// of parameters differently.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you how many learnable values the layer has.
    /// 
    /// The parameter count:
    /// - Shows how complex the layer is
    /// - Indicates how many values need to be learned during training
    /// - Can help estimate memory usage and computational requirements
    /// 
    /// Layers with more parameters can potentially learn more complex patterns
    /// but may also require more data to train effectively.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Cache for the base <see cref="ParameterCount"/> getter. -1 sentinel
    /// means "not yet computed / invalidated"; a non-negative value is
    /// the cached count. Invalidated by <see cref="RegisterTrainableParameter"/>,
    /// <see cref="RegisterSubLayer"/>, and <see cref="ResolveShapes"/> —
    /// any path that can change the parameter set. Subclasses that
    /// override <see cref="ParameterCount"/> bypass this cache and are
    /// responsible for their own purity / caching.
    /// </summary>
    private long _cachedParameterCount = -1;

    /// <summary>Epoch the cached count was computed in; -1 means never computed.</summary>
    private int _cachedParameterEpoch = -1;

    /// <summary>
    /// Own-vector length when the count was cached. <c>Parameters</c> is a protected FIELD, so an
    /// assignment by any derived layer cannot be intercepted the way a registration call can; this
    /// is an O(1) way to notice one happened.
    /// </summary>
    private int _cachedOwnLength = -1;

    /// <summary>
    /// Incremented by every mutation that can change a parameter count, anywhere in the process.
    /// </summary>
    /// <remarks>
    /// The old gate -- "this layer's cache is valid while every descendant is shape-resolved" --
    /// has a hole a parent cannot see through. SetParameters materializes on demand, and that
    /// materialization happens in the CHILDREN: it invalidates their caches, leaves the parent's
    /// untouched, and then satisfies the resolved check, so the parent keeps serving a total taken
    /// before its children grew. That is what put TimeMoE and eight Finance models wrong again the
    /// moment the old cache came back.
    ///
    /// Fixing it per-layer would need children to notify parents and there are no parent links. A
    /// process-wide epoch sidesteps the whole question: any registration or rebind invalidates every
    /// cached total at once, and the check is a single volatile read. Coarse, but registration
    /// happens during construction and materialization, not per training step.
    /// </remarks>
    private static int s_parameterEpoch;

    internal static void BumpParameterEpoch()
    {
        System.Threading.Interlocked.Increment(ref s_parameterEpoch);
        DerivedTensorCacheGeneration.Advance();
    }

    /// <summary>
    /// Process-wide cold-path epoch for parameter storage identity changes. Model snapshots use one
    /// volatile read of this value to make their warm path O(1); registration and materialization
    /// are intentionally the only operations that invalidate it.
    /// </summary>
    internal static int ParameterSurfaceEpoch =>
        System.Threading.Volatile.Read(ref s_parameterEpoch);

    /// <inheritdoc />
    public virtual long ParameterCount
    {
        get
        {
            // Side-effect-free fast path: if a previous query already
            // walked the tree and the parameter set hasn't been mutated
            // since, return the cached count. The tree-walk below is
            // pure (GetTrainableParameters / GetSubLayers return field-
            // backed read-only lists; recursion just reads); the cache
            // is mostly an O(N) → O(1) optimization for deep DiT/UNet
            // models that query ParameterCount on every step.
            //
            // Cache validity gate: this layer's _cachedParameterCount is
            // invalidated by RegisterTrainableParameter / UnregisterTrainable
            // Parameter / RegisterSubLayer on THIS layer, but a sub-layer's
            // own OnFirstForward can lazily allocate trainable tensors via
            // its own RegisterTrainableParameter without notifying us. Until
            // every sub-layer has IsShapeResolved=true, fall through to a
            // fresh rewalk so a pre-OnFirstForward query (e.g. eager weight
            // streaming probe, Predict warm-up) doesn't pin a stale total.
            // Once every descendant is resolved, the parameter set is stable
            // and the cache is safe.
            // The cache is deliberately NOT read, and this DOES materialize. Both follow from one
            // requirement: ParameterCount and GetParameters must describe the same tensors, because
            // SetParameters pairs them by length. GetParameters materializes lazy weights on the way
            // past, so a count that either skipped materialization or answered from a cache taken
            // before it contradicted the vector actually produced -- TimeMoE reported 16,900 against
            // 26,484 real values, VAEEncoder 0 against 56,092.
            //
            // The cache cannot be repaired in place: its gate was "every descendant is
            // shape-resolved", a resolved layer can still be re-materialized at a different size,
            // and a correct cache would need children to notify parents, for which there are no
            // parent links. Recomputing is affordable because the walk only reads Length off
            // tensors already in hand.
            // Cache restored. It was removed while reads MATERIALIZED, and back then it was
            // genuinely unsafe: a cached total taken before materialization contradicted the vector
            // GetParameters then produced. That is no longer possible -- counting and reading now
            // walk the same non-materializing view, so a layer's parameter set only changes through
            // RegisterTrainableParameter / SetTrainableParameters / RegisterSubLayer, and every one
            // of those invalidates this field.
            //
            // Removing it was also the thing that made the contract sweep intolerably slow: without
            // it every ParameterCount is a fresh recursive walk, and that sweep constructs over a
            // thousand models while ComputeTopologyFingerprint asks each layer for its count.
            if (_cachedParameterCount >= 0
                && _cachedParameterEpoch == System.Threading.Volatile.Read(ref s_parameterEpoch)
                && _cachedOwnLength == Parameters.Length)
                return _cachedParameterCount;

            // A constructor-sized composite has explicitly promised that every parameter dimension
            // is known without observing data. A declared LEAF has the same proof directly in its
            // generated tensor shapes: there is no deferred child graph whose initializer could make
            // the structural total disagree with the live vector. This covers factory-bound layers
            // such as ConvolutionalLayer.WithInputDepth automatically, without a per-layer plumbing
            // override. Keep composites behind their explicit construction-sized contract; trusting
            // arbitrary unresolved child declarations was the source of the broad B1-M count>vector
            // regression.
            var declaredChildren = GetSubLayers();
            bool hasParameterChildren = declaredChildren is not null && declaredChildren.Any(child =>
                child is not null && !IsSubLayerParameterFrozen(child));
            if ((ParametersAreConstructionSized || !hasParameterChildren)
                && TryGetDeclaredParameterCount(out long constructionSizedTotal, out _))
            {
                _cachedParameterCount = constructionSizedTotal;
                _cachedParameterEpoch = System.Threading.Volatile.Read(ref s_parameterEpoch);
                _cachedOwnLength = Parameters.Length;
                return constructionSizedTotal;
            }

            // Deliberately does NOT materialize. Counting must stay side-effect-free: this property
            // is read from ComputeTopologyFingerprint and from Dispose, and allocating weights just
            // to size them threw OutOfMemoryException on a 774M-parameter model that the caller was
            // in the middle of tearing down. GetParameters and SetParameters DO materialize, and
            // both do so before they consult this count, so the value they see is still exact --
            // a declared leaf can report its construction-known structural width above, while an
            // unresolved composite reports only the live state it can prove without bringing up a
            // potentially enormous child graph.
            // Default counts three sources of trainable weights so the
            // base class behaves correctly for layers that haven't
            // overridden ParameterCount:
            //
            //  1. GetTrainableParameters() — both runtime registrations
            //     via RegisterTrainableParameter (PrototypeAlignmentLayer,
            //     ConvolutionalLayer's lazy weights, etc.) and source-
            //     generator-emitted overrides (AttentionLayer's _Wq/_Wk/
            //     _Wv/_Wo, FeedForwardLayer's _weights/_biases) flow
            //     through this method. Walking it directly avoids missing
            //     the generator-emitted parameters that aren't in the
            //     default _registeredTensors backing list.
            //  2. Sub-layers — composite layers (MLPMixerBlock,
            //     TimeMoEBlock, UNetDiscriminator, DecoderLayer, …)
            //     hold their weights inside RegisterSubLayer-d children.
            //  3. Parameters field — populated by SetParameters with a
            //     flat vector. Most layers leave this empty.
            //
            // Layers that aggregate their parameters differently (a
            // GAN reading from frozen modules, a model with shared-weight
            // tying) can still override.
            // Resolve the children's SHAPES before folding them, never their weights. Counting a
            // shape-deferred child yields zero, so a composite holding its children in an ARRAY --
            // which no [SubLayerInput] can name, since a declaration binds one field to one shape --
            // reported only what it owned outright while GetParameters chained the same children
            // into existence and returned their full length. VAEEncoder counted 30,014,492 against a
            // vector of 35,471,772 that way.
            //
            // This runs the same walk the value path runs, under the shapes-only flag, so it fixes
            // dimensions and allocates nothing: the constraint on counting is that it must not
            // allocate (it is read from Dispose and from fingerprinting, and allocating there threw
            // OutOfMemoryException on a 774M-parameter model), not that it must not learn shapes.
            // Two surfaces derived from one resolved graph cannot disagree.
            ResolveSubLayerShapesForCounting();

            long total = 0;
            var components = GetOrderedParameterComponents();
            for (int i = 0; i < components.Length; i++)
            {
                var component = components[i];
                switch (component.Kind)
                {
                    case DeclaredParameterComponentKind.Trainable:
                    case DeclaredParameterComponentKind.Buffer:
                        total += ParameterComponentScalarCount(component);
                        break;
                    case DeclaredParameterComponentKind.SubLayer:
                        if (component.Layer is not null && !IsSubLayerParameterFrozen(component.Layer))
                            total += component.Layer.ParameterCount;
                        break;
                }
            }
            _cachedParameterCount = total;
            _cachedParameterEpoch = System.Threading.Volatile.Read(ref s_parameterEpoch);
            _cachedOwnLength = Parameters.Length;
            return total;
        }
    }

    /// <summary>
    /// Gets the number of values the optimizer trains in this layer and its sub-layers: the summed
    /// <c>Length</c> of the distinct (by reference) tensors reachable through
    /// <see cref="GetTrainableParameters"/> and, recursively, <see cref="GetSubLayers"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This differs from <see cref="ParameterCount"/> in two ways. <see cref="ParameterCount"/> is the length of the
    /// <see cref="GetParameters"/> / <see cref="SetParameters"/> state vector, so it also counts buffers registered with
    /// <see cref="RegisterBuffer"/> (state that is saved and restored but never learned), and it sums each layer's
    /// listed tensors plus its sub-layers' tensors, so a tensor listed both by a layer and by one of its sub-layers is
    /// counted twice. This count excludes buffers and counts each tensor once.
    /// </para>
    /// <para>
    /// It runs the same walk the tape training step uses to collect the tensors it updates, so it equals what
    /// PyTorch reports as <c>sum(p.numel() for p in module.parameters() if p.requires_grad)</c>. Tensors that are not
    /// materialized yet (lazy layers before their first forward) have length zero and contribute nothing.
    /// </para>
    /// <para><b>For Beginners:</b> the number of weights training actually adjusts in this layer.</para>
    /// </remarks>
    public long TrainableParameterCount
    {
        get
        {
            var tensors = new List<Tensor<T>>();
            var seen = new HashSet<Tensor<T>>(global::AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
            global::AiDotNet.Training.TapeTrainingStep<T>.CollectLayerParameters(this, tensors, seen, materializedOnly: true);
            long total = 0;
            foreach (var tensor in tensors) total += tensor.Length;
            return total;
        }
    }

    /// <summary>
    /// True iff every registered sub-layer has finished its lazy-shape
    /// resolution (and thus has a stable trainable-parameter set). Used by
    /// <see cref="ParameterCount"/> to gate cache reuse: a sub-layer's
    /// OnFirstForward can lazily call its own RegisterTrainableParameter
    /// without invalidating the parent's cache, so we re-walk until every
    /// descendant is resolved.
    /// </summary>
    private bool AllSubLayersShapeResolved()
    {
        var subs = GetSubLayers();
        if (subs is null || subs.Count == 0) return true;
        for (int i = 0; i < subs.Count; i++)
        {
            var s = subs[i];
            if (s is null) continue;
            if (!s.IsShapeResolved) return false;
            // Recurse: a resolved sub-layer can still hold unresolved
            // grandchildren. LayerBase exposes the same predicate; for any
            // ILayer<T> implementation that doesn't subclass LayerBase we
            // trust IsShapeResolved alone.
            if (s is LayerBase<T> sb && !sb.AllSubLayersShapeResolved()) return false;
        }
        return true;
    }

    /// <summary>
    /// Serializes the layer's parameters to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// This method writes the layer's parameters to a binary writer, which can be used to save the layer's
    /// state to a file or other storage medium. It writes the parameter count followed by each parameter value.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves the layer's learned values to storage.
    /// 
    /// When serializing a layer:
    /// - The number of parameters is written first
    /// - Then each parameter value is written
    /// - All values are converted to doubles for consistent storage
    /// 
    /// This allows you to save a trained layer and reload it later without
    /// having to retrain it from scratch.
    /// </para>
    /// </remarks>
    public virtual void Serialize(BinaryWriter writer)
    {
        var parameters = GetParameters();
        SerializeStructure(writer);
        writer.Write(parameters.Length);
        WriteNumericValues(writer, parameters.AsSpan());
    }

    /// <summary>Writes everything of the layer's payload that comes before its parameter values.</summary>
    private void SerializeStructure(BinaryWriter writer)
    {
        // A flat value vector cannot reconstruct lazy/composite tensor shapes. Persist the
        // base-owned layout tree beside every layer payload so Deserialize can materialize the
        // exact parameter slots before distributing values. This is intentionally a new pre-1.0
        // format: one authoritative shape+value contract is safer than retaining an ambiguous
        // count-only payload that forced hundreds of layer-specific restore overrides.
        writer.Write(ParameterSerializationMagic);
        WriteParameterLayout(writer);
        WriteResolvedShape(writer);
        WriteRegisteredBuffers(writer);
    }

    void INestedLayerState.SerializeWithoutValues(BinaryWriter writer)
    {
        int count = MeasureParametersForDirectCopy();
        SerializeStructure(writer);
        writer.Write(count);
    }

    /// <summary>
    /// Reads a payload without parameter values. They are zero until the layer that owns this one restores them.
    /// </summary>
    internal void DeserializeWithoutValues(BinaryReader reader) => DeserializeState(reader, withValues: false);

    // A layer with a payload of its own, or one that notes when it is given values, needs them itself. An adapter
    // computes parts of itself from the layer it adapts when it is constructed.
    bool INestedLayerState.CanSaveWithoutValues =>
        this is not AiDotNet.LoRA.Adapters.LoRAAdapterBase<T> && s_restoredByOwner.GetOrAdd(GetType(), static type =>
            Inherits(type, nameof(GetParameters)) && Inherits(type, nameof(SetParameters), typeof(Vector<T>))
            && Inherits(type, nameof(Serialize), typeof(BinaryWriter)) && Inherits(type, nameof(Deserialize), typeof(BinaryReader))
            && Inherits(type, nameof(OnParameterValuesChanged)));

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, bool> s_restoredByOwner = new();

    private static bool Inherits(Type type, string method, params Type[] parameters) => type.GetMethod(
        method,
        System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance,
        binder: null, parameters, modifiers: null)?.DeclaringType == typeof(LayerBase<T>);

    // The walk of FillParameters and ApplyParametersFrom: a layer it reaches has its values in this layer's vector.
    bool INestedLayerState.ParameterVectorIncludes(object inner)
    {
        if (!UsesBaseGetParametersMethod() || !UsesBaseSetParametersMethod()) return false;
        foreach (var component in GetOrderedParameterComponents())
        {
            if (component.Layer is not LayerBase<T> child || IsSubLayerParameterFrozen(child)) continue;
            if (ReferenceEquals(child, inner) || ((INestedLayerState)child).ParameterVectorIncludes(inner)) return true;
        }

        return false;
    }

    bool INestedLayerState.ExtrasInclude(object inner) => ExtraStateIncludes(inner);

    /// <summary>Whether this layer's <see cref="ILayerSerializationExtras{T}"/> state holds the values of <paramref name="inner"/>.</summary>
    private protected virtual bool ExtraStateIncludes(object inner) => false;

    private static void WriteNumericValues(BinaryWriter writer, ReadOnlySpan<T> values)
    {
        if (TryWriteNumericValuesInBulk(writer, values)) return;

        // Preserve the double wire format without requiring T to implement IConvertible.
        // Bound conversion memory even when a model owns a very large parameter tensor.
        using var noGradSource = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noGradDouble = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        const int blockSize = 4096;
        for (int offset = 0; offset < values.Length; offset += blockSize)
        {
            int count = Math.Min(blockSize, values.Length - offset);
            var converted = Tensor<T>.FromVector(Vector<T>.FromSpan(values.Slice(offset, count)))
                .Cast<double>().ToArray();
            for (int i = 0; i < converted.Length; i++) writer.Write(converted[i]);
        }
    }

    /// <summary>Doubles converted per block by the bulk value readers and writers.</summary>
    private const int NumericValueBlock = 4096;

    /// <summary>
    /// Writes float or double <paramref name="values"/> in the double wire format a block at a time: widen into a
    /// pooled double block, copy its bytes, one stream write per block. The bytes are the ones the per-element
    /// <see cref="BinaryWriter.Write(double)"/> loop wrote (little-endian IEEE 754), so the format is unchanged.
    /// </summary>
    /// <returns><see langword="false"/> for any other element type or on a big-endian host, where the caller keeps
    /// its per-element path.</returns>
    /// <remarks>
    /// #1622: a CI CPU-sampling trace of one kMaX-DeepLab clone spent about 2.9 s of a 10.2 s DeepCopy in the
    /// per-element write (a vector, a tensor, a cast tensor and an array allocated per 4096 values, then one stream
    /// call per value); the matching per-element read sat inside 2.4 s of layer Deserialize. Clone, save and load all
    /// go through these methods.
    /// </remarks>
    private static bool TryWriteNumericValuesInBulk(BinaryWriter writer, ReadOnlySpan<T> values)
    {
        if (!BitConverter.IsLittleEndian || (typeof(T) != typeof(float) && typeof(T) != typeof(double))) return false;
        var block = System.Buffers.ArrayPool<T>.Shared.Rent(NumericValueBlock);
        var doubles = System.Buffers.ArrayPool<double>.Shared.Rent(NumericValueBlock);
        var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(NumericValueBlock * sizeof(double));
        try
        {
            for (int offset = 0; offset < values.Length; offset += NumericValueBlock)
            {
                int count = Math.Min(NumericValueBlock, values.Length - offset);
                values.Slice(offset, count).CopyTo(block);
                // float -> double widening and double -> double are exact, as Cast<double> was.
                if ((object)block is float[] floats)
                {
                    for (int i = 0; i < count; i++) doubles[i] = floats[i];
                    Buffer.BlockCopy(doubles, 0, bytes, 0, count * sizeof(double));
                }
                else
                {
                    Buffer.BlockCopy(block, 0, bytes, 0, count * sizeof(double));
                }

                writer.Write(bytes, 0, count * sizeof(double));
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
            System.Buffers.ArrayPool<double>.Shared.Return(doubles);
            System.Buffers.ArrayPool<T>.Shared.Return(block);
        }

        return true;
    }

    /// <summary>
    /// Fills float or double <paramref name="destination"/> from the double wire format written by
    /// <see cref="WriteNumericValues"/>, a block of bytes per stream read. Each value is the double read, narrowed for
    /// float exactly as <c>FromDouble</c> does.
    /// </summary>
    /// <returns><see langword="false"/> for any other element type or on a big-endian host, where the caller reads one
    /// value at a time.</returns>
    private static bool TryReadNumericValuesInBulk(BinaryReader reader, T[] destination)
    {
        if (!BitConverter.IsLittleEndian) return false;
        var floats = (object)destination as float[];
        var doublesOut = (object)destination as double[];
        if (floats is null && doublesOut is null) return false;

        var doubles = System.Buffers.ArrayPool<double>.Shared.Rent(NumericValueBlock);
        var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(NumericValueBlock * sizeof(double));
        try
        {
            for (int offset = 0; offset < destination.Length; offset += NumericValueBlock)
            {
                int count = Math.Min(NumericValueBlock, destination.Length - offset);
                int byteCount = count * sizeof(double);
                for (int read = 0; read < byteCount;)
                {
                    int got = reader.Read(bytes, read, byteCount - read);
                    if (got <= 0) throw new EndOfStreamException("The layer payload ended inside its parameter values.");
                    read += got;
                }

                if (doublesOut is not null)
                {
                    Buffer.BlockCopy(bytes, 0, doublesOut, offset * sizeof(double), byteCount);
                }
                else if (floats is not null)
                {
                    Buffer.BlockCopy(bytes, 0, doubles, 0, byteCount);
                    for (int i = 0; i < count; i++) floats[offset + i] = (float)doubles[i];
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
            System.Buffers.ArrayPool<double>.Shared.Return(doubles);
        }

        return true;
    }

    /// <summary>
    /// Deserializes the layer's parameters from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// This method reads the layer's parameters from a binary reader, which can be used to load the layer's
    /// state from a file or other storage medium. It reads the parameter count followed by each parameter value.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads the layer's learned values from storage.
    /// 
    /// When deserializing a layer:
    /// - The number of parameters is read first
    /// - Then each parameter value is read
    /// - All values are converted from doubles to the appropriate numeric type
    /// 
    /// This allows you to load a previously trained layer without
    /// having to retrain it from scratch.
    /// </para>
    /// </remarks>
    public virtual void Deserialize(BinaryReader reader) => DeserializeState(reader, withValues: true);

    private void DeserializeState(BinaryReader reader, bool withValues)
    {
        int magic = reader.ReadInt32();
        if (magic != ParameterSerializationMagic)
        {
            throw new InvalidDataException(
                "Unsupported layer parameter payload. AiDotNet pre-1.0 checkpoints must be " +
                "regenerated with the shape-aware layer serialization format.");
        }

        var layout = ParameterLayoutNode.Read(reader);
        ApplyParameterLayout(layout);

        // RESOLVE, THEN INITIALIZE, THEN RESTORE VALUES. The parameter layout restores the parameter
        // SLOTS but not the layer's shape, so a restored layer read back IsShapeResolved == false and
        // stayed lazy. Its first Forward therefore ran the whole first-use path -- resolve the shape,
        // allocate the weights, randomize them -- straight over the values Deserialize had just
        // installed. Measured on GRULayer: all 312 parameters came back exactly right, and the first
        // Forward replaced every one of them. That reads as "serialization lost the weights" when
        // serialization had in fact preserved them perfectly.
        //
        // Restoring the shape first makes the layer non-lazy, EnsureInitialized then allocates the
        // tensors, and SetParameters below writes into tensors that already exist. The first forward
        // finds an initialized layer and leaves it alone.
        var savedShape = ReadResolvedShape(reader);

        // A shape carrying a FREE AXIS is not a resolution. A block that declares its input as
        // [-1, hiddenSize] publishes exactly that, and resolving from it threw at its own
        // declaration -- then the batched retry below prepended a 1 and threw again on the same
        // -1, this time uncaught, so the restore died rather than deferring to the first forward.
        // Treat it as "the source had not resolved either" and leave the layer lazy.
        if (savedShape is not null)
        {
            for (int __axis = 0; __axis < savedShape.Length; __axis++)
            {
                if (savedShape[__axis] <= 0) { savedShape = null; break; }
            }
        }

        // SetParameters at the end overwrites every value of this layer's parameter vector, so while the shape is resolved
        // and the layer initialized below, an opted-in layer skips its random draw (RestoreOverwritesAllInitializedValues).
        using var restored = DeserializationHelper.InitializationOverwrittenByRestore(this);

        if (savedShape is not null && IsShapeResolved
            && (!InputShape.SequenceEqual(savedShape)
                || (IsShapePreserving && !OutputShape.SequenceEqual(savedShape))))
        {
            // A construction-sized layer can still adapt its input width at runtime. Restoring
            // [200, 9] Dense weights into a fresh layer already resolved at [30, 9] previously
            // kept the stale [30] declaration, so TryAdoptRestoredParameters correctly rejected
            // the checkpoint on first forward. The checkpoint's concrete shape is authoritative
            // at this value boundary; update the common shape metadata before adoption.
            if (IsShapePreserving)
            {
                // A shape-preserving layer publishes the same geometry on both sides. Updating
                // only InputShape leaves OutputShape at the constructor placeholder, so a
                // parameter-free layer can deserialize successfully yet remain a mixed-shape
                // execution node. Restore the invariant atomically through the normal resolution
                // path (ActivationLayer after a runtime-rank change is the minimal reproducer).
                ResolveShapes((int[])savedShape.Clone(), (int[])savedShape.Clone());
            }
            else if (!TryRebindResolvedInputShape((int[])savedShape.Clone()))
            {
                UpdateInputShape((int[])savedShape.Clone());
            }
        }
        else if (savedShape is not null && !IsShapeResolved)
        {
            ResolveFromPublishedShape(savedShape);
        }

        if (IsShapeResolved)
        {
            EnsureInitialized();
        }

        // AFTER EnsureInitialized, because the buffers are registered during initialization and
        // there is nothing to restore into before that.
        ReadRegisteredBuffers(reader);

        int count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException($"Negative parameter count {count} in a layer payload.");
        var values = new T[count];
        if (withValues && !TryReadNumericValuesInBulk(reader, values))
        {
            var doubles = new double[count];
            for (int i = 0; i < count; i++) doubles[i] = reader.ReadDouble();
            values = ConversionsHelper.FromDoubles<T>(doubles);
        }
        SetParameters(Vector<T>.FromArray(values));
        CompleteParameterRestore(layout);
        if (count > 0) OnParameterValuesChanged();
    }

    // Bumped 0xA1D07E01 -> 0xA1D07E02 when the resolved input shape joined the payload. A reader
    // that skipped the shape block would misread the parameter count as a rank, so the two formats
    // cannot be told apart by content and the magic has to separate them. Same pre-1.0 stance as the
    // previous bump: one authoritative format beats an ambiguous one that needs per-layer rescue.
    private const int ParameterSerializationMagic = unchecked((int)0xA1D07E03);

    /// <summary>Writes the layer's resolved input shape, or a marker saying it has none yet.</summary>
    /// <param name="writer">The writer receiving the shape block.</param>
    /// <remarks>
    /// A lazy layer carries its capacity in its resolved shape, not in its parameter values, so a
    /// payload without the shape restores values into a layer that is still lazy -- and the first
    /// forward re-resolves and re-randomizes straight over them.
    /// </remarks>
    private void WriteResolvedShape(BinaryWriter writer)
    {
        int[]? shape = null;
        if (IsShapeResolved)
        {
            // GetInputShape throws on layers that will not describe their input. That is not a
            // serialization failure -- the layer simply stays lazy on restore, exactly as it does
            // today -- so it is recorded as "no shape" rather than failing the whole save.
            try { shape = GetInputShape(); }
            catch (InvalidOperationException) { shape = null; }
            catch (ArgumentException) { shape = null; }
        }

        if (shape is null || shape.Length == 0)
        {
            writer.Write(0);
            return;
        }

        writer.Write(shape.Length);
        for (int i = 0; i < shape.Length; i++)
        {
            writer.Write(shape[i]);
        }
    }

    /// <summary>Writes every registered buffer, by name, with its shape and values.</summary>
    /// <param name="writer">The writer receiving the buffer block.</param>
    /// <remarks>
    /// <para>
    /// Buffers are the declared home for non-trainable persistent state -- running statistics,
    /// positional tables, Hebbian traces, spectral-normalisation vectors. They are already declared
    /// through <see cref="RegisterBuffer"/> and already enumerable through
    /// <see cref="GetRegisteredBuffers"/>, so the base can persist all of them with no per-layer
    /// code at all. Until now it persisted none of them, which is why layers hand-wrote a
    /// <c>Serialize</c> override to push the same values out themselves.
    /// </para>
    /// <para>
    /// Keyed by NAME rather than by position: registration order can differ between a trained
    /// instance and a freshly constructed one, and restoring by position would then quietly load a
    /// running mean into a positional table. A name present in the payload but absent from the
    /// instance is skipped rather than fatal, so adding a buffer does not invalidate checkpoints.
    /// </para>
    /// </remarks>
    private void WriteRegisteredBuffers(BinaryWriter writer) => WriteRegisteredBuffers(writer, inputSizedOnly: false);

    /// <summary>
    /// Writes only the input-sized buffers (<c>[FittedParameter(InputSized = true)]</c>, a graph layer's adjacency),
    /// in the block format <see cref="ReadInputSizedBuffers"/> reads back.
    /// </summary>
    /// <remarks>
    /// A network stores each layer as its parameter vector plus extras. Every other buffer is declared into that
    /// vector, but input-sized state is kept out of it by design, so without this block a network's save and its
    /// serializing clone came back with the layer's adjacency missing.
    /// </remarks>
    internal void WriteInputSizedBuffers(BinaryWriter writer) => WriteRegisteredBuffers(writer, inputSizedOnly: true);

    /// <summary>Restores the block written by <see cref="WriteInputSizedBuffers"/>.</summary>
    internal void ReadInputSizedBuffers(BinaryReader reader) => ReadRegisteredBuffers(reader);

    private void WriteRegisteredBuffers(BinaryWriter writer, bool inputSizedOnly)
    {
        var buffers = inputSizedOnly
            ? GetRegisteredBuffers()
                .Where(buffer => GetRegisteredBufferStateRole(buffer.Name) == ParameterSlotRole.InputSizedState)
                .ToList()
            : GetRegisteredBuffers();
        writer.Write(buffers.Count);

        foreach (var (name, tensor) in buffers)
        {
            writer.Write(name);

            if (tensor is null)
            {
                writer.Write(-1);
                continue;
            }

            var shape = tensor.Shape;
            writer.Write(shape.Length);
            for (int i = 0; i < shape.Length; i++) writer.Write(shape[i]);

            writer.Write(tensor.Length);
            WriteNumericValues(writer, tensor.Contiguous().AsSpan());
        }
    }

    /// <summary>Restores the buffers written by <see cref="WriteRegisteredBuffers"/>.</summary>
    /// <param name="reader">The reader positioned at the buffer block.</param>
    private void ReadRegisteredBuffers(BinaryReader reader)
    {
        int bufferCount = reader.ReadInt32();
        if (bufferCount <= 0) return;

        var live = new Dictionary<string, Tensor<T>>(StringComparer.Ordinal);
        foreach (var (name, tensor) in GetRegisteredBuffers())
        {
            if (tensor is not null) live[name] = tensor;
        }

        for (int b = 0; b < bufferCount; b++)
        {
            string name = reader.ReadString();

            int rank = reader.ReadInt32();
            if (rank < 0) continue;

            var shape = new int[rank];
            for (int i = 0; i < rank; i++) shape[i] = reader.ReadInt32();

            int length = reader.ReadInt32();
            var values = new double[length];
            for (int i = 0; i < length; i++) values[i] = reader.ReadDouble();

            // Write THROUGH the registered tensor rather than replacing it. The engine's persistent
            // tensor registry and any GPU-resident copy hold this reference; swapping the object
            // would leave those pointing at the pre-restore values.
            if (live.TryGetValue(name, out var target) && target.Length == length)
            {
                if (target.IsContiguous)
                {
                    ConversionsHelper.FromDoubles<T>(values, target.AsWritableSpan());
                    target.MarkModified();
                }
                else
                {
                    target.CopyFromArray(ConversionsHelper.FromDoubles<T>(values));
                }
                Engine.InvalidatePersistentTensor(target);
                continue;
            }

            // Nothing live under that name, or a different width. Skipping here is what made a
            // buffer that only EXISTS once the caller supplies it unrestorable: a graph layer
            // rebuilt from its construction state has no adjacency matrix yet, so the payload it
            // was handed had nowhere to land and the restored model still could not predict. Build
            // the tensor the payload describes and hand it to the generated field map, which is the
            // only thing that knows which member the name belongs to. A layer without that map, or
            // with no member under this name, keeps the old behaviour and skips.
            var restored = new Tensor<T>(shape);
            if (restored.Length != values.Length)
            {
                throw new InvalidDataException(
                    $"Registered buffer '{name}' has shape [{string.Join(", ", shape)}] ({restored.Length} elements), "
                    + $"but serialized payload contains {values.Length} elements.");
            }
            ConversionsHelper.FromDoubles<T>(values, restored.AsWritableSpan());
            restored.MarkModified();

            // The generated map registers under the member's own state role; registering here
            // instead would take RegisterBuffer's default and change what the slot means.
            TryRestoreBufferField(name, restored);
        }
    }

    /// <summary>Reads the shape block written by <see cref="WriteResolvedShape"/>.</summary>
    /// <param name="reader">The reader positioned at the shape block.</param>
    /// <returns>The saved input shape, or <see langword="null"/> when the layer was still lazy.</returns>
    private static int[]? ReadResolvedShape(BinaryReader reader)
    {
        int rank = reader.ReadInt32();
        if (rank <= 0) return null;

        var shape = new int[rank];
        for (int i = 0; i < rank; i++)
        {
            shape[i] = reader.ReadInt32();
        }
        return shape;
    }

    /// <summary>
    /// Gets all trainable parameters of the layer as a single vector.
    /// </summary>
    /// <returns>A vector containing all trainable parameters.</returns>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to provide access to all trainable
    /// parameters of the layer as a single vector. This is useful for optimization algorithms that operate
    /// on all parameters at once, or for saving and loading model weights.
    /// </para>
    /// <para><b>For Beginners:</b> This method collects all the learnable values from the layer.
    /// 
    /// The parameters:
    /// - Are the numbers that the neural network learns during training
    /// - Include weights, biases, and other learnable values
    /// - Are combined into a single long list (vector)
    /// 
    /// This is useful for:
    /// - Saving the model to disk
    /// - Loading parameters from a previously trained model
    /// - Advanced optimization techniques that need access to all parameters
    /// </para>
    /// </remarks>
    /// <remarks>
    /// <para>
    /// Concrete, and folds over EXACTLY the three things <see cref="ParameterCount"/> sums:
    /// <c>Parameters</c>, this layer's registered tensors from <c>GetTrainableParameters()</c>, and
    /// each entry of <c>GetSubLayers()</c>. Because both members walk one source in one order, they
    /// cannot describe different tensors — the disagreement is unrepresentable rather than merely
    /// untested.
    /// </para>
    /// <para>
    /// This was <c>abstract</c>, which is the root of the whole parameter-surface problem: it
    /// FORCED all 710 layers to hand-write their own walk, while <c>ParameterCount</c> stayed
    /// virtual with a registry-based default. Two independently written answers to one question,
    /// per layer, 710 times — and every model-level mismatch in CI is some layer answering them
    /// differently. PyTorch never had this exposure: <c>nn.Module.parameters()</c> is concrete and
    /// no module implements it, so a count derived from it cannot drift.
    /// </para>
    /// <para>
    /// Made virtual rather than sealed so the change is non-breaking: every existing override still
    /// wins, and they can be deleted one at a time with the layer sweep as the gate. A layer that
    /// genuinely aggregates differently — a GAN reading frozen modules, or weight tying that shares
    /// one tensor across two slots — can still override, exactly as the note on
    /// <see cref="ParameterCount"/> anticipates. The point is that doing nothing is now CORRECT,
    /// where before doing nothing was impossible.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Number of TRAINABLE scalars in a parameter tensor: the stored (non-zero) entries for a
    /// sparse tensor, the full length for a dense one.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A sparse tensor's structural zeros are not parameters. They have no gradient, no optimizer
    /// state, and no meaning to restore, so counting them would inflate every total and make
    /// <c>SetParameters</c> demand values that do not exist. This matches
    /// <c>SparseLinearLayer.ParameterCount</c> (<c>NonZeroCount + OutputFeatures</c>) and mirrors
    /// <c>torch.autograd.gradcheck</c>'s masked semantics, which walk a sparse tensor's stored
    /// entries via <c>indices()/values()</c> and never densify.
    /// </para>
    /// <para>
    /// This is where the library goes past PyTorch rather than matching it:
    /// <c>torch.nn.utils.parameters_to_vector</c> has no sparse path at all — it calls
    /// <c>view(-1)</c>, which throws on a sparse tensor — so a model holding sparse parameters
    /// cannot use the flat-vector API in PyTorch. Here the flat surface works for both layouts,
    /// and the sparse case is the CHEAPER one, since only nnz values are moved instead of a
    /// densified buffer.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Registered non-trainable persistent state, folded into the parameter surfaces so a
    /// checkpoint carries it.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Buffers are state the optimizer must never touch but a saved model cannot do without:
    /// BatchNormalization's running mean and variance, ALiBi's slope table, a reservoir's fixed
    /// weights. The optimizer set stays separate and unchanged -- it reads
    /// <c>GetTrainableParameters()</c>, which does NOT include these, so nothing here can be
    /// trained by accident. Only the serialization surface widens.
    /// </para>
    /// <para>
    /// Leaving them out is a real defect, not a tidiness issue: without running statistics in the
    /// vector, a BatchNorm model reloads with its normalization reset and quietly predicts
    /// differently after a round-trip, with nothing failing to say so.
    /// </para>
    /// <para>
    /// This is past what PyTorch offers rather than a copy of it. There, <c>parameters()</c> and
    /// <c>state_dict()</c> are separate surfaces a caller must know to choose between, and
    /// <c>parameters_to_vector</c> supports neither buffers nor sparse tensors at all. Here one flat
    /// vector covers parameters and buffers, dense and sparse, with <c>ParameterCount</c> as a
    /// checked invariant over it -- a contract <c>state_dict()</c> does not have.
    /// </para>
    /// </remarks>
    private int BufferScalarCount()
    {
        var buffers = GetRegisteredBuffers();
        if (buffers is null) return 0;
        int n = 0;
        for (int i = 0; i < buffers.Count; i++)
        {
            var b = buffers[i].Tensor;
            if (b is not null) n += TrainableScalarCount(b);
        }
        return n;
    }

    private static int TrainableScalarCount(Tensor<T> t)
        => t is SparseTensor<T> sp ? sp.NonZeroCount : t.Length;

    /// <summary>
    /// One logical trainable slot, independent of whether its authoritative values currently live
    /// in the ordinary compute tensor or an fp16-resident backing tensor.
    /// </summary>
    internal readonly struct TrainableParameterValueSlot
    {
        [AiDotNet.Attributes.FittedParameter]
        private readonly Tensor<T>? _tensor;
        private readonly Tensor<Half>? _lowPrecisionTensor;

        internal TrainableParameterValueSlot(
            Tensor<T>? tensor,
            Tensor<Half>? lowPrecisionTensor)
        {
            _tensor = tensor;
            _lowPrecisionTensor = lowPrecisionTensor;
        }

        /// <summary>The tensor that holds the values, by which slots that share one are recognized.</summary>
        internal object? Storage => (object?)_lowPrecisionTensor ?? _tensor;

        internal int ScalarCount => _lowPrecisionTensor?.Length
            ?? (_tensor is null ? 0 : TrainableScalarCount(_tensor));

        internal T ReadScalar(int index)
        {
            if (_lowPrecisionTensor is not null)
            {
                return MathHelper.GetNumericOperations<T>().FromDouble(
                    (double)(float)_lowPrecisionTensor.GetFlat(index));
            }

            if (_tensor is null)
                throw new InvalidOperationException("A parameter value slot has no active storage.");
            return ReadTrainableScalar(_tensor, index);
        }

        internal void WriteScalar(int index, T value)
        {
            if (_lowPrecisionTensor is not null)
            {
                _lowPrecisionTensor.SetFlat(
                    index,
                    (Half)AiDotNet.MixedPrecision.BitConverterHelper.Fp16RoundTrip((float)MathHelper.GetNumericOperations<T>().ToDouble(value)));
                return;
            }

            if (_tensor is null)
                throw new InvalidOperationException("A parameter value slot has no active storage.");
            WriteTrainableScalar(_tensor, index, value);
        }

        internal Tensor<T> Snapshot()
        {
            if (_lowPrecisionTensor is null)
            {
                return _tensor
                    ?? throw new InvalidOperationException("A parameter value slot has no active storage.");
            }

            int[] shape = new int[_lowPrecisionTensor.Rank];
            for (int i = 0; i < shape.Length; i++) shape[i] = _lowPrecisionTensor.Shape[i];
            var snapshot = new Tensor<T>(shape);
            MathHelper.GetNumericOperations<T>().FromHalfSpan(
                _lowPrecisionTensor.AsSpan(), snapshot.AsWritableSpan());
            return snapshot;
        }

        /// <summary>
        /// Writes every scalar of this slot, in <see cref="ReadScalar"/> order, into the start of
        /// <paramref name="destination"/>.
        /// </summary>
        internal void CopyTo(Span<T> destination)
        {
            if (_lowPrecisionTensor is not null)
            {
                MathHelper.GetNumericOperations<T>().FromHalfSpan(
                    _lowPrecisionTensor.AsSpan(), destination.Slice(0, _lowPrecisionTensor.Length));
                return;
            }

            if (_tensor is null)
                throw new InvalidOperationException("A parameter value slot has no active storage.");
            if (_tensor is SparseTensor<T> sparse)
            {
                sparse.DataVector.AsSpan().Slice(0, sparse.NonZeroCount).CopyTo(destination);
                return;
            }

            (_tensor.IsContiguous ? _tensor : _tensor.Contiguous()).AsSpan().CopyTo(destination);
        }

        /// <summary>
        /// Writes <paramref name="source"/> (exactly <see cref="ScalarCount"/> values, in
        /// <see cref="ReadScalar"/> order) into this slot's storage and marks the storage written.
        /// </summary>
        internal void CopyFrom(ReadOnlySpan<T> source)
        {
            if (source.Length != ScalarCount)
            {
                throw new ArgumentException(
                    $"Source span has {source.Length} values but the parameter slot requires {ScalarCount}.",
                    nameof(source));
            }

            if (_lowPrecisionTensor is not null)
            {
                var destination = _lowPrecisionTensor.AsWritableSpan();
                MathHelper.GetNumericOperations<T>().ToHalfSpan(source, destination);
                RoundLegacyHalfSpan(destination);
                _lowPrecisionTensor.IncrementVersion();
                return;
            }

            if (_tensor is null)
                throw new InvalidOperationException("A parameter value slot has no active storage.");
            if (_tensor is SparseTensor<T> sparse)
                source.CopyTo(sparse.DataVector.AsWritableSpan());
            else if (_tensor.IsContiguous)
                source.CopyTo(_tensor.AsWritableSpan());
            else
                AiDotNet.Training.TensorCheckpoint<T>.CopyValues(new Tensor<T>(source.ToArray(), _tensor._shape), _tensor);
            _tensor.IncrementVersion();
        }

        internal void CopyFrom(Tensor<T> source)
        {
            if (source is null) throw new ArgumentNullException(nameof(source));
            if (source.Length != ScalarCount)
            {
                throw new ArgumentException(
                    $"Source tensor has {source.Length} values but the parameter slot requires {ScalarCount}.",
                    nameof(source));
            }

            // Span and data-vector writes do not bump a tensor's version, and the engine's derived caches (packed
            // GEMM weights, resident device copies) and compiled plans compare versions: without the bump a clone
            // or checkpoint load kept computing with whatever weights were packed before it.
            if (_lowPrecisionTensor is not null)
            {
                var destination = _lowPrecisionTensor.AsWritableSpan();
                MathHelper.GetNumericOperations<T>().ToHalfSpan(source.AsSpan(), destination);
                RoundLegacyHalfSpan(destination);
                _lowPrecisionTensor.IncrementVersion();
                return;
            }

            if (_tensor is null)
                throw new InvalidOperationException("A parameter value slot has no active storage.");
            if (_tensor is SparseTensor<T> sparse)
            {
                // Logical (row-major) order, as GetFlat read it, then one bulk copy into the stored values.
                source.Contiguous().AsSpan().Slice(0, sparse.NonZeroCount)
                    .CopyTo(sparse.DataVector.AsWritableSpan());
                sparse.IncrementVersion();
                return;
            }
            // A chunk stream fed back into the model it came from hands each slot its own tensor. The values
            // are already in place, so copying would only page the weight in and dirty it -- for a streamed
            // foundation model that is a full read + write of every weight on disk for no change.
            if (!ReferenceEquals(source, _tensor))
                AiDotNet.Training.TensorCheckpoint<T>.CopyValues(source, _tensor);
            // Writes through the slot must invalidate version-keyed caches, as the sparse and half paths above do.
            _tensor.IncrementVersion();
        }
    }

    private static TrainableParameterValueSlot ValueSlot(
        DeclaredParameterComponent component)
        => new(component.Tensor, component.LowPrecisionTensor);

    private static int ParameterComponentScalarCount(
        DeclaredParameterComponent component)
        => component.LowPrecisionTensor?.Length
            ?? (component.Tensor is null ? 0 : TrainableScalarCount(component.Tensor));

    /// <summary>
    /// Returns this layer's own trainable slots in generated manifest order. Child layers are
    /// intentionally excluded because graph owners already enumerate each reflected layer once.
    /// </summary>
    internal IReadOnlyList<TrainableParameterValueSlot> GetOwnTrainableParameterValueSlots()
    {
        var components = GetOrderedParameterComponents();
        var slots = new List<TrainableParameterValueSlot>();
        for (int i = 0; i < components.Length; i++)
        {
            if (components[i].Kind == DeclaredParameterComponentKind.Trainable)
                slots.Add(ValueSlot(components[i]));
        }
        return slots;
    }

    /// <summary>
    /// The WRITABLE counterpart to <see cref="GetOwnParameterStateChunks"/>: one slot per component
    /// that method yields a chunk for, in the same order, so a state chunk stream can be restored
    /// through the slot API.
    /// </summary>
    /// <remarks>
    /// Needed because the two public surfaces are deliberately different widths — the flat
    /// GetParameters/SetParameters pair is the trainable-only optimizer view, while the chunk pair
    /// carries the complete persistent state including buffers (see IParameterChunkSource). Restoring
    /// chunks through the TRAINABLE slot list silently dropped every buffer and, when the widths
    /// disagreed, threw "Expected 88860 parameters, got 95116" on a clone. Going through slots rather
    /// than writing ParameterChunk.Tensor directly is what keeps fp16-resident and sparse components
    /// correct: for those, the chunk carries a transient snapshot, so writing it would update nothing.
    /// </remarks>
    internal IReadOnlyList<ParameterStateWriteTarget> GetOwnParameterStateWriteTargets()
    {
        // Same materialization the chunk reader performs, so the two surfaces see one graph.
        if (_pendingParameterRestore is not null)
            EnsureParametersMaterialized();
        else
            EnsureOwnParametersMaterialized();

        var components = GetOrderedParameterComponents();
        var targets = new List<ParameterStateWriteTarget>();
        for (int i = 0; i < components.Length; i++)
        {
            var component = components[i];

            // Mirrors EnumerateParameterStateChunks' component switch, branch for branch.
            if (component.Kind is DeclaredParameterComponentKind.Trainable
                or DeclaredParameterComponentKind.Buffer)
            {
                if (ParameterComponentScalarCount(component) == 0) continue;
                targets.Add(new ParameterStateWriteTarget(ValueSlot(component)));
            }
        }
        return targets;
    }

    /// <summary>
    /// The weights and registered buffers this layer itself holds, or its legacy flat vector when it registers nothing.
    /// </summary>
    internal IReadOnlyList<ParameterStateWriteTarget> GetOwnTrainedState()
    {
        var targets = GetOwnParameterStateWriteTargets();
        return targets.Count == 0 && Parameters.Length > 0
            ? new[] { new ParameterStateWriteTarget(this) }
            : targets;
    }

    /// <summary>
    /// A copy of the registered buffers whose size follows the input, such as a carried recurrent state. They are not
    /// part of <see cref="GetOwnTrainedState"/>, because a later forward may replace them by ones of another size.
    /// </summary>
    internal IReadOnlyList<(string Name, int[] Shape, T[] Values)> CopyInputSizedBuffers()
    {
        var copies = new List<(string Name, int[] Shape, T[] Values)>();
        foreach (var (name, tensor) in GetRegisteredBuffers())
        {
            if (tensor is null || GetRegisteredBufferStateRole(name) != ParameterSlotRole.InputSizedState) continue;
            var slot = new TrainableParameterValueSlot(tensor, null);
            var values = new T[slot.ScalarCount];
            slot.CopyTo(values);
            copies.Add((name, tensor.Shape.ToArray(), values));
        }

        return copies;
    }

    /// <summary>Puts back what <see cref="CopyInputSizedBuffers"/> returned.</summary>
    internal void RestoreInputSizedBuffers(IReadOnlyList<(string Name, int[] Shape, T[] Values)> copies)
    {
        if (copies.Count == 0) return;
        var live = GetRegisteredBuffers().ToDictionary(buffer => buffer.Name, buffer => buffer.Tensor, StringComparer.Ordinal);
        foreach (var (name, shape, values) in copies)
        {
            if (live.TryGetValue(name, out var tensor) && tensor is not null && tensor.Shape.ToArray().SequenceEqual(shape))
            {
                var slot = new TrainableParameterValueSlot(tensor, null);
                if (slot.ScalarCount == values.Length)
                {
                    slot.CopyFrom((ReadOnlySpan<T>)values);
                    AiDotNetEngine.Current.InvalidatePersistentTensor(tensor);
                    continue;
                }
            }

            TryRestoreBufferField(name, new Tensor<T>((T[])values.Clone(), shape));
        }
    }

    /// <summary>
    /// The layers inside this one, frozen ones included: a frozen layer's running statistics can still change.
    /// </summary>
    internal IReadOnlyList<ILayer<T>> GetTrainedStateSubLayers()
    {
        var layers = new List<ILayer<T>>();
        foreach (var component in GetOrderedParameterComponents())
        {
            if (component.Layer is { } layer) layers.Add(layer);
        }

        foreach (var layer in GetSubLayers())
        {
            if (layer is not null) layers.Add(layer);
        }

        return layers;
    }

    /// <summary>
    /// One writable destination on the state-chunk surface: either a component's value slot or a
    /// layer's legacy flat <see cref="Parameters"/> vector, which has no slot of its own.
    /// </summary>
    internal readonly struct ParameterStateWriteTarget
    {
        private readonly TrainableParameterValueSlot _slot;
        private readonly LayerBase<T>? _legacyOwner;

        internal ParameterStateWriteTarget(TrainableParameterValueSlot slot)
        {
            _slot = slot;
            _legacyOwner = null;
            ScalarCount = slot.ScalarCount;
        }

        internal ParameterStateWriteTarget(LayerBase<T> legacyOwner)
        {
            _slot = default;
            _legacyOwner = legacyOwner;
            ScalarCount = legacyOwner.Parameters.Length;
        }

        internal long ScalarCount { get; }

        /// <summary>The tensor that holds the values, or null for the legacy flat vector.</summary>
        internal object? Storage => _legacyOwner is null ? _slot.Storage : null;

        /// <summary>Copies the values into <paramref name="destination"/>.</summary>
        internal void CopyTo(Span<T> destination)
        {
            if (_legacyOwner is { } owner) owner.Parameters.AsSpan().CopyTo(destination);
            else _slot.CopyTo(destination);
        }

        /// <summary>Writes the values in place and drops the engine's copies of them.</summary>
        internal void CopyFrom(ReadOnlySpan<T> source)
        {
            if (_legacyOwner is { } owner)
            {
                source.CopyTo(owner.Parameters.AsWritableSpan());
                return;
            }

            _slot.CopyFrom(source);
            if (_slot.Storage is Tensor<T> tensor) AiDotNetEngine.Current.InvalidatePersistentTensor(tensor);
        }

        /// <summary>Reads this destination, matching the chunk reader's payload for the component.</summary>
        internal Tensor<T> Snapshot()
        {
            var owner = _legacyOwner;
            if (owner is null) return _slot.Snapshot();
            return new Tensor<T>(new[] { owner.Parameters.Length }, owner.Parameters);
        }

        /// <summary>Writes this destination in place.</summary>
        internal void CopyFrom(Tensor<T> source)
        {
            if (source is null) throw new ArgumentNullException(nameof(source));

            var owner = _legacyOwner;
            if (owner is null)
            {
                // Through the slot, never the chunk tensor: fp16-resident and sparse components hand
                // out a transient snapshot, so writing that would update nothing.
                _slot.CopyFrom(source);
                return;
            }

            if (source.Length != owner.Parameters.Length)
            {
                throw new ArgumentException(
                    $"Source tensor has {source.Length} values but the legacy parameter surface " +
                    $"requires {owner.Parameters.Length}.", nameof(source));
            }

            source.AsSpan().CopyTo(owner.Parameters.AsWritableSpan());
        }
    }

    /// <summary>
    /// Every slot the flat parameter vector carries: trainable tensors and persistent buffers, in
    /// the order <see cref="GetParameters"/> lays them out.
    /// </summary>
    /// <remarks>
    /// The trainable-only sibling supports gradients and copy-on-write. This state view also includes
    /// buffers because a checkpoint that drops running state cannot reproduce the original model.
    /// Legacy storage is carried by <see cref="Parameters"/> itself and therefore has no component slot.
    /// </remarks>
    internal IReadOnlyList<TrainableParameterValueSlot> GetOwnParameterStateValueSlots()
    {
        var components = GetOrderedParameterComponents();
        var slots = new List<TrainableParameterValueSlot>();
        for (int i = 0; i < components.Length; i++)
        {
            if (components[i].Kind is DeclaredParameterComponentKind.Trainable
                or DeclaredParameterComponentKind.Buffer)
            {
                slots.Add(ValueSlot(components[i]));
            }
        }
        return slots;
    }

    /// <summary>
    /// Produces the authoritative value tensors used by copy-on-write validation. Ordinary slots
    /// return their existing tensor; resident fp16 slots return a transient full-precision snapshot.
    /// </summary>
    internal IReadOnlyList<Tensor<T>> GetOwnTrainableParameterValueTensors()
    {
        var slots = GetOwnTrainableParameterValueSlots();
        var tensors = new List<Tensor<T>>(slots.Count);
        for (int i = 0; i < slots.Count; i++) tensors.Add(slots[i].Snapshot());
        return tensors;
    }

    /// <summary>Reads the i-th trainable scalar, honouring sparse payload layout.</summary>
    /// <remarks>
    /// Sparse reads go through <c>DataVector</c>, never the <c>Values</c> property: that property
    /// is <c>DataVector.ToArray()</c> and allocates a fresh copy on EVERY access, so writing
    /// through it silently updates a throwaway array. The same copy-versus-view trap already cost
    /// this repo a false gradient-check failure.
    /// </remarks>
    private static T ReadTrainableScalar(Tensor<T> t, int i)
        => t is SparseTensor<T> sp ? sp.DataVector[i] : t.GetFlat(i);

    /// <summary>Writes the i-th trainable scalar, honouring sparse payload layout.</summary>
    private static void WriteTrainableScalar(Tensor<T> t, int i, T value)
    {
        if (t is SparseTensor<T> sp) sp.DataVector[i] = value;
        else t.SetFlat(i, value);
    }

    /// <summary>
    /// Writes the SHAPE of every slot this layer's parameter vector is folded from, in the same
    /// order <see cref="GetParameters"/> emits values.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The flat vector alone is not enough to restore a layer, because it cannot say how many
    /// tensors it came from or what shape they had. Restore was left inferring that, and the
    /// inference is not always possible: EmbeddingLayer's input projection exists only when the
    /// data turned out to be continuous rather than token indices, so a freshly constructed clone
    /// has no way to know whether the checkpoint contains one tensor or two. It used to divide the
    /// leftover length by the embedding width and hope.
    /// </para>
    /// <para>
    /// Recording the shapes removes the guessing for every layer at once: restore allocates exactly
    /// what was saved and then fills it. Format grammar, per layer:
    /// <c>[ownLength][tensorCount][shape...][bufferCount][(name, shape)...][subCount][layer...]</c>,
    /// where <c>shape</c> is <c>[rank][dim...]</c>.
    /// </para>
    /// </remarks>
    internal void WriteParameterLayout(System.IO.BinaryWriter writer)
    {
        // Records what EXISTS, and deliberately does not materialize to find more. The serializer
        // calls GetParameters() first and that read is lazy, so materializing here would describe
        // more tensors than the value vector actually carries and the two would not line up. An
        // unmaterialized layer writes an empty layout beside an empty vector, which is consistent
        // and is what PyTorch saves for a lazy module that has never run a forward.
        writer.Write(Parameters.Length);
        WriteResolvedInputShape(writer);   // per node: the reader expects a shape here for EVERY node

        var components = GetOrderedParameterComponents();
        int trainableCount = 0;
        for (int i = 0; i < components.Length; i++)
            if (components[i].Kind == DeclaredParameterComponentKind.Trainable)
                trainableCount++;
        writer.Write(trainableCount);
        for (int i = 0; i < components.Length; i++)
            if (components[i].Kind == DeclaredParameterComponentKind.Trainable)
                WriteShape(writer, components[i]);

        var buffers = GetRegisteredBuffers();
        writer.Write(buffers?.Count ?? 0);
        if (buffers is not null)
            foreach (var (name, tensor) in buffers)
            {
                writer.Write(name ?? string.Empty);
                WriteShape(writer, tensor);
            }

        var subs = GetSubLayers();
        writer.Write(subs?.Count ?? 0);
        if (subs is not null)
            foreach (var sub in subs)
            {
                if (sub is LayerBase<T> lb) lb.WriteParameterLayout(writer);
                else WriteEmptyLayout(writer);   // keeps the stream aligned for non-LayerBase children
            }
    }

    private static void WriteShape(System.IO.BinaryWriter writer, Tensor<T>? tensor)
    {
        if (tensor is null) { writer.Write(0); return; }
        var shape = tensor.Shape;
        writer.Write(shape.Length);
        for (int i = 0; i < shape.Length; i++) writer.Write(shape[i]);
    }

    private static void WriteShape(
        System.IO.BinaryWriter writer,
        DeclaredParameterComponent component)
    {
        if (component.LowPrecisionTensor is not null)
        {
            var shape = component.LowPrecisionTensor.Shape;
            writer.Write(shape.Length);
            for (int i = 0; i < shape.Length; i++) writer.Write(shape[i]);
            return;
        }
        WriteShape(writer, component.Tensor);
    }

    /// <summary>Writes this node's resolved input shape, or a zero rank when it has none yet.</summary>
    /// <remarks>
    /// ParameterLayoutNode.Read expects this immediately after OwnLength for EVERY node, so a
    /// nested lazy layer carries its own shape. Writing it only once at the root left the reader
    /// consuming trainableCount as a rank and everything after it as garbage.
    /// </remarks>
    private void WriteResolvedInputShape(System.IO.BinaryWriter writer)
    {
        var shape = InputShape;
        if (!IsShapeResolved || shape is null || shape.Length == 0 || ShapeContainsSentinel(shape))
        {
            writer.Write(0);
            return;
        }

        writer.Write(shape.Length);
        for (int i = 0; i < shape.Length; i++) writer.Write(shape[i]);
    }

    private static void WriteEmptyLayout(System.IO.BinaryWriter writer)
    {
        writer.Write(0); writer.Write(0); writer.Write(0); writer.Write(0); writer.Write(0);
    }

    /// <summary>
    /// Gives the saved shapes in the arrangement this layer uses now, before any slots or child layers are rebound. A layer
    /// that used to store a tensor differently translates its shape here and its values in
    /// <see cref="ConvertRestoredValues"/>; shapes it can't use are rejected.
    /// </summary>
    internal virtual ParameterLayoutNode TranslateParameterLayout(ParameterLayoutNode layout) => layout;

    /// <summary>
    /// Rearranges values that <see cref="SetParameters"/> just restored in the order of an earlier arrangement. Runs once per
    /// restored file, with the layout as it was saved.
    /// </summary>
    private protected virtual void ConvertRestoredValues(ParameterLayoutNode saved)
    {
    }

    /// <summary>
    /// Ends a restore that began with <see cref="ApplyParameterLayout"/>, once the values are in place: this layer and its
    /// children convert what an earlier version stored in another arrangement.
    /// </summary>
    internal void CompleteParameterRestore(ParameterLayoutNode saved)
    {
        ConvertRestoredValues(saved);
        if (saved.Children.Length == 0) return;
        var children = GetSubLayers();
        for (int i = 0; children is not null && i < saved.Children.Length && i < children.Count; i++)
        {
            if (children[i] is LayerBase<T> child) child.CompleteParameterRestore(saved.Children[i]);
        }
    }

    /// <summary>
    /// Materializes this layer so its parameter slots match the shapes recorded by
    /// <see cref="WriteParameterLayout"/>, then leaves the values to <see cref="SetParameters"/>.
    /// </summary>
    /// <remarks>
    /// Only slots that actually differ are rebound, so a layer already at the right shape keeps
    /// its existing tensors and their reference identity -- which the gradient tape, the streaming
    /// pool and <c>SetTrainableParameters</c> all key on.
    /// </remarks>
    internal void ApplyParameterLayout(ParameterLayoutNode layout)
    {
        layout = TranslateParameterLayout(layout);
        EnsureMaterializedForParameterSurface();

        // A restore is a VALUE boundary, so it needs storage, not merely a known shape.
        // ResolveShapesOnly deliberately produces the in-between state -- it runs OnFirstForward
        // to fix the shapes and then, by design, does NOT call EnsureInitialized so RNG draws are
        // deferred to the first real forward. That leaves IsShapeResolved true with no allocated
        // or registered tensors: ParameterReadiness.ShapeResolvedUnmaterialized.
        //
        // Every restore path here predates that state and reads IsShapeResolved as a proxy for
        // "parameters exist". Ask the readiness gateway instead, and force materialization before
        // rebinding. Deciding it here rather than at each rebind site is what stops the same
        // divergence reappearing at the next value boundary.
        if (OwnParameterReadiness == ParameterReadiness.ShapeResolvedUnmaterialized)
            EnsureInitializationSerialized();

        if (Parameters.Length != layout.OwnLength) Parameters = new Vector<T>(layout.OwnLength);

        var shapes = layout.TensorShapes;
        var current = GetTrainableParameters();
        if (shapes.Length > 0 && NeedsRebind(current, shapes))
        {
            var rebuilt = new Tensor<T>[shapes.Length];
            for (int i = 0; i < shapes.Length; i++)
            {
                var existing = current is not null && i < current.Count ? current[i] : null;
                rebuilt[i] = existing is not null && ShapeMatches(existing, shapes[i])
                    ? existing
                    : new Tensor<T>(shapes[i]);
            }
            // Rebind through the generated setter even when a lazy layer's runtime registry is
            // still empty. The generated implementation assigns the parameter FIELDS and rebuilds
            // their registry atomically; the base implementation performs the equivalent declared-
            // shape adoption for registry-owned layers. Skipping this when the counts differed left
            // the checkpoint layout in detached temporary tensors, so the subsequent flat restore
            // still saw zero live parameters and parked a payload that could never be replayed.
            SetTrainableParameters(rebuilt);
        }

        foreach (var entry in layout.Buffers)
        {
            var buffers = GetRegisteredBuffers();
            Tensor<T>? existing = null;
            if (buffers is not null)
                foreach (var (n, t) in buffers)
                    if (string.Equals(n, entry.Name, StringComparison.Ordinal)) { existing = t; break; }
            if (existing is not null && ShapeMatches(existing, entry.Shape)) continue;

            // Through the generated field map first. A bare RegisterBuffer takes the DEFAULT state
            // role, so allocating a slot here re-registered an input-sized buffer as an ordinary
            // counted one -- the clone then expected a wider vector than the original produced.
            // The map also writes the member, which a registration alone never does.
            var allocated = new Tensor<T>(entry.Shape);
            if (!TryRestoreBufferField(entry.Name, allocated))
                RegisterBuffer(allocated, entry.Name);
        }

        var subs = GetSubLayers();
        for (int i = 0; i < layout.Children.Length; i++)
        {
            if (subs is not null && i < subs.Count && subs[i] is LayerBase<T> lb)
                lb.ApplyParameterLayout(layout.Children[i]);
        }
    }

    private static bool NeedsRebind(IReadOnlyList<Tensor<T>>? current, int[][] shapes)
    {
        if (current is null || current.Count != shapes.Length) return true;
        for (int i = 0; i < shapes.Length; i++)
            if (!ShapeMatches(current[i], shapes[i])) return true;
        return false;
    }

    private static bool ShapeMatches(Tensor<T>? tensor, int[] shape)
    {
        if (tensor is null) return shape.Length == 0;
        var actual = tensor.Shape;
        if (actual.Length != shape.Length) return false;
        for (int i = 0; i < shape.Length; i++)
            if (actual[i] != shape[i]) return false;
        return true;
    }

    /// <inheritdoc />
    public virtual Vector<T> GetParameters()
    {
        // Reading a value vector is an explicit materialization boundary. ParameterCount itself
        // remains allocation-free; constructor-sized declarations above let it predict only the
        // geometry this read is contractually guaranteed to materialize.
        EnsureParametersMaterialized();

        // One allocation, filled in a single pass. The obvious recursive form -- build a List and,
        // for each child, append the Vector its own GetParameters() returned -- re-copies every
        // scalar once per level of nesting and allocates a whole vector per child on the way. For
        // a deep model that is O(scalars x depth) with an allocation per node, and it is why the
        // contract sweep, which reads the full vector of every model in the library, stopped
        // finishing. Sizing from ParameterCount up front and having each layer write into its own
        // slice makes it one pass and one buffer.
        // Sized by the FOLD ITSELF, in a counting pass over the same code path that fills it --
        // never by ParameterCount. ParameterCount is virtual and cached, so any disagreement
        // between it and the walk became an index-out-of-range the moment the walk wrote one
        // scalar past the buffer: TimeGrad, MGTSD and FactorVAE all threw out of Serialize. Two
        // passes over the same walk cannot disagree with each other, so the vector is always
        // exactly as long as its contents. A count that disagrees is still a real defect -- it is
        // just one the contract test reports instead of one that takes serialization down.
        int total = FillParameters(null, 0);
        var result = new Vector<T>(total);
        FillParameters(result, 0);
        return result;
    }

    /// <summary>
    /// Gets the exact length <see cref="GetParameters"/> would emit without allocating its flat
    /// vector. Used by the network-level restore manifest so validation remains proportional to the
    /// number of layers rather than allocating a second model-sized checkpoint.
    /// </summary>
    internal int ParameterVectorLength => FillParameters(null, 0);

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, bool> s_usesBaseGetParameters = new();

    internal bool UsesBaseGetParametersMethod()
    {
        return s_usesBaseGetParameters.GetOrAdd(GetType(), static runtimeType =>
        {
            var method = runtimeType.GetMethod(
                nameof(GetParameters),
                System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance,
                binder: null,
                types: Type.EmptyTypes,
                modifiers: null);
            return method?.DeclaringType == typeof(LayerBase<T>);
        });
    }

    internal int MeasureParametersForDirectCopy()
    {
        EnsureParametersMaterialized();
        return FillParameters(null, 0);
    }

    internal int CopyParametersInto(Vector<T> dest, int offset)
    {
        return FillParameters(dest, offset);
    }

    /// <summary>
    /// Appends this layer's slice of the flat parameter vector as segments, in exactly the order
    /// <see cref="FillParameters"/> writes them: own trainable tensors and buffers, then sublayers recursively,
    /// frozen sublayers skipped. <c>Tensor</c> is null where the values are not backed by a <c>Tensor&lt;T&gt;</c>
    /// (a low-precision buffer or a sublayer that is not a <see cref="LayerBase{T}"/>). Lets callers that address
    /// weights by tensor (such as a checkpoint importer) place values without re-deriving the layout.
    /// </summary>
    internal void AppendFlatParameterLayout(List<(Tensor<T>? Tensor, int Length, bool IsBuffer)> segments)
    {
        var components = GetOrderedParameterComponents();
        for (int i = 0; i < components.Length; i++)
        {
            var component = components[i];
            if (component.Kind is DeclaredParameterComponentKind.Trainable
                or DeclaredParameterComponentKind.Buffer)
            {
                segments.Add((component.LowPrecisionTensor is null ? component.Tensor : null,
                    ParameterComponentScalarCount(component),
                    component.Kind == DeclaredParameterComponentKind.Buffer));
                continue;
            }

            var sub = component.Layer;
            if (sub is null || IsSubLayerParameterFrozen(sub)) continue;
            if (sub is LayerBase<T> layerBase)
                layerBase.AppendFlatParameterLayout(segments);
            else
                segments.Add((null, sub.GetParameters().Length, false));
        }
    }

    /// <summary>
    /// The axis of <paramref name="parameter"/>, one of this layer's own weight tensors, that indexes the layer's
    /// output channels: what per-channel quantization gives one scale each. The default follows the library's dense
    /// convention, <c>[in, out]</c> for a rank-2 weight (axis 1) and <c>[outC, inC, ...]</c> for a kernel (axis 0).
    /// Layers that store weights another way (<c>[out, in]</c> linear and recurrent weights, transposed-convolution
    /// kernels <c>[inC, outC, ...]</c>) override it. Returns -1 for tensors without an output-channel axis.
    /// </summary>
    internal virtual int OutputChannelAxis(Tensor<T> parameter)
        => parameter.Shape.Length switch
        {
            < 2 => -1,
            2 => 1,
            _ => 0,
        };

    /// <summary>
    /// <see cref="AppendFlatParameterLayout"/> with each segment's output-channel axis as its owning layer declares
    /// it (<see cref="OutputChannelAxis"/>); -1 where the segment has no tensor or no such axis.
    /// </summary>
    internal void AppendFlatParameterChannelLayout(List<(Tensor<T>? Tensor, int Length, int ChannelAxis)> segments)
    {
        var components = GetOrderedParameterComponents();
        for (int i = 0; i < components.Length; i++)
        {
            var component = components[i];
            if (component.Kind is DeclaredParameterComponentKind.Trainable
                or DeclaredParameterComponentKind.Buffer)
            {
                var tensor = component.LowPrecisionTensor is null ? component.Tensor : null;
                int axis = tensor is not null && component.Kind == DeclaredParameterComponentKind.Trainable
                    ? OutputChannelAxis(tensor)
                    : -1;
                segments.Add((tensor, ParameterComponentScalarCount(component), axis));
                continue;
            }

            var sub = component.Layer;
            if (sub is null || IsSubLayerParameterFrozen(sub)) continue;
            if (sub is LayerBase<T> layerBase)
                layerBase.AppendFlatParameterChannelLayout(segments);
            else
                segments.Add((null, sub.GetParameters().Length, -1));
        }
    }

    /// <summary>
    /// Enumerates live persistent parameter/buffer storage identities and mutation versions without
    /// producing parameter values, projected sparse payloads, or fp16 conversion snapshots.
    /// </summary>
    /// <remarks>
    /// Policy ownership checks use this declaration walk rather than the checkpoint value stream.
    /// Registered running statistics are included because they affect inference; scratch state is not
    /// declared as persistent storage. Opaque non-LayerBase children expose no reliable storage
    /// identity and retain their explicit owner-update contract. Repeated aliases may be enumerated;
    /// callers compare by reference identity, not declaration order.
    /// </remarks>
    internal IEnumerable<(object Storage, int Version)> GetParameterStorageVersions()
    {
        EnsureParametersMaterialized();
        foreach (var component in GetOrderedParameterComponents())
        {
            if (component.Kind is DeclaredParameterComponentKind.Trainable or DeclaredParameterComponentKind.Buffer)
            {
                if (component.LowPrecisionTensor is { } half)
                    yield return (half, half.Version);
                else if (component.Tensor is { } tensor)
                    yield return (tensor, tensor.Version);
            }
            else if (component.Layer is LayerBase<T> child)
            {
                foreach (var storage in child.GetParameterStorageVersions())
                    yield return storage;
            }
        }
    }

    /// <summary>
    /// Enumerates the exact state walk used by <see cref="GetParameters"/>, preserving trainable
    /// tensors, persistent buffers, sparse payloads, legacy flat storage, and child-layer order.
    /// </summary>
    internal IEnumerable<ParameterChunk<T>> GetParameterStateChunks(string stablePrefix)
    {
        // Chunks carry values, not merely schema. Match GetParameters' explicit value boundary so
        // both surfaces project the same materialized manifest.
        EnsureParametersMaterialized();

        foreach (var chunk in EnumerateParameterStateChunks(stablePrefix, includeChildren: true))
            yield return chunk;
    }

    /// <inheritdoc />
    IEnumerable<ParameterChunk<T>> IParameterChunkSource<T>.GetParameterStateChunks()
    {
        // The registry supplies the owning component prefix. Expose this layer's manifest IDs
        // relative to that prefix so nesting does not produce paths such as "component/$/...".
        foreach (var chunk in GetParameterStateChunks("$"))
        {
            string stableId = chunk.StableId.StartsWith("$/", StringComparison.Ordinal)
                ? chunk.StableId.Substring(2)
                : chunk.StableId;
            yield return new ParameterChunk<T>(stableId, chunk.Role, chunk.Tensor, chunk.SourceTensor);
        }
    }

    /// <summary>
    /// Enumerates only state owned directly by this layer. The reflection-based predictor manifest
    /// visits every layer object exactly once, so recursing here would duplicate child tensors. More
    /// importantly, keeping this boundary lazy lets a caller inspect an initial chunk prefix without
    /// materializing every descendant first.
    /// </summary>
    internal IEnumerable<ParameterChunk<T>> GetOwnParameterStateChunks(string stablePrefix)
    {
        // A parked flat restore may span this layer and its children. In that uncommon lifecycle the
        // restore must be replayed as one atomic surface before any values are exposed. Ordinary lazy
        // construction has no parked payload and can safely materialize only this layer.
        if (_pendingParameterRestore is not null)
            EnsureParametersMaterialized();
        else
            EnsureOwnParametersMaterialized();

        foreach (var chunk in EnumerateParameterStateChunks(stablePrefix, includeChildren: false))
            yield return chunk;
    }

    /// <summary>
    /// Visits the parameter and buffer tensors this layer (and its non-frozen children) holds right now, without
    /// resolving lazy shapes or allocating weights. Unallocated (zero-length) slots are skipped.
    /// </summary>
    /// <remarks>
    /// Used for mutation notification, which must not allocate a foundation-scale weight set before training has
    /// configured streaming storage. Frozen children are skipped: the optimizer never updates them, so their
    /// derived caches stay valid. Non-<see cref="LayerBase{T}"/> children surface only detached flat copies, which
    /// carry no derived caches, so they are skipped too.
    /// </remarks>
    internal void VisitExistingParameterTensors(Action<Tensor<T>> visit)
    {
        var components = GetOrderedParameterComponents();
        for (int i = 0; i < components.Length; i++)
        {
            var component = components[i];
            if (component.Kind is DeclaredParameterComponentKind.Trainable
                or DeclaredParameterComponentKind.Buffer)
            {
                if (component.Tensor is { Length: > 0 } tensor) visit(tensor);
                continue;
            }

            if (component.Layer is LayerBase<T> child && !IsSubLayerParameterFrozen(child))
                child.VisitExistingParameterTensors(visit);
        }
    }

    private IEnumerable<ParameterChunk<T>> EnumerateParameterStateChunks(
        string stablePrefix,
        bool includeChildren)
    {
        var components = GetOrderedParameterComponents();
        for (int i = 0; i < components.Length; i++)
        {
            var component = components[i];
            string componentPrefix = stablePrefix + $"/components/{i:D8}";
            if (component.Kind is DeclaredParameterComponentKind.Trainable
                or DeclaredParameterComponentKind.Buffer)
            {
                int count = ParameterComponentScalarCount(component);
                if (count == 0) continue;
                yield return new ParameterChunk<T>(
                    componentPrefix + (component.Kind == DeclaredParameterComponentKind.Buffer
                        ? "/buffer/" + (component.Name ?? "unnamed")
                        : "/trainable"),
                    component.Kind == DeclaredParameterComponentKind.Buffer
                        ? component.StateRole
                        : OwnParametersFrozen ? ParameterSlotRole.Frozen : ParameterSlotRole.Trainable,
                    component.LowPrecisionTensor is not null
                        ? ValueSlot(component).Snapshot()
                        : AsStoredScalarChunk((component.Tensor ?? throw new InvalidOperationException("component.Tensor is null where it is required."))),
                    // A sparse component is presented as a dense run of its non-zero values, so the
                    // payload above is a DIFFERENT object from the registered tensor. Carry the
                    // registered one so reference-keyed callers (gradient lookup) still resolve it.
                    component.Tensor);
                continue;
            }

            var sub = component.Layer;
            if (!includeChildren || sub is null || IsSubLayerParameterFrozen(sub)) continue;
            if (sub is LayerBase<T> layerBase)
            {
                foreach (var chunk in layerBase.GetParameterStateChunks(componentPrefix + "/child"))
                    yield return chunk;
            }
            else
            {
                // DETACHED, for the same reason as the network-level branch: a sublayer that is not
                // a LayerBase can only surface its parameters through a flat vector, so this payload
                // is a copy and an in-place write would never reach it.
                var flat = sub.GetParameters();
                if (flat.Length == 0) continue;
                yield return new ParameterChunk<T>(
                    componentPrefix + "/child",
                    sub.SupportsTraining ? ParameterSlotRole.Trainable : ParameterSlotRole.LearnedState,
                    new Tensor<T>(new[] { flat.Length }, flat),
                    sourceTensor: null,
                    writableInPlace: false);
            }
        }
    }

    /// <summary>
    /// Sparse tensors expose a dense logical <c>Length</c>, while the flat parameter contract
    /// contains only their stored values. Return a zero-copy view of that compact payload so chunk
    /// length, count, read, and restore all describe the same scalars without densification.
    /// </summary>
    private static Tensor<T> AsStoredScalarChunk(Tensor<T> tensor)
        => tensor is SparseTensor<T> sparse
            ? new Tensor<T>(new[] { sparse.NonZeroCount }, sparse.DataVector)
            : tensor;

    /// <summary>
    /// Writes this layer's parameters into <paramref name="dest"/> starting at
    /// <paramref name="offset"/>, in the same order <see cref="ParameterCount"/> sums them, and
    /// returns the next free index.
    /// </summary>
    /// <param name="dest">Destination, or <c>null</c> to count without reading any values.</param>
    private int FillParameters(Vector<T>? dest, int offset)
    {
        var components = GetOrderedParameterComponents();
        for (int i = 0; i < components.Length; i++)
        {
            var component = components[i];
            if (component.Kind is DeclaredParameterComponentKind.Trainable
                or DeclaredParameterComponentKind.Buffer)
            {
                int count = ParameterComponentScalarCount(component);
                if (dest is null) { offset += count; continue; }
                ValueSlot(component).CopyTo(dest.AsWritableSpan().Slice(offset, count));
                offset += count;
                continue;
            }

            var sub = component.Layer;
            if (sub is null || IsSubLayerParameterFrozen(sub)) continue;
            if (sub is LayerBase<T> layerBase)
            {
                offset = layerBase.FillParameters(dest, offset);
            }
            else
            {
                var subParameters = sub.GetParameters();
                if (dest is null) { offset += subParameters.Length; continue; }
                subParameters.AsSpan().CopyTo(dest.AsWritableSpan().Slice(offset, subParameters.Length));
                offset += subParameters.Length;
            }
        }

        return offset;
    }

    /// <summary>
    /// Fills this layer's slice of the flat GRADIENT vector from tape-computed gradients, walking
    /// the exact same structure <see cref="FillParameters"/> walks.
    /// </summary>
    /// <param name="dest">Destination, or <c>null</c> to count without writing.</param>
    /// <param name="offset">Where this layer's slice starts.</param>
    /// <param name="grads">Tape gradients, keyed by parameter tensor reference.</param>
    /// <param name="matched">Incremented by the number of scalars filled from a REAL gradient.</param>
    /// <returns>The next free index.</returns>
    /// <remarks>
    /// <para>
    /// MIRRORS <see cref="FillParameters"/> DELIBERATELY, rather than building its own ordering.
    /// The gradient vector has to line up scalar-for-scalar with the parameter vector, and the only
    /// way to guarantee that is to visit the same members in the same order in the same shape of
    /// code. A separate walk that merely intends to agree will drift the first time either side
    /// gains a member, and misaligned gradients are far worse than the missing ones they replace:
    /// every parameter would be updated by some other parameter's derivative.
    /// </para>
    /// <para>
    /// Positions with no tape entry are left at zero and NOT counted in <paramref name="matched"/>.
    /// That distinction is the whole point -- it is what lets the caller tell "this really is a zero
    /// gradient" from "nothing ever wrote here", which is precisely what the old accessor destroyed
    /// by allocating a fresh zero vector on read.
    /// </para>
    /// </remarks>
    /// <summary>
    /// GPU path of <see cref="ScatterParameterGradients"/>: copies each matched, device-resident gradient into a tensor
    /// this layer owns, on the device. Declines (returns false) when any matched gradient is not device-resident or is
    /// a sparse payload / strided view, so those keep the exact eager copy.
    /// </summary>
    private bool TryPublishDeviceGradients(IReadOnlyDictionary<Tensor<T>, Tensor<T>> grads, GradientSourceOwnership ownership, out int matched)
    {
        matched = 0;
        var sources = _scratchGradSources ??= new List<(Tensor<T> Parameter, Tensor<T> Gradient)>(4);
        sources.Clear();
        if (!CollectDeviceGradients(grads, sources)) return false;
        if (sources.Count == 0) return false;

        if (ownership == GradientSourceOwnership.Plan)
        {
            // A compiled plan's gradient buffers persist until its next step republishes them (and the plan lands them
            // on the host before it is retired), so they are referenced, not copied: a device copy per parameter per
            // step cost as much host time as the rest of the step.
            _pendingDeviceGradients = null;
            var planOwned = _reusablePlanGradMap
                ??= new Dictionary<Tensor<T>, Tensor<T>>(sources.Count, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
            planOwned.Clear();
            for (int i = 0; i < sources.Count; i++)
            {
                var (parameter, gradient) = sources[i];
                planOwned[parameter] = gradient;
                matched += gradient.Length;
            }
            _parameterGradients = null;
            _pendingDeviceGradients = planOwned;
            return true;
        }

        var owned = new Dictionary<Tensor<T>, Tensor<T>>(sources.Count, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        // A tape step's gradients outlive the tape (only the step's other intermediates are released when it ends), so
        // they are referenced like a compiled plan's; Retain makes that explicit. An owned copy per parameter per step
        // cost a device-to-device copy plus a host array for every parameter (the copy's Tensor constructor allocates
        // one): ~83 MB of host allocation per step on a 74M-parameter MoE LM, read by nothing.
        // Caller-supplied gradients are copied instead: the caller may write them after publication, and the
        // published values are a snapshot. A copy made inside a tape step is one of the step's intermediates, which the
        // tape frees on the device when it ends, so it is retained too.
        var tape = AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current;
        var buffers = _publishedDeviceGradBuffers;
        // The previous publication may reference these same buffers. Withdraw it before refilling them, so a copy that
        // throws part-way leaves no surface rather than one mixing this step's and the last step's gradients.
        ParameterGradients = null;
        foreach (var (parameter, gradient) in sources)
        {
            var published = gradient;
            if (ownership == GradientSourceOwnership.Caller)
            {
                published = CopyIntoPublishedDeviceBuffer(parameter, gradient);
                buffers = _publishedDeviceGradBuffers;
            }
            else
            {
                // Referenced, so a clip that scales this tensor in place must find this layer first.
                var holders = ReferencedTapeGradients.GetOrCreateValue(gradient);
                lock (holders)
                {
                    if (!holders.Contains(this)) holders.Add(this);
                }
            }
            tape?.Retain(published);
            owned[parameter] = published;
            matched += gradient.Length;
        }

        // The buffers are keyed by the parameter tensor. One whose tensor was replaced (weights set from outside, a
        // lazy resize) gets no gradient again, so its buffer and the old tensor it pins are dropped here rather than
        // held until the layer is disposed. The surface below references only this step's buffers.
        if (buffers is not null && buffers.Count > owned.Count)
        {
            // Materialised before the loop because the loop removes from the dictionary being filtered.
            var stale = buffers.Keys.Where(key => !owned.ContainsKey(key)).ToList();
            foreach (var key in stale)
            {
                buffers[key].Dispose();
                buffers.Remove(key);
            }
        }

        _parameterGradients = null;
        _pendingDeviceGradients = owned;
        return true;
    }

    private static bool SamePublishedShape(int[] left, int[] right)
    {
        if (left.Length != right.Length) return false;
        for (int i = 0; i < left.Length; i++)
        {
            if (left[i] != right[i]) return false;
        }
        return true;
    }

    /// <summary>
    /// CPU path of <see cref="ScatterParameterGradients(IReadOnlyDictionary{Tensor{T}, Tensor{T}}, GradientSourceOwnership)"/> for a
    /// compiled plan's gradients: references them and fills the flat vector only if something reads it. Copying them
    /// into the layer's vector every step -- a clear and a copy of every gradient -- was 15% of a CPU MLP training
    /// process's main-thread time, for a vector nothing read. Declines (false) for sparse or strided gradients, which
    /// keep the eager copy.
    /// </summary>
    private bool TryReferenceHostGradients(IReadOnlyDictionary<Tensor<T>, Tensor<T>> grads, out int matched)
    {
        matched = 0;
        var sources = _scratchGradSources ??= new List<(Tensor<T> Parameter, Tensor<T> Gradient)>(4);
        sources.Clear();
        if (!CollectDeviceGradients(grads, sources, requireDevice: false) || sources.Count == 0) return false;
        _pendingDeviceGradients = null;
        var referenced = _reusablePlanGradMap
            ??= new Dictionary<Tensor<T>, Tensor<T>>(sources.Count, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        referenced.Clear();
        for (int i = 0; i < sources.Count; i++)
        {
            var (parameter, gradient) = sources[i];
            referenced[parameter] = gradient;
            matched += gradient.Length;
        }
        _parameterGradients = null;
        _pendingDeviceGradients = referenced;
        return true;
    }

    // Same walk and match rule as FillParameterGradients; false when a matched gradient cannot be referenced (sparse,
    // strided, or -- when requireDevice -- not device-resident).
    private bool CollectDeviceGradients(IReadOnlyDictionary<Tensor<T>, Tensor<T>> grads,
        List<(Tensor<T> Parameter, Tensor<T> Gradient)> sources, bool requireDevice = true)
    {
        var components = GetOrderedParameterComponents();
        for (int i = 0; i < components.Length; i++)
        {
            var component = components[i];
            if (component.Kind == DeclaredParameterComponentKind.Buffer) continue;
            if (component.Kind == DeclaredParameterComponentKind.Trainable)
            {
                var tensor = component.Tensor;
                int count = ParameterComponentScalarCount(component);
                if (count == 0 || tensor is null) continue;
                if (!grads.TryGetValue(tensor, out var gradient) || gradient is null
                    || TrainableScalarCount(gradient) != count)
                    continue;
                if (gradient is SparseTensor<T> || !gradient.IsContiguous || (requireDevice && !gradient.HasPendingGpuData))
                {
                    if (System.Environment.GetEnvironmentVariable("AIDOTNET_PUBLISH_TRACE") == "1")
                        System.Console.WriteLine($"[publish] {GetType().Name} declined: sparse={gradient is SparseTensor<T>} contiguous={gradient.IsContiguous} pendingGpu={gradient.HasPendingGpuData} gpuBuffer={gradient.TryGetGpuBuffer() is not null} len={gradient.Length}");
                    return false;
                }
                sources.Add((tensor, gradient));
                continue;
            }

            var sub = component.Layer;
            if (sub is null || IsSubLayerParameterFrozen(sub)) continue;
            if (sub is LayerBase<T> layerBase)
            {
                if (!layerBase.CollectDeviceGradients(grads, sources, requireDevice)) return false;
            }
            else
            {
                return false;
            }
        }
        return true;
    }

    private Vector<T>? MaterializeParameterGradients(Dictionary<Tensor<T>, Tensor<T>> owned)
    {
        int matchingScalars = 0;
        int total = FillParameterGradients(null, 0, owned, ref matchingScalars);
        if (total <= 0 || matchingScalars == 0) return null;
        var filled = new T[total];
        int matched = 0;
        FillParameterGradients(filled, 0, owned, ref matched);
        return matched == 0 ? null : new Vector<T>(filled);
    }

    private int FillParameterGradients(
        T[]? dest,
        int offset,
        IReadOnlyDictionary<Tensor<T>, Tensor<T>> grads,
        ref int matched)
    {
        var components = GetOrderedParameterComponents();
        for (int i = 0; i < components.Length; i++)
        {
            var component = components[i];
            if (component.Kind == DeclaredParameterComponentKind.Buffer)
            {
                offset += ParameterComponentScalarCount(component);
                continue;
            }

            if (component.Kind == DeclaredParameterComponentKind.Trainable)
            {
                var tensor = component.Tensor;
                int count = ParameterComponentScalarCount(component);
                if (count == 0) continue;
                if (dest is null)
                {
                    // A counting pass must also establish whether anything can be published, without reading values.
                    // An inactive GAN group otherwise allocated its full flat gradient array before returning no match.
                    if (tensor is not null && grads.TryGetValue(tensor, out var candidate)
                        && candidate is not null && TrainableScalarCount(candidate) == count)
                        matched += count;
                    offset += count;
                    continue;
                }
                if (tensor is not null
                    && grads.TryGetValue(tensor, out var gradient)
                    && gradient is not null
                    && TrainableScalarCount(gradient) == count)
                {
                    // One bulk copy for a dense contiguous gradient. The per-scalar read below went through
                    // GetFlat's host-sync checks once per element: on a GPU MLP that loop was 32.5% of the
                    // training step, on the CPU most of ~20%. Sparse payloads and strided views keep the
                    // exact per-scalar path, so every value lands where it did before.
                    if (gradient is not SparseTensor<T> && gradient.IsContiguous)
                    {
                        gradient.AsSpan().Slice(0, count).CopyTo(dest.AsSpan(offset, count));
                        offset += count;
                    }
                    else
                    {
                        for (int j = 0; j < count; j++)
                            dest[offset++] = ReadTrainableScalar(gradient, j);
                    }
                    matched += count;
                }
                else
                {
                    // A reused publish buffer still holds an earlier step's values here; a slot with no gradient
                    // this step must read as zero, exactly as in a fresh array.
                    dest.AsSpan(offset, count).Clear();
                    offset += count;
                }
                continue;
            }

            var sub = component.Layer;
            if (sub is null || IsSubLayerParameterFrozen(sub)) continue;
            if (sub is LayerBase<T> layerBase)
            {
                offset = layerBase.FillParameterGradients(dest, offset, grads, ref matched);
            }
            else
            {
                offset += sub.GetParameters().Length;
            }
        }

        return offset;
    }

    /// <summary>
    /// Populates this layer's gradient surface from tape-computed gradients.
    /// </summary>
    /// <param name="grads">Tape gradients, keyed by parameter tensor reference.</param>
    /// <returns>The number of scalars filled from a real gradient.</returns>
    /// <remarks>
    /// Sized by a counting pass over the same walk that fills it, never by
    /// <see cref="ParameterCount"/> -- for the reason spelled out on <see cref="GetParameters"/>:
    /// that count is virtual and cached, and any disagreement with the walk wrote past the buffer.
    /// Two passes over one walk cannot disagree with each other.
    /// </remarks>
    /// <summary>
    /// The gradient slice written by <see cref="ScatterParameterGradients"/>, or <c>null</c> when
    /// no tape gradient has ever been published to this layer.
    /// </summary>
    /// <remarks>
    /// NON-VIRTUAL ON PURPOSE. 170 files override <see cref="GetParameterGradients"/>, and most of
    /// those overrides pre-date the autodiff tape and allocate their own zero vector, so going
    /// through the virtual accessor returns manufactured zeros no matter what the tape produced.
    /// Reading the scattered field directly bypasses every one of them, which is what lets the
    /// model-level surface be correct before those overrides have been deleted.
    /// </remarks>
    public Vector<T>? ScatteredParameterGradients => ParameterGradients;

    /// <summary>Clears the tape-published slice before a new backward pass is scattered.</summary>
    /// <remarks>
    /// Publication is a snapshot, not an accumulator. Without clearing first, a parameter omitted
    /// from a later backward pass retained the previous step's derivative and made the model-level
    /// gradient vector combine values from two different optimization steps.
    /// </remarks>
    internal void ClearScatteredParameterGradients() => ParameterGradients = null;


    public int ScatterParameterGradients(IReadOnlyDictionary<Tensor<T>, Tensor<T>> grads)
        => ScatterParameterGradients(grads, GradientSourceOwnership.Caller);

    /// <summary>
    /// <see cref="ScatterParameterGradients(IReadOnlyDictionary{Tensor{T}, Tensor{T}})"/> with the gradients' owner
    /// stated: a tape step's or a compiled plan's own gradients are referenced on the device rather than copied, and a
    /// plan's are also referenced on the host.
    /// </summary>
    internal int ScatterParameterGradients(IReadOnlyDictionary<Tensor<T>, Tensor<T>> grads, GradientSourceOwnership ownership)
    {
        if (grads is null || grads.Count == 0) return 0;

        if (Engine.SupportsGpu && TryPublishDeviceGradients(grads, ownership, out int deviceMatched))
            return deviceMatched;
        if (ownership == GradientSourceOwnership.Plan && TryReferenceHostGradients(grads, out int hostMatched))
            return hostMatched;

        // Withdraw the previous publish before anything is written. A reused buffer below is that publish's storage, so
        // a fill that throws partway would otherwise leave a surface mixing this step's slots with the last step's, and
        // a step with nothing keyed to this layer would leave the last step's surface zeroed by the fill.
        ParameterGradients = null;

        int matchingScalars = 0;
        int total = FillParameterGradients(null, 0, grads, ref matchingScalars);
        if (total <= 0 || matchingScalars == 0) return 0;

        bool reuse = !_scatterVectorHandedOut && _scatterBuffer is { } owned && owned.Length == total;
        var filled = reuse && _scatterBuffer is { } buffer ? buffer : new T[total];
        // A reused buffer backs the current surface. Withdraw that surface before refilling it, so a fill that throws
        // part-way leaves no surface rather than one mixing this step's and the last step's gradients.
        if (reuse) ParameterGradients = null;
        // No up-front clear of a reused buffer: the fill overwrites every gradient slot and clears the ones with no
        // gradient this step. Buffer components and non-LayerBase sub-layers are never written, so they keep the
        // zeros of the buffer's first allocation.
        int matched = 0;
        FillParameterGradients(filled, 0, grads, ref matched);

        // Nothing keyed to this layer: leave the surface unpopulated so it keeps reporting
        // "never computed" rather than a vector of manufactured zeros.
        if (matched == 0) return 0;

        if (!reuse || _scatterVector is null)
        {
            _scatterBuffer = filled;
            _scatterVector = Vector<T>.FromMemory(new Memory<T>(filled));
        }
        _scatterVectorHandedOut = false;
        ParameterGradients = _scatterVector;
        return matched;
    }

    /// <summary>
    /// Sets the trainable parameters of the layer.
    /// </summary>
    /// <param name="parameters">A vector containing all parameters to set.</param>
    /// <exception cref="ArgumentException">Thrown when the parameters vector has incorrect length.</exception>
    /// <remarks>
    /// <para>
    /// This method sets all the trainable parameters of the layer from a single vector of parameters.
    /// The parameters vector must have the correct length to match the total number of parameters in the layer.
    /// By default, it simply assigns the parameters vector to the Parameters field, but derived classes
    /// may override this to handle the parameters differently.
    /// </para>
    /// <para><b>For Beginners:</b> This method updates all the learnable values in the layer.
    /// 
    /// When setting parameters:
    /// - The input must be a vector with the correct length
    /// - The layer parses this vector to set all its internal parameters
    /// - Throws an error if the input doesn't match the expected number of parameters
    /// 
    /// This is useful for:
    /// - Loading a previously saved model
    /// - Transferring parameters from another model
    /// - Setting specific parameter values for testing
    /// </para>
    /// </remarks>
    /// <remarks>
    /// <para>
    /// The exact inverse of <see cref="GetParameters"/>, consuming the flat vector in the same
    /// order that produces it: <c>Parameters</c>, then this layer's registered tensors, then each
    /// sub-layer recursively. Get, set and <see cref="ParameterCount"/> therefore fold one
    /// enumeration in one order, so a vector produced by the getter always restores exactly.
    /// </para>
    /// <para>
    /// This previously assigned <c>Parameters = parameters</c> and nothing else, which was the
    /// silent half of the same defect as the abstract getter. It length-checked against
    /// <c>ParameterCount</c> — a count that includes registered tensors and every sub-layer — and
    /// then dropped all of them on the floor, writing only the base slot. For a composite that is
    /// a checkpoint restore which reports success and restores nothing, leaving the model on its
    /// initial weights. It went unnoticed because every composite overrode this method to do the
    /// distribution by hand; the default was only ever exercised by layers that had no children.
    /// </para>
    /// </remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null)
        {
            throw new ArgumentNullException(nameof(parameters));
        }

        // A parameter-free layer is a closed contract, not a deferred one. The old fallback stored
        // any incoming vector in Parameters whenever no registry entries existed, which meant a
        // typo such as dropout.SetParameters(nonEmpty) silently turned a stateless layer into a
        // stateful one. The manifest already knows the distinction that a zero count cannot express:
        // ParameterFree rejects values, while ShapeDeferred may park them until geometry arrives.
        if (IsDeclaredParameterFree && parameters.Length != 0)
        {
            throw new ArgumentException(
                $"{GetType().Name} is parameter-free and cannot accept {parameters.Length} values.",
                nameof(parameters));
        }

        var components = GetOrderedParameterComponents();
        bool hasRegistry = components.Length > 0;
        int currentConcreteCount = FillParameters(null, 0);

        if (hasRegistry && parameters.Length != currentConcreteCount)
        {
            EnsureMaterializedForParameterSurface();
            components = GetOrderedParameterComponents();
            hasRegistry = components.Length > 0;
            currentConcreteCount = FillParameters(null, 0);
        }

        bool shapeKnown = IsShapeResolved || ParametersAreConstructionSized;
        bool currentLayoutMatches = parameters.Length == currentConcreteCount;

        // True legacy layers have no tensor/buffer/child manifest. Preserve their wholesale flat
        // slot, but never use that slot as a waiting room for a generated layer: doing so makes the
        // payload live immediately and duplicates it when deferred tensors later materialize.
        if (!hasRegistry)
        {
            _pendingParameterRestore = null;
            Parameters = parameters;
            BumpParameterEpoch();
            return;
        }

        if (!shapeKnown && !currentLayoutMatches)
        {
            // A parked restore is trusted about the shapes this layer cannot know YET, but not
            // about the ones it already knows. Summing the components whose size is resolved gives
            // a floor no valid checkpoint can fall below: a PatchEmbeddingLayer whose weights are
            // still [0, embeddingDim] already knows its bias is [embeddingDim], so a vector shorter
            // than that is impossible whatever the weight shape turns out to be. Without this floor
            // the layer accepted ANY length here and reported the error much later, or not at all.
            long knownFloor = 0;
            foreach (var component in GetOrderedParameterComponents())
            {
                if (component.Kind is not (DeclaredParameterComponentKind.Trainable
                    or DeclaredParameterComponentKind.Buffer))
                {
                    continue;
                }

                knownFloor += ParameterComponentScalarCount(component);
            }

            if (parameters.Length < knownFloor)
            {
                throw new ArgumentException(
                    $"{GetType().Name} received {parameters.Length} parameters, but its already-"
                        + $"resolved components alone require {knownFloor}. The layer's remaining "
                        + "shapes are still unresolved, so a longer vector may be valid, but this "
                        + "one cannot be.",
                    nameof(parameters));
            }

            if (Parameters.Length != 0)
            {
                throw new InvalidOperationException(
                    $"{GetType().Name} cannot own both a live legacy parameter vector and a " +
                    "deferred generated-parameter restore.");
            }

            _pendingParameterRestore = new Vector<T>(parameters.ToArray());

            // Generated [TrainableParameter(Shape = ...)] declarations may make one unknown input
            // axis exactly recoverable from the payload length. Resolve immediately when they do;
            // otherwise the first real input will materialize the tensors and replay this payload.
            if (TryInferInputShapeFromParameterCount(parameters.Length, out var inferredInput))
            {
                bool fullyConcrete = inferredInput.Length > 0;
                for (int axis = 0; axis < inferredInput.Length; axis++)
                    if (inferredInput[axis] <= 0) { fullyConcrete = false; break; }

                if (fullyConcrete)
                    ResolveFromShape(inferredInput);
                else
                    TryMaterializePartiallyInferredParameterSurface(inferredInput);
            }

            TryApplyPendingParameterRestore();
            WeightsInUse = true;
            return;
        }

        // ASK THE LAYER TO REBIND BEFORE REFUSING. TryRebindForParameterCount lets a layer whose
        // width is inferable from the parameter count re-resolve to the width the vector actually
        // encodes, rather than insisting on one it resolved earlier. LSTMLayer has implemented it
        // since #1589 -- and NOTHING EVER CALLED IT, so the hook sat dead and the exact scenario it
        // was written for still threw: an LSTM resolved to input width 12, handed a width-10
        // vector, reported "Expected 672 parameters, but got 608". That is the shape Clone produces
        // when it carries a stale width without the matching gate weights.
        if (!currentLayoutMatches && TryRebindForParameterCount(parameters.Length))
        {
            components = GetOrderedParameterComponents();
            currentConcreteCount = FillParameters(null, 0);
            currentLayoutMatches = parameters.Length == currentConcreteCount;
        }

        if (!currentLayoutMatches)
        {
            // Name every component and its width. A bare count pair says only THAT the two
            // sides disagree, never WHICH member accounts for the difference -- and the usual
            // cause is a caller that built its vector from a different walk (the optimizer view
            // omits buffers, the full vector carries them), where the missing width is the
            // whole diagnosis.
            var breakdown = new System.Text.StringBuilder();
            for (int i = 0; i < components.Length; i++)
            {
                if (i > 0) breakdown.Append(", ");
                breakdown.Append(components[i].Kind);
                if (components[i].Name is { Length: > 0 } componentName)
                    breakdown.Append(' ').Append(componentName);
                breakdown.Append('=').Append(ParameterComponentScalarCount(components[i]));
            }

            throw new ArgumentException(
                $"Expected {currentConcreteCount} parameters, but got {parameters.Length} " +
                $"(layer {GetType().Name}, ordered components {components.Length}: {breakdown}).",
                nameof(parameters));
        }

        _pendingParameterRestore = null;
        ApplyConcreteParameterVector(parameters);
    }

    /// <summary>
    /// Materializes a generated parameter surface when the checkpoint determines every weight
    /// dimension but intentionally does not determine unrelated data axes.
    /// </summary>
    /// <remarks>
    /// Image convolutions commonly size weights from channels alone while height and width remain
    /// dynamic. Forcing neutral spatial dimensions through <see cref="ResolveFromShape"/> would
    /// falsely mark the whole layer resolved and suppress its real first-forward shape update.
    /// Instead, publish only the inferred axes, allocate from the now-concrete generated tensor
    /// declarations, and leave the layer shape-deferred for the first real input.
    /// </remarks>
    private bool TryMaterializePartiallyInferredParameterSurface(int[] inferredInput)
    {
        if (inferredInput is null || inferredInput.Length == 0) return false;
        UpdateInputShape((int[])inferredInput.Clone());

        var declared = DeclaredParameterShapes();
        if (declared is null || declared.Count == 0) return false;
        var rebuilt = new Tensor<T>[declared.Count];
        for (int i = 0; i < declared.Count; i++)
        {
            var expected = declared[i].Expected;
            if (expected.Length == 0) return false;
            var dimensions = new int[expected.Length];
            for (int axis = 0; axis < expected.Length; axis++)
            {
                dimensions[axis] = expected[axis];
                if (dimensions[axis] <= 0) return false;
            }
            rebuilt[i] = new Tensor<T>(dimensions);
        }

        SetTrainableParameters(rebuilt);
        return true;
    }

    /// <summary>Distributes a validated vector through the ordered component manifest.</summary>
    private void ApplyConcreteParameterVector(Vector<T> parameters)
    {
        int index = ApplyParametersFrom(parameters, 0);

        if (index != parameters.Length)
            throw new InvalidOperationException(
                $"{GetType().Name} consumed {index} of {parameters.Length} parameter values.");
    }

    /// <summary>Writes a slice of <paramref name="source"/> into this layer and its children.</summary>
    /// <param name="source">The full parameter vector being applied.</param>
    /// <param name="offset">Where this layer's values begin.</param>
    /// <returns>The offset just past the values this layer consumed.</returns>
    /// <remarks>
    /// The mirror of <see cref="FillParameters"/>, and added for the same reason. The write path
    /// used to materialise a Vector slice for every child and hand it to that child's
    /// SetParameters, which materialised slices for ITS children in turn -- re-copying every
    /// scalar once per level of nesting, exactly the shape FillParameters documents having been
    /// rewritten to avoid on the read side. Measured on VAEDecoder (31.5M parameters, 240 MB per
    /// vector): SetParameters allocated 648 MB, 2.7x its payload, and cloning the layer ran the
    /// contract sweep out of memory. Recursing over the shared source with an offset copies each
    /// scalar once.
    /// </remarks>
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, bool> s_usesBaseSetParameters = new();

    private bool UsesBaseSetParametersMethod()
    {
        return s_usesBaseSetParameters.GetOrAdd(GetType(), static runtimeType =>
        {
            var method = runtimeType.GetMethod(
                nameof(SetParameters),
                System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance,
                binder: null,
                types: new[] { typeof(Vector<T>) },
                modifiers: null);
            return method?.DeclaringType == typeof(LayerBase<T>);
        });
    }

    /// <summary>
    /// Applies <paramref name="count"/> parameter values starting at <paramref name="offset"/> in <paramref name="source"/>
    /// directly into this layer's registered dense tensors without allocating a per-layer <see cref="Vector{T}"/> slice
    /// whenever the layer's concrete layout is already materialized and uses the base <see cref="SetParameters"/> path.
    /// </summary>
    internal void ApplyParametersFromSlice(Vector<T> source, int offset, int count)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (count == 0) return;

        bool canApplyInPlace = UsesBaseSetParametersMethod()
            && GetOrderedParameterComponents().Length > 0
            && (IsShapeResolved || ParametersAreConstructionSized)
            && FillParameters(null, 0) == count;

        if (canApplyInPlace)
        {
            _pendingParameterRestore = null;
            int endOffset = ApplyParametersFrom(source, offset);
            if (endOffset - offset != count)
            {
                throw new InvalidOperationException(
                    $"{GetType().Name} consumed {endOffset - offset} of {count} parameter values at offset {offset}.");
            }
            return;
        }

        var slice = new Vector<T>(count);
        source.AsSpan().Slice(offset, count).CopyTo(slice.AsWritableSpan());
        SetParameters(slice);
    }

    private int ApplyParametersFrom(Vector<T> source, int offset)
    {
        var components = GetOrderedParameterComponents();
        for (int componentIndex = 0; componentIndex < components.Length; componentIndex++)
        {
            var component = components[componentIndex];
            if (component.Kind is DeclaredParameterComponentKind.Trainable
                or DeclaredParameterComponentKind.Buffer)
            {
                int count = ParameterComponentScalarCount(component);
                if (component.LowPrecisionTensor is null && component.Tensor is { } dense
                    && dense is not SparseTensor<T> && dense.Length == count)
                {
                    // One span copy for a dense slot, as the slot's own CopyFrom does. Writing it a scalar at a time
                    // through SetFlat cost about 150 ns per value: 1.6 s to load ResNet-18's 11.7M weights.
                    source.AsSpan().Slice(offset, count).CopyTo(dense.AsWritableSpan());
                    // A span write does not bump the tensor's version, and observers of parameter changes (policy
                    // ownership, compiled-plan caches) compare versions: mark the slot written, as SetFlat did.
                    dense.IncrementVersion();
                    Engine.InvalidatePersistentTensor(dense);
                    offset += count;
                    continue;
                }
                ValueSlot(component).CopyFrom(source.AsSpan().Slice(offset, count));
                offset += count;
                continue;
            }

            var subLayer = component.Layer;
            if (subLayer is null || IsSubLayerParameterFrozen(subLayer)) continue;

            if (subLayer is LayerBase<T> layerBase)
            {
                // No slice: the child reads the same vector at its own offset.
                offset = layerBase.ApplyParametersFrom(source, offset);
                continue;
            }

            // A non-LayerBase ILayer only exposes SetParameters(Vector<T>), so its slice must
            // still be materialised. Bounded by that one child rather than the whole subtree.
            int take = subLayer.GetParameters().Length;
            if (take <= 0) continue;
            var slice = new Vector<T>(take);
            source.AsSpan().Slice(offset, take).CopyTo(slice.AsWritableSpan());
            offset += take;
            subLayer.SetParameters(slice);
        }

        // Bumped and marked per layer, as it was when each child went through its own SetParameters.
        WeightsInUse = true;
        InvalidateDerivedParameterCaches();
        BumpParameterEpoch();
        return offset;
    }

    /// <summary>
    /// Resets the internal state of the layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to reset any internal state the layer
    /// maintains between forward and backward passes. This is useful when starting to process a new sequence
    /// or when implementing stateful recurrent networks.
    /// </para>
    /// <para><b>For Beginners:</b> This method clears the layer's memory to start fresh.
    /// 
    /// When resetting the state:
    /// - Cached inputs and outputs are cleared
    /// - Any temporary calculations are discarded
    /// - The layer is ready to process new data without being influenced by previous data
    /// 
    /// This is important for:
    /// - Processing a new, unrelated sequence
    /// - Preventing information from one sequence affecting another
    /// - Starting a new training episode
    /// </para>
    /// </remarks>
    public abstract void ResetState();

    /// <summary>
    /// Whether this layer keeps a GPU result from one forward and reads it in a later one: a generation cache, carried
    /// recurrent state, a buffer reused across calls. A <see cref="AiDotNet.Tensors.Engines.TensorScope"/> around a
    /// model's Predict frees every GPU result the call creates, so a model scopes its calls only when no layer keeps one.
    /// True unless the layer has been checked; a layer that caches its last forward only for backward rewrites that cache
    /// on its next forward, so it keeps nothing between calls. A layer that returns false also lets an inference call free
    /// its intermediates as soon as its forward returns. A layer defined outside this library may override it once its
    /// forward has been checked; a lazily built device tensor it keeps can be detached with
    /// <see cref="AiDotNet.Tensors.Engines.TensorScope.Detach{T}"/>.
    /// </summary>
    protected internal virtual bool KeepsResultsBetweenCalls => true;

    /// <summary>
    /// Gets diagnostic information about this layer's state and behavior.
    /// </summary>
    /// <returns>
    /// A dictionary containing diagnostic metrics for this layer. Base implementation provides
    /// common metrics like layer type, input/output shapes, and parameter count. Derived classes
    /// can override this method to add layer-specific diagnostics.
    /// </returns>
    /// <remarks>
    /// <para>
    /// The base implementation provides the following diagnostics:
    /// <list type="bullet">
    /// <item><description><c>layer.type</c>: The concrete type name of the layer</description></item>
    /// <item><description><c>layer.input_shape</c>: The shape of input tensors</description></item>
    /// <item><description><c>layer.output_shape</c>: The shape of output tensors</description></item>
    /// <item><description><c>layer.parameter_count</c>: The total number of trainable parameters</description></item>
    /// <item><description><c>layer.supports_training</c>: Whether the layer has trainable parameters</description></item>
    /// <item><description><c>layer.activation</c>: The activation function type, if any</description></item>
    /// </list>
    /// </para>
    /// <para><b>For Beginners:</b> This method returns a report card with useful information about the layer.
    ///
    /// The diagnostics help you understand:
    /// - What type of layer this is (Dense, Convolutional, etc.)
    /// - What size of data it expects (input shape)
    /// - What size of data it produces (output shape)
    /// - How many parameters it's learning
    /// - What activation function it uses
    ///
    /// Derived classes (specific layer types) can add more detailed information:
    /// - Attention layers might report attention weights statistics
    /// - Batch normalization layers might report running mean/variance
    /// - Dropout layers might report dropout rate
    ///
    /// Example usage:
    /// <code>
    /// var diagnostics = layer.GetDiagnostics();
    /// foreach (var (key, value) in diagnostics)
    /// {
    ///     Console.WriteLine($"{key}: {value}");
    /// }
    /// </code>
    /// </para>
    /// <para>
    /// <b>Override Guidelines:</b>
    /// When overriding in derived classes:
    /// <list type="number">
    /// <item><description>Call base.GetDiagnostics() first to get common metrics</description></item>
    /// <item><description>Add your layer-specific diagnostics to the returned dictionary</description></item>
    /// <item><description>Use consistent key naming (e.g., "activation.mean", "gradient.norm")</description></item>
    /// <item><description>Provide human-readable string values</description></item>
    /// <item><description>Keep computations lightweight to avoid impacting performance</description></item>
    /// </list>
    ///
    /// Example override:
    /// <code>
    /// public override Dictionary&lt;string, string&gt; GetDiagnostics()
    /// {
    ///     var diagnostics = base.GetDiagnostics();
    ///
    ///     if (_lastActivations != null)
    ///     {
    ///         diagnostics["activation.mean"] = ComputeMean(_lastActivations).ToString();
    ///         diagnostics["activation.std"] = ComputeStd(_lastActivations).ToString();
    ///     }
    ///
    ///     return diagnostics;
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public virtual Dictionary<string, string> GetDiagnostics()
    {
        var diagnostics = new Dictionary<string, string>
        {
            ["layer.type"] = GetType().Name,
            ["layer.input_shape"] = $"[{string.Join(", ", InputShape)}]",
            ["layer.output_shape"] = $"[{string.Join(", ", OutputShape)}]",
            ["layer.parameter_count"] = ParameterCount.ToString(),
            ["layer.supports_training"] = SupportsTraining.ToString()
        };

        // Add activation function information
        if (UsingVectorActivation && VectorActivation != null)
        {
            diagnostics["layer.activation"] = VectorActivation.GetType().Name + " (vector)";
        }
        else if (ScalarActivation != null)
        {
            diagnostics["layer.activation"] = ScalarActivation.GetType().Name + " (scalar)";
        }
        else
        {
            diagnostics["layer.activation"] = "None";
        }

        return diagnostics;
    }

    /// <summary>
    /// Returns layer-specific metadata for serialization purposes.
    /// </summary>
    /// <returns>A dictionary of metadata key-value pairs.</returns>
    /// <remarks>
    /// This is intentionally internal to avoid expanding the public API surface area. Derived layers can
    /// override to provide constructor-level settings that are not inferable from shapes/parameters alone
    /// (e.g., attention head count, masking mode, configuration flags).
    /// </remarks>
    internal virtual Dictionary<string, string> GetMetadata()
    {
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal);

        // Use AssemblyQualifiedName so deserialization can recreate the exact type.
        if (ScalarActivation != null)
        {
            metadata["ScalarActivationType"] = ScalarActivation.GetType().AssemblyQualifiedName ?? ScalarActivation.GetType().FullName ?? string.Empty;
            // Parametric activations carry per-instance state (LeakyReLU's
            // negative slope, ELU's alpha, etc.) that the default
            // Activator.CreateInstance round-trip in TryCreateActivationInstance
            // would silently reset to the constructor's default. Capture any
            // discoverable scalar parameter under a stable key so deserialize
            // can rebuild the same instance — without this, a layer wired
            // with LeakyReLU(0.2) is silently rebuilt as LeakyReLU(0.01) on
            // Clone and the network's forward output diverges by the slope
            // ratio (20× on negative inputs).
            CaptureScalarActivationParameters(metadata, ScalarActivation);
        }

        if (VectorActivation != null)
        {
            metadata["VectorActivationType"] = VectorActivation.GetType().AssemblyQualifiedName ?? VectorActivation.GetType().FullName ?? string.Empty;
        }

        WriteConstructionState(metadata);
        if (OwnParametersFrozen) metadata[FrozenMetadataKey] = bool.TrueString;
        var frozenInside = new List<string>();
        AddFrozenInside(this, string.Empty, frozenInside);
        if (frozenInside.Count > 0) metadata[FrozenInsideMetadataKey] = string.Join(",", frozenInside);

        return metadata;
    }

    /// <summary>
    /// Writes the constructor arguments marked <c>[LayerState]</c> so this layer can be rebuilt
    /// exactly. Generated; do not implement by hand.
    /// </summary>
    /// <param name="metadata">The metadata being assembled.</param>
    /// <remarks>
    /// This is a separate hook rather than part of <see cref="GetMetadata"/> so that the roughly
    /// four dozen layers which already override <c>GetMetadata</c> keep working untouched: their
    /// <c>base.GetMetadata()</c> call routes through here, and their own keys are applied
    /// afterwards. A layer that overrides <c>GetMetadata</c> without calling base opts itself out,
    /// which the generator reports as ADN0054.
    /// </remarks>
    protected virtual void WriteConstructionState(Dictionary<string, string> metadata)
    {
        WriteOrderedActivationState(metadata, vector: false);
        WriteOrderedActivationState(metadata, vector: true);
    }

    /// <summary>Invokes the generated construction-state hook for clone infrastructure.</summary>
    internal void CaptureConstructionState(Dictionary<string, string> metadata)
        => WriteConstructionState(metadata);

    /// <summary>
    /// Writes live constructor components for an in-memory clone. Generated; do not implement by hand.
    /// </summary>
    /// <remarks>
    /// Durable metadata records a component's type name. An in-memory clone can do better: it can
    /// supply the actual activation/initializer/strategy instance to the generated constructor, so a
    /// component with constructor configuration or no parameterless constructor is never replaced by
    /// a default. This object-valued channel is never serialized.
    /// </remarks>
    protected virtual void WriteConstructionObjects(Dictionary<string, object> values)
    {
        WriteOrderedActivationObjects(values, vector: false);
        WriteOrderedActivationObjects(values, vector: true);
    }

    /// <summary>
    /// Gets whether <see cref="WriteConstructionObjects"/> supplies every generated constructor
    /// value needed to rebuild this layer without first formatting durable metadata.
    /// </summary>
    /// <remarks>
    /// The layer-state generator overrides this together with the object writer. Legacy layers keep
    /// the conservative metadata path; generated layers can avoid serializing owned child layers and
    /// their weights merely to perform an in-memory clone.
    /// </remarks>
    protected virtual bool HasCompleteConstructionObjectState => false;

    /// <summary>Invokes the generated live-object hook for clone infrastructure.</summary>
    internal void CaptureConstructionObjects(Dictionary<string, object> values)
        => WriteConstructionObjects(values);

    /// <summary>Captures the construction recipe used by in-memory clone infrastructure.</summary>
    internal Dictionary<string, object> CaptureConstructionValuesForClone()
    {
        var values = new Dictionary<string, object>(StringComparer.Ordinal);

        if (!HasCompleteConstructionObjectState)
        {
            var metadata = new Dictionary<string, string>(StringComparer.Ordinal);
            CaptureConstructionState(metadata);
            foreach (var pair in metadata)
                values[pair.Key] = pair.Value;
        }

        CaptureConstructionObjects(values);
        return values;
    }

    private void WriteOrderedActivationState(Dictionary<string, string> metadata, bool vector)
    {
        var activations = GetOrderedConstructionActivations(vector);
        string kind = vector ? "vector" : "scalar";
        for (int i = 0; i < activations.Count; i++)
        {
            metadata[$"__aidotnet_{kind}_activation_{i}"] =
                LayerStateBag.FormatType(activations[i]);
        }
    }

    private void WriteOrderedActivationObjects(Dictionary<string, object> values, bool vector)
    {
        var activations = GetOrderedConstructionActivations(vector);
        string kind = vector ? "vector" : "scalar";
        for (int i = 0; i < activations.Count; i++)
        {
            values[$"__aidotnet_{kind}_activation_{i}"] = activations[i];
        }
    }

    /// <summary>
    /// Returns the distinct activation objects exposed by this layer and its immediate registered
    /// children, in construction order.
    /// </summary>
    /// <remarks>
    /// Composite constructors can take more than one activation even though LayerBase historically
    /// stored only one scalar and one vector activation. ReconstructionLayer is the canonical case:
    /// its hidden activation lives on child 0/1 and its output activation on child 2. Enumerating the
    /// immediate children lets generated factories bind both without adding a bespoke field or clone
    /// override to every composite. Reference de-duplication keeps one activation reused by several
    /// children in one constructor slot while retaining separately configured instances.
    /// </remarks>
    private List<object> GetOrderedConstructionActivations(bool vector)
    {
        var result = new List<object>();

        void Add(object? activation)
        {
            if (activation is null || result.Any(existing => ReferenceEquals(existing, activation)))
                return;
            result.Add(activation);
        }

        Add(vector ? VectorActivation : ScalarActivation);
        foreach (var child in GetSubLayers())
        {
            if (child is not LayerBase<T> layer) continue;
            Add(vector ? layer.VectorActivation : layer.ScalarActivation);
        }

        return result;
    }

    /// <summary>
    /// Inspects a scalar activation for well-known parametric properties
    /// (currently <c>Alpha</c> covering LeakyReLU / ELU / PReLU / RReLU /
    /// SELU) and stores them on the layer metadata so
    /// <see cref="AiDotNet.Helpers.DeserializationHelper"/>'s
    /// <c>TryCreateActivationInstance</c> can rebuild the same instance
    /// post-clone instead of falling back to the constructor default.
    /// </summary>
    private static void CaptureScalarActivationParameters(Dictionary<string, string> metadata, object activation)
    {
        // Alpha is the canonical name across the family. Probe via reflection
        // so we don't have to plumb a per-activation interface; activations
        // that don't expose an Alpha (vanilla ReLU, GELU, Sigmoid, Tanh,
        // Identity) yield no metadata key and the deserializer's default
        // construction is correct for them.
        var alphaProp = activation.GetType().GetProperty(
            "Alpha",
            System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance);
        if (alphaProp is null) return;
        var alphaValue = alphaProp.GetValue(activation);
        if (alphaValue is null) return;

        // Convert via IConvertible — the property is typed as the generic
        // numeric T (float / double), which both implement IConvertible.
        try
        {
            double asDouble = Convert.ToDouble(alphaValue, System.Globalization.CultureInfo.InvariantCulture);
            metadata["ScalarActivationAlpha"] = asDouble.ToString("G17", System.Globalization.CultureInfo.InvariantCulture);
        }
        catch (InvalidCastException) { /* non-numeric Alpha — ignore */ }
        catch (FormatException) { /* shouldn't happen for IConvertible numerics — ignore */ }
    }

    #region GPU Persistent Tensor Registration

    /// <summary>
    /// Registers a trainable parameter tensor with the engine for GPU memory optimization.
    /// </summary>
    /// <param name="tensor">The tensor to register (typically weights or biases).</param>
    /// <param name="role">The role of the tensor for optimization hints.</param>
    /// <remarks>
    /// <para>
    /// This method hints to the engine that the tensor will be reused across many operations
    /// and should be kept resident in GPU memory when a GPU engine is active. This avoids
    /// expensive CPU-GPU data transfers on every forward pass.
    /// </para>
    /// <para><b>Performance Impact:</b></para>
    /// <para>
    /// Without registration: Layer weights (e.g., 285MB for a large Dense layer) are
    /// transferred to GPU on every forward pass.
    /// </para>
    /// <para>
    /// With registration: Weights are transferred once and cached on GPU. Only activations
    /// (much smaller) are transferred per pass. Expected speedup: 100-1000x for large layers.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells the GPU to keep certain data (like learned weights)
    /// in its fast memory instead of copying it back and forth every time. Think of it like keeping
    /// frequently used books on your desk instead of walking to the library each time.
    /// </para>
    /// <para><b>Usage Pattern:</b></para>
    /// <para>
    /// Call this method in the layer's constructor after initializing weight tensors:
    /// <code>
    /// public DenseLayer(int inputSize, int outputSize)
    /// {
    ///     _weights = new Tensor&lt;T&gt;(outputSize, inputSize);
    ///     _biases = new Tensor&lt;T&gt;(outputSize);
    ///     InitializeWeights();
    ///
    ///     // Register for GPU persistence
    ///     RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
    ///     RegisterTrainableParameter(_biases, PersistentTensorRole.Biases);
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    protected void RegisterTrainableParameter(Tensor<T> tensor, PersistentTensorRole role)
    {
        if (tensor is null)
            throw new ArgumentNullException(nameof(tensor));

        // Check if this exact tensor is already registered (idempotent re-registration).
        // The Engine.RegisterPersistentTensor call MUST run AFTER this check — otherwise
        // a re-registration leaks an extra entry on the engine side (Dispose only
        // unregisters the tensor once, leaving the duplicate behind). This matches the
        // contract documented for PR review.
        for (int i = 0; i < _registeredTensors.Count; i++)
        {
            if (ReferenceEquals(_registeredTensors[i], tensor))
                return; // Same object, already registered — no-op
        }

        // For lazy-init layers (DenseLayer, FeedForwardLayer): when EnsureInitialized
        // replaces a placeholder tensor with the real one, the old placeholder has
        // Length == 0. Replace it to avoid stale references — and unregister the
        // placeholder from the engine so persistent-tensor bookkeeping stays accurate.
        for (int i = 0; i < _registeredTensors.Count; i++)
        {
            if (_registeredTensorRoles[i] == role && _registeredTensors[i].Length == 0)
            {
                Engine.UnregisterPersistentTensor(_registeredTensors[i]);
                _registeredTensors[i] = tensor;
                Engine.RegisterPersistentTensor(tensor, role);
                // Replaced a stale 0-length placeholder with the real
                // tensor; the ParameterCount delta is the new tensor's
                // length. Invalidate so the next query rewalks.
                _cachedParameterCount = -1;
                BumpParameterEpoch();
                return;
            }
        }

        // Add new tensor — multiple tensors CAN share the same role
        // (e.g., MultiHeadAttention has Q/K/V/O all as Weights).
        // To replace a non-empty tensor that already shares the same role (e.g., a
        // resize / shape correction), call UnregisterTrainableParameter on the old
        // tensor first; that keeps the multi-tensor-per-role contract intact while
        // giving callers an explicit way to swap a stale tensor.
        Engine.RegisterPersistentTensor(tensor, role);
        _registeredTensors.Add(tensor);
        _registeredTensorRoles.Add(role);
        _cachedParameterCount = -1;
        BumpParameterEpoch();
    }

    /// <summary>
    /// Removes a previously-registered trainable parameter tensor from this layer's
    /// registration and from the engine's persistent-tensor list. Use this before
    /// re-registering a replacement tensor for the same role when the layer needs
    /// to swap a non-empty tensor (resize, shape correction, etc.).
    /// </summary>
    /// <param name="tensor">The tensor to unregister. No-op if not currently registered.</param>
    protected void UnregisterTrainableParameter(Tensor<T> tensor)
    {
        if (tensor is null) return;
        for (int i = 0; i < _registeredTensors.Count; i++)
        {
            if (ReferenceEquals(_registeredTensors[i], tensor))
            {
                Engine.UnregisterPersistentTensor(tensor);
                _registeredTensors.RemoveAt(i);
                _registeredTensorRoles.RemoveAt(i);
                _cachedParameterCount = -1;
                InvalidateDerivedParameterCaches();
                BumpParameterEpoch();
                return;
            }
        }
    }

    /// <summary>
    /// Swaps a registered trainable tensor for a replacement, keeping its POSITION in the
    /// registration order.
    /// </summary>
    /// <param name="existing">The currently-registered tensor to replace.</param>
    /// <param name="replacement">The tensor taking its place.</param>
    /// <param name="role">The role to register <paramref name="replacement"/> under.</param>
    /// <returns>
    /// <c>true</c> if <paramref name="existing"/> was registered and has been replaced;
    /// <c>false</c> if it was not registered, in which case nothing changed.
    /// </returns>
    /// <remarks>
    /// <para>
    /// Use this instead of <see cref="UnregisterTrainableParameter"/> followed by
    /// <see cref="RegisterTrainableParameter"/> whenever a layer rebinds a parameter FIELD to a new
    /// tensor (a resize or shape correction). Register appends, so the unregister/register pair
    /// moves the parameter to the END of the list. That reordering is silently destructive:
    /// <see cref="SetTrainableParameters"/> pairs the incoming list with <c>_registeredTensors</c>
    /// BY INDEX against the order <see cref="GetTrainableParameters"/> returns, so a layer whose
    /// registration order no longer matches its field order gets its parameters transposed on the
    /// next copy-on-write clone — a DenseLayer would receive its biases as weights.
    /// </para>
    /// <para>
    /// Rebinding a field without calling this leaves the engine holding a persistent handle on a
    /// tensor no forward reads: on a GPU engine the live weights are never marked persistent,
    /// disposal unregisters the wrong tensor, and the dead one stays reachable for the layer's
    /// lifetime.
    /// </para>
    /// </remarks>
    protected bool ReplaceTrainableParameter(
        Tensor<T> existing, Tensor<T> replacement, PersistentTensorRole role)
    {
        if (existing is null || replacement is null || ReferenceEquals(existing, replacement))
            return false;

        for (int i = 0; i < _registeredTensors.Count; i++)
        {
            if (!ReferenceEquals(_registeredTensors[i], existing))
                continue;

            Engine.UnregisterPersistentTensor(existing);
            Engine.RegisterPersistentTensor(replacement, role);
            _registeredTensors[i] = replacement;
            _registeredTensorRoles[i] = role;
            _cachedParameterCount = -1;
            InvalidateDerivedParameterCaches();
            BumpParameterEpoch();
            return true;
        }

        return false;
    }

    /// <summary>
    /// Registers a child layer for automatic discovery by the recursive parameter collection system.
    /// This is the equivalent of assigning an <c>nn.Module</c> as an attribute in PyTorch —
    /// the framework automatically discovers it via <see cref="GetSubLayers"/>.
    /// </summary>
    /// <param name="subLayer">The child layer to register.</param>
    /// <remarks>
    /// <para>
    /// Call this in the constructor for each sub-layer your composite layer contains.
    /// The gradient tape training system will recursively walk these sub-layers to discover
    /// all trainable parameters without requiring manual <c>ITrainableLayer</c> overrides.
    /// </para>
    /// <para><b>For Beginners:</b> If your layer contains other layers inside it (like a
    /// Transformer block containing Attention + FeedForward layers), call this method for
    /// each inner layer. The training system will automatically find all the weights inside
    /// those inner layers and include them in training.</para>
    /// </remarks>
    /// <summary>
    /// Marks a registered sub-layer's parameters as FROZEN: they stay out of this layer's
    /// ParameterCount, GetParameters and SetParameters, while the child itself keeps taking part in
    /// Forward, training-mode propagation and serialization layout.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the parameter-surface half of what PyTorch spells <c>requires_grad = False</c>. A
    /// LoRA adapter is the motivating case: it wraps a pretrained layer, trains only the low-rank
    /// update, and must NOT hand the frozen base weights to an optimizer -- but it still runs that
    /// base layer on every forward, so it cannot simply drop the child.
    /// </para>
    /// <para>
    /// Freezing is expressed HERE rather than by declining to register the child, because the
    /// parameter generator treats the discovered sub-layer set as authoritative under
    /// <c>[AutoParameters]</c>. Conditional registration would fight the generator; this composes
    /// with it, so a wrapper states the fact once and its ParameterCount, vector and restore all
    /// follow from the same fold.
    /// </para>
    /// <para>
    /// Frozen children still appear in the serialized parameter LAYOUT. The layout carries shapes,
    /// not values, and it is walked positionally against <see cref="GetSubLayers"/> -- skipping
    /// entries on one side only would misalign a v5 checkpoint against its own children.
    /// </para>
    /// <para><b>For Beginners:</b> this says "keep using this part, but don't train it".</para>
    /// </remarks>
    /// <param name="subLayer">The child to freeze. Null and unregistered children are ignored.</param>
    protected void FreezeSubLayerParameters(ILayer<T>? subLayer)
    {
        if (subLayer is null) return;
        _frozenSubLayers ??= new List<ILayer<T>>();
        for (int i = 0; i < _frozenSubLayers.Count; i++)
            if (ReferenceEquals(_frozenSubLayers[i], subLayer))
                return;
        _frozenSubLayers.Add(subLayer);
        _cachedParameterCount = -1;
        BumpParameterEpoch();
    }

    /// <summary>
    /// Reverses <see cref="FreezeSubLayerParameters"/>, returning the child's parameters to this
    /// layer's surface.
    /// </summary>
    /// <param name="subLayer">The child to unfreeze. Null and non-frozen children are ignored.</param>
    protected void UnfreezeSubLayerParameters(ILayer<T>? subLayer)
    {
        if (subLayer is null || _frozenSubLayers is null) return;
        for (int i = 0; i < _frozenSubLayers.Count; i++)
        {
            if (ReferenceEquals(_frozenSubLayers[i], subLayer))
            {
                _frozenSubLayers.RemoveAt(i);
                _cachedParameterCount = -1;
                BumpParameterEpoch();
                return;
            }
        }
    }

    /// <summary>
    /// True when <paramref name="subLayer"/> has been frozen via
    /// <see cref="FreezeSubLayerParameters"/> and so contributes nothing to this layer's parameters.
    /// </summary>
    protected internal bool IsSubLayerParameterFrozen(ILayer<T>? subLayer)
    {
        if (subLayer is null || _frozenSubLayers is null) return false;
        for (int i = 0; i < _frozenSubLayers.Count; i++)
            if (ReferenceEquals(_frozenSubLayers[i], subLayer))
                return true;
        return false;
    }

    /// <summary>
    /// True when <paramref name="child"/> is a sub-layer of <paramref name="parent"/> frozen with
    /// <see cref="FreezeSubLayerParameters"/>: the walks that collect what an optimizer updates skip it, as they skip
    /// it in <see cref="ParameterCount"/>.
    /// </summary>
    internal static bool IsFrozenChildOf(ILayer<T> parent, ILayer<T>? child)
        => parent is LayerBase<T> owner && owner.IsSubLayerParameterFrozen(child);

    /// <summary>
    /// True when training must leave this layer's OWN weights alone. Unlike
    /// <see cref="FreezeSubLayerParameters"/>, the weights stay counted, saved and cloned, and the layer's children are
    /// not affected: a decoder block's attention keeps its weights frozen while the adapters inside it learn.
    /// </summary>
    internal bool OwnParametersFrozen { get; private set; }

    /// <summary>Sets <see cref="OwnParametersFrozen"/>.</summary>
    internal void SetOwnParametersFrozen(bool frozen)
    {
        if (OwnParametersFrozen == frozen) return;
        OwnParametersFrozen = frozen;
        BumpParameterEpoch();
    }

    /// <summary>Sets <see cref="OwnParametersFrozen"/> on this layer and everything inside it.</summary>
    internal void SetAllParametersFrozen(bool frozen)
    {
        SetOwnParametersFrozen(frozen);
        foreach (var child in GetSubLayers())
            (child as LayerBase<T>)?.SetAllParametersFrozen(frozen);
    }

    /// <summary>
    /// Refuses a replacement for a projection whose sizes do not fit. A replacement that learns its sizes from its first
    /// input is first given the shape this projection reads ([1, inputs]); one whose sizes are still unknown is refused,
    /// since nothing could tell whether it fits before it runs.
    /// </summary>
    private protected static void RequireWidths(LayerBase<T> replacement, int inputs, int outputs)
    {
        var (read, given) = LastWidths(replacement);
        if (read <= 0 || given <= 0)
        {
            try
            {
                replacement.ResolveFromShape(new[] { 1, inputs });
            }
            catch (Exception ex) when (ex is not OutOfMemoryException and not OperationCanceledException)
            {
                throw new ArgumentException($"The replacement cannot read the {inputs} values this projection reads.", nameof(replacement), ex);
            }

            (read, given) = LastWidths(replacement);
        }

        if (read != inputs || given != outputs)
            throw new ArgumentException($"The replacement maps {read} values to {given}, and this projection maps {inputs} to {outputs}.", nameof(replacement));
    }

    private static (int Read, int Given) LastWidths(LayerBase<T> layer)
    {
        int[] reads = layer.GetInputShape(), gives = layer.GetOutputShape();
        return (reads.Length > 0 ? reads[reads.Length - 1] : -1, gives.Length > 0 ? gives[gives.Length - 1] : -1);
    }

    /// <summary>
    /// Writes everything needed to rebuild <paramref name="layer"/>, a replaceable layer inside this one, under
    /// <paramref name="prefix"/>: its type, its shapes and its own metadata.
    /// </summary>
    private protected static void WriteNestedLayerMetadata(Dictionary<string, string> metadata, string prefix, LayerBase<T> layer)
    {
        foreach (var kv in layer.GetMetadata())
            metadata[prefix + kv.Key] = kv.Value;
        metadata[prefix + "LayerType"] = layer.GetType().Name;
        metadata[prefix + "InputShape"] = string.Join(",", layer.GetInputShape());
        metadata[prefix + "OutputShape"] = string.Join(",", layer.GetOutputShape());
    }

    /// <summary>The metadata key for <see cref="OwnParametersFrozen"/>.</summary>
    internal const string FrozenMetadataKey = "OwnParametersFrozen";

    /// <summary>
    /// The metadata key for the layers inside this one whose own weights are frozen: each by its position among its parent's
    /// children, and its parent's before it ("0,1.2"). An adapted block has frozen weights and trainable adapters, so the
    /// block's own flag does not tell.
    /// </summary>
    internal const string FrozenInsideMetadataKey = "FrozenInside";

    // Frozen children a saved model names that this layer has not created yet.
    private List<string>? _frozenInsideToRestore;

    // Reads the children already registered: a layer that has not registered any has frozen none.
    private static void AddFrozenInside(LayerBase<T> layer, string prefix, List<string> paths)
    {
        for (int i = 0; i < layer._registeredSubLayers.Count; i++)
        {
            if (layer._registeredSubLayers[i] is not LayerBase<T> child) continue;
            string path = prefix + i.ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (child.OwnParametersFrozen) paths.Add(path);
            AddFrozenInside(child, path + ".", paths);
        }
    }

    /// <summary>Freezes what <see cref="FrozenInsideMetadataKey"/> names; a child created later is frozen when it registers.</summary>
    internal void RestoreFrozenInside(IEnumerable<string> paths)
    {
        _frozenInsideToRestore = paths.ToList();
        var children = GetSubLayers();
        for (int i = 0; i < children.Count; i++) RestoreFrozenChild(i, children[i]);
    }

    private void RestoreFrozenChild(int index, ILayer<T> child)
    {
        if (_frozenInsideToRestore is null || child is not LayerBase<T> layer) return;
        string own = index.ToString(System.Globalization.CultureInfo.InvariantCulture), inside = own + ".";
        if (_frozenInsideToRestore.Remove(own)) layer.SetOwnParametersFrozen(true);
        var below = _frozenInsideToRestore.FindAll(path => path.StartsWith(inside, StringComparison.Ordinal));
        _frozenInsideToRestore.RemoveAll(below.Contains);
        if (_frozenInsideToRestore.Count == 0) _frozenInsideToRestore = null;
        if (below.Count > 0) layer.RestoreFrozenInside(below.ConvertAll(path => path.Substring(inside.Length)));
    }

    /// <summary>
    /// Children whose parameters are excluded from this layer's surface. Null until something is
    /// frozen, which is the overwhelmingly common case -- the parameter walks pay one null check.
    /// </summary>
    private List<ILayer<T>>? _frozenSubLayers;

    protected void RegisterSubLayer(ILayer<T> subLayer)
    {
        if (subLayer is null)
            throw new ArgumentNullException(nameof(subLayer));
        // Registration is identity-based and idempotent. Composite layers may
        // register children explicitly in their constructor while the source
        // generator's EnsureSubLayersRegistered() discovers the same fields
        // during lazy shape resolution. Appending both copies makes recursive
        // parameter/training walks visit every child twice after deserialization.
        for (int i = 0; i < _registeredSubLayers.Count; i++)
        {
            if (ReferenceEquals(_registeredSubLayers[i], subLayer))
                return;
        }
        _registeredSubLayers.Add(subLayer);
        if (_frozenInsideToRestore is not null) RestoreFrozenChild(_registeredSubLayers.Count - 1, subLayer);
        // A frozen layer may create a child in its first forward, after the freezing went through its children.
        if (OwnParametersFrozen && subLayer is LayerBase<T> created) LoRA.LoRAAdapterSlots.FreezeAllButAdapters(created);

        // A lazy composite can create children during its first Forward, after its parent network
        // already enabled streaming. Inherit the allocation mode immediately; otherwise the child
        // allocates its real weights on the ordinary GC heap and a foundation model retains every
        // block despite the outer layer reporting that streaming is active.
        if (subLayer is LayerBase<T> childLayer)
            childLayer.SetStreamingAllocatorRecursively(UseStreamingAllocator);

        // Lazy composite layers can create children during their first
        // Forward, after the parent has already been switched to evaluation
        // mode. A newly constructed child otherwise keeps its default training
        // mode until the next model-level SetTrainingMode call, making the
        // first prediction use a different execution path from later calls.
        // Inherit the parent's current mode at registration so the entire
        // composite has one consistent state immediately.
        subLayer.SetTrainingMode(IsTrainingMode);

        // A child a lazy composite creates after construction (BottleneckBlock's projection shortcut, built on the
        // first Forward) is outside every seed scope and missed PropagateSeedToSubLayers, so it initialised from the
        // process-shared stream and two identically seeded models differed in exactly those layers. An unseeded child
        // of a seeded parent takes the seed PropagateSeedToSubLayers hands the child at its registration position. A
        // child that already has a seed keeps it, so eagerly built children are unchanged.
        // A child built during the first forward is late even when it HAS a seed: the construction scope stays armed
        // on the thread after a model is built, so the child drew whatever that scope held at the time -- a seed that
        // depends on what else ran on the thread (two identically seeded models differed in exactly their projection
        // shortcuts). Such a scope-drawn seed is replaced; one the child was given outright is kept.
        if (RandomSeed is int parentSeed && subLayer is LayerBase<T> lateChild
            && (lateChild.RandomSeed is null || (_resolvingOnFirstForward && lateChild.RandomSeedCameFromConstructionScope)))
        {
            var subSeedRng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(parentSeed);
            int childSeed = 0;
            for (int i = 0; i < _registeredSubLayers.Count; i++)
                childSeed = subSeedRng.Next();
            lateChild.AssignInheritedSeed(childSeed);
        }

        if (_resolvingOnFirstForward && subLayer is LayerBase<T> builtLate)
            builtLate.TakesSeedFromParentOnly = true;

        // Sub-layer's ParameterCount contributes to ours; invalidate the
        // cache so the next query picks up the addition.
        _cachedParameterCount = -1;
        BumpParameterEpoch();
    }

    /// <summary>
    /// Removes a previously registered sub-layer. Used when a sub-layer is dynamically
    /// replaced after construction (e.g., positional encoding reconfiguration).
    /// </summary>
    protected bool UnregisterSubLayer(ILayer<T> subLayer)
    {
        return _registeredSubLayers.Remove(subLayer);
    }

    /// <summary>
    /// Registers a non-trainable persistent tensor (buffer) with this layer.
    /// Buffers are included in model serialization and GPU persistence but are NOT
    /// returned by <see cref="GetTrainableParameters"/> — they are not passed to the
    /// optimizer or tracked by the gradient tape during training.
    /// </summary>
    /// <param name="tensor">The tensor to register as a buffer.</param>
    /// <param name="name">A unique name for this buffer within the layer, used for
    /// serialization and diagnostics (e.g., "running_mean", "positional_encoding").</param>
    /// <param name="role">The GPU persistence role hint. Defaults to
    /// <see cref="PersistentTensorRole.Constant"/> for non-trainable state.</param>
    /// <remarks>
    /// <para>
    /// This is the equivalent of PyTorch's <c>nn.Module.register_buffer(name, tensor)</c>.
    /// Use this for:
    /// <list type="bullet">
    /// <item>Running statistics (BatchNorm mean/variance)</item>
    /// <item>Precomputed constants (positional encodings, frequency tables)</item>
    /// <item>Non-gradient-based learned state (Hebbian/STDP connection weights)</item>
    /// <item>Cached computations that should persist across forward passes</item>
    /// </list>
    /// </para>
    /// <para><b>Difference from RegisterTrainableParameter:</b>
    /// <list type="bullet">
    /// <item>Parameters: trained by optimizer via gradient tape, included in GetTrainableParameters</item>
    /// <item>Buffers: NOT trained, NOT in GetTrainableParameters, but serialized and GPU-persistent</item>
    /// </list>
    /// </para>
    /// <para><b>For Beginners:</b> Some tensors in a layer need to be saved with the model
    /// and kept on the GPU, but they aren't weights that the optimizer adjusts during training.
    /// For example, BatchNorm keeps a running average of the data it's seen — this average
    /// needs to be saved and loaded with the model, but it's not something the optimizer
    /// should try to change. Use RegisterBuffer for these kinds of tensors.</para>
    /// </remarks>
    /// <summary>
    /// Assigns a restored buffer to the member that registers it, when the layer has no live tensor
    /// under that name yet.
    /// </summary>
    /// <param name="name">The registered buffer name, as written by the serializer.</param>
    /// <param name="tensor">The tensor rebuilt from the payload.</param>
    /// <returns><see langword="true"/> when a member accepted it.</returns>
    /// <remarks>
    /// <para>
    /// Registering a tensor is not the same as installing it. The generated
    /// <c>EnsureBuffersRegistered</c> reads each buffer OUT of its field, so a registration that
    /// does not also write the field leaves the layer computing with whatever the field still holds
    /// -- usually <see langword="null"/>. Only the generator knows which field a name belongs to,
    /// so the mapping is emitted rather than reflected over: a name typo then fails to compile
    /// instead of silently restoring nothing.
    /// </para>
    /// <para>
    /// The base returns <see langword="false"/>, which preserves the previous behaviour for any
    /// layer that has no generated map -- an unknown name is skipped, never guessed at.
    /// </para>
    /// </remarks>
    protected virtual bool TryRestoreBufferField(string name, Tensor<T> tensor) => false;

    /// <summary>
    /// Reports whether <see cref="TryRestoreBufferField"/> can rebind the named generated buffer.
    /// </summary>
    /// <remarks>
    /// Clone preflight must prove the complete persistent-state graph is adoptable before it shares
    /// any trainable tensors. The generator emits this from the same name-to-field map as the restore
    /// method, keeping the capability check side-effect free and preventing a half-mutated clone.
    /// </remarks>
    protected virtual bool CanRestoreBufferField(string name) => false;

    /// <summary>
    /// Installs a buffer into the member that owns it and registers it, for callers outside the
    /// layer such as the clone path.
    /// </summary>
    /// <returns><see langword="true"/> when a member accepted it.</returns>
    internal bool InstallRestoredBuffer(string name, Tensor<T> tensor)
    {
        if (tensor is null || string.IsNullOrWhiteSpace(name)) return false;

        // TryRestoreBufferField registers under the member's own state role. Registering here would
        // take RegisterBuffer's default and turn an input-sized slot back into a counted one.
        return TryRestoreBufferField(name, tensor);
    }

    /// <summary>Checks whether every registered source buffer can be installed without mutation.</summary>
    internal bool CanAdoptRegisteredBuffersFrom(LayerBase<T> source)
        => CanAdoptRegisteredBuffersFrom(source, out _);

    /// <summary>Checks buffer adoption and describes the first structural mismatch.</summary>
    internal bool CanAdoptRegisteredBuffersFrom(LayerBase<T> source, out string mismatch)
    {
        if (source is null)
        {
            mismatch = "source layer is null";
            return false;
        }

        var sourceBuffers = source.GetRegisteredBufferState();
        var destinationBuffers = GetRegisteredBufferState();
        var destinationByName = new Dictionary<string, Tensor<T>>(StringComparer.Ordinal);
        for (int i = 0; i < destinationBuffers.Count; i++)
            destinationByName[destinationBuffers[i].Name] = destinationBuffers[i].Tensor;

        var sourceNames = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < sourceBuffers.Count; i++)
        {
            var entry = sourceBuffers[i];
            sourceNames.Add(entry.Name);
            if (destinationByName.TryGetValue(entry.Name, out var existing)
                && ShapesMatch(existing.Shape, entry.Tensor.Shape))
                continue;
            if (!CanRestoreBufferField(entry.Name))
            {
                string destinationShape = destinationByName.TryGetValue(entry.Name, out var current)
                    ? DescribeTensorShape(current.Shape)
                    : "<missing>";
                mismatch = $"buffer '{entry.Name}' source shape={DescribeTensorShape(entry.Tensor.Shape)}, "
                           + $"clone shape={destinationShape}, and the field cannot be rebound";
                return false;
            }
        }

        // A freshly reconstructed clone may not invent persistent state that is absent from the
        // source. Input-sized state is still persistent clone state, so it follows the same rule.
        for (int i = 0; i < destinationBuffers.Count; i++)
            if (!sourceNames.Contains(destinationBuffers[i].Name))
            {
                mismatch = $"clone has extra buffer '{destinationBuffers[i].Name}' "
                           + $"with shape {DescribeTensorShape(destinationBuffers[i].Tensor.Shape)}";
                return false;
            }

        mismatch = string.Empty;
        return true;
    }

    /// <summary>Installs all registered buffers using copy-on-write storage where rebinding is possible.</summary>
    internal void AdoptRegisteredBuffersFrom(LayerBase<T> source)
    {
        if (!CanAdoptRegisteredBuffersFrom(source))
            throw new InvalidOperationException(
                $"{GetType().Name} cannot adopt the registered-buffer layout of {source.GetType().Name}.");

        var destinationBuffers = GetRegisteredBuffers().ToDictionary(
            entry => entry.Name,
            entry => entry.Tensor,
            StringComparer.Ordinal);
        var sourceBuffers = source.GetRegisteredBufferState();
        for (int i = 0; i < sourceBuffers.Count; i++)
        {
            var entry = sourceBuffers[i];
            if (destinationBuffers.TryGetValue(entry.Name, out var existingPeer)
                && AiDotNet.Helpers.CopyOnWriteCloneHelper.AreLiveCowPeers(entry.Tensor, existingPeer))
            {
                continue;
            }

            var shared = AiDotNet.Helpers.CopyOnWriteCloneHelper.ShareTensor(entry.Tensor);
            if (InstallRestoredBuffer(entry.Name, shared)) continue;

            // Readonly generated buffers cannot be rebound, but preflight proved their existing
            // tensor has the exact source shape. Copying into it preserves independence and state.
            var existing = destinationBuffers[entry.Name];
            Engine.TensorCopy(entry.Tensor, existing);
        }
    }

    private static bool ShapesMatch(TensorShape left, TensorShape right)
    {
        if (left.Length != right.Length) return false;
        for (int i = 0; i < left.Length; i++)
            if (left[i] != right[i]) return false;
        return true;
    }

    private static string DescribeTensorShape(TensorShape shape)
        => $"[{string.Join(",", shape.ToArray())}]";

    protected void RegisterBuffer(
        Tensor<T> tensor,
        string name,
        PersistentTensorRole role = PersistentTensorRole.Constant,
        ParameterSlotRole stateRole = ParameterSlotRole.Buffer)
    {
        if (tensor is null)
            throw new ArgumentNullException(nameof(tensor));
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Buffer name must not be empty.", nameof(name));

        // Registered state lives as long as the layer. A lazily built buffer is often created on the device during
        // the first forward, inside a TensorScope that frees every GPU result it saw created when it ends (a compiled
        // step's sizing forward, a detached GAN forward); hand it back to its own lifetime so no open scope frees it.
        // Only while a scope is open: with none there is nothing to detach from, and detaching anyway changed how a
        // traced step's running-statistic update was signed, so compiled closure replay refused it (MegaTTS2).
        if (AiDotNet.Tensors.Engines.TensorScope.Current is not null)
            AiDotNet.Tensors.Engines.TensorScope.Detach(tensor);

        lock (_bufferRegistrationLock)
        {
            if (_disposed)
                throw new ObjectDisposedException(GetType().Name,
                    $"Cannot register persistent state '{name}' after the layer was disposed.");

            // Name is the stable identity within a layer. Lazy materialization and restore may
            // replace its tensor, but may never silently change what kind of state that identity
            // represents.
            for (int i = 0; i < _registeredBuffers.Count; i++)
            {
                var existing = _registeredBuffers[i];
                if (!string.Equals(existing.Name, name, StringComparison.Ordinal))
                    continue;

                if (existing.PersistenceRole != role || existing.StateRole != stateRole)
                {
                    throw new InvalidOperationException(
                        $"Persistent state '{name}' is already registered with roles "
                        + $"({existing.PersistenceRole}, {existing.StateRole}) and cannot also use "
                        + $"({role}, {stateRole}). Give structurally different state a unique stable name.");
                }

                if (ReferenceEquals(existing.Tensor, tensor))
                    return;

                // Publish the replacement to the engine before retiring the previous tensor. If
                // registration fails, the canonical entry and previous engine registration remain
                // untouched.
                Engine.RegisterPersistentTensor(tensor, role);
                try
                {
                    Engine.UnregisterPersistentTensor(existing.Tensor);
                }
                catch
                {
                    Engine.UnregisterPersistentTensor(tensor);
                    throw;
                }

                existing.Tensor = tensor;
                BumpParameterEpoch();
                return;
            }

            Engine.RegisterPersistentTensor(tensor, role);
            try
            {
                _registeredBuffers.Add(new BufferRegistration(name, tensor, role, stateRole));
            }
            catch
            {
                Engine.UnregisterPersistentTensor(tensor);
                throw;
            }
            BumpParameterEpoch();
        }
    }

    private ParameterSlotRole GetRegisteredBufferStateRole(string name)
    {
        lock (_bufferRegistrationLock)
        {
            for (int i = 0; i < _registeredBuffers.Count; i++)
                if (string.Equals(_registeredBuffers[i].Name, name, StringComparison.Ordinal))
                    return _registeredBuffers[i].StateRole;
            return ParameterSlotRole.Buffer;
        }
    }

    /// <summary>
    /// Gets all registered buffers (non-trainable persistent tensors) for this layer.
    /// Used by serialization and model state management.
    /// </summary>
    /// <returns>Read-only list of (name, tensor) pairs for all registered buffers.</returns>
    /// <remarks>
    /// Virtual so the generator can override it to register [Buffer] fields lazily on first access,
    /// the same shape as EnsureSubLayersRegistered. Registering in a constructor is deliberately
    /// avoided: it puts tensors in front of the pre-step buffer-view walk beside the parent that
    /// already handles them, which silently breaks training.
    /// </remarks>
    public virtual IReadOnlyList<(string Name, Tensor<T> Tensor)> GetRegisteredBuffers()
    {
        lock (_bufferRegistrationLock)
        {
            var snapshot = new (string Name, Tensor<T> Tensor)[_registeredBuffers.Count];
            for (int i = 0; i < _registeredBuffers.Count; i++)
                snapshot[i] = (_registeredBuffers[i].Name, _registeredBuffers[i].Tensor);
            return snapshot;
        }
    }

    /// <summary>
    /// Takes a role-aware snapshot of registered non-trainable state for the common clone path.
    /// </summary>
    /// <remarks>
    /// The public buffer view intentionally exposes only names and tensors. Cloning additionally
    /// needs the persistence role so <see cref="CloneOptions.IncludeBuffers"/> and
    /// <see cref="CloneOptions.IncludeOptimizerState"/> remain independent switches instead of
    /// both copying every registered value.
    /// </remarks>
    internal IReadOnlyList<(
        string Name,
        Tensor<T> Tensor,
        PersistentTensorRole PersistenceRole,
        ParameterSlotRole StateRole)> GetRegisteredBufferState()
    {
        // Allow generated overrides to perform their lazy registration before taking the snapshot.
        _ = GetRegisteredBuffers();

        lock (_bufferRegistrationLock)
        {
            var snapshot = new (
                string Name,
                Tensor<T> Tensor,
                PersistentTensorRole PersistenceRole,
                ParameterSlotRole StateRole)[_registeredBuffers.Count];
            for (int i = 0; i < _registeredBuffers.Count; i++)
            {
                var entry = _registeredBuffers[i];
                snapshot[i] = (entry.Name, entry.Tensor, entry.PersistenceRole, entry.StateRole);
            }

            return snapshot;
        }
    }

    #region ITrainableLayer<T> Implementation

    /// <summary>
    /// Returns all trainable parameter tensors registered via <see cref="RegisterTrainableParameter"/>.
    /// This is the automatic implementation — layers that register their parameters in the constructor
    /// get tape-based training support with zero additional code.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Layers that need custom parameter ordering or conditional parameters can override this method.
    /// For most layers, the automatic registration is sufficient.
    /// </para>
    /// </remarks>
    public virtual IReadOnlyList<Tensor<T>> GetTrainableParameters() => _registeredTensors;

    private static long s_learningRatePolicyEpoch;

    /// <summary>
    /// Process-wide epoch incremented whenever any layer changes <see cref="LearningRateScale"/> or
    /// <see cref="MaxLearningRate"/>, letting <c>GradientBasedOptimizerBase</c> skip recursive layer-group
    /// walks in O(1) when no per-layer learning-rate policy has changed.
    /// </summary>
    internal static long LearningRatePolicyEpoch =>
        System.Threading.Interlocked.Read(ref s_learningRatePolicyEpoch);

    /// <summary>
    /// Multiplies the optimizer's learning rate for this layer's own trainable parameters.
    /// </summary>
    /// <remarks>
    /// The per-parameter-group learning rate of PyTorch's <c>param_groups</c>. Papers routinely train
    /// some parameters at a different rate from the rest - S4 caps its HiPPO state-space parameters
    /// (Gu et al. 2022, Sec. 4) - and one optimizer over the whole model cannot express that otherwise.
    /// Applies to this layer's parameters and its sublayers', unless a sublayer declares its own. Default 1.
    /// </remarks>
    public double LearningRateScale
    {
        get => _learningRateScale;
        set
        {
            if (!(value > 0) || double.IsInfinity(value))
                throw new ArgumentOutOfRangeException(nameof(value), "A learning rate scale must be positive and finite.");
            if (_learningRateScale != value)
            {
                _learningRateScale = value;
                System.Threading.Interlocked.Increment(ref s_learningRatePolicyEpoch);
            }
        }
    }

    private double _learningRateScale = 1.0;

    /// <summary>
    /// The largest learning rate the optimizer may apply to this layer's own trainable parameters, or null for none.
    /// </summary>
    /// <remarks>Combined with <see cref="LearningRateScale"/>: the effective rate is the smaller of the two.</remarks>
    public double? MaxLearningRate
    {
        get => _maxLearningRate;
        set
        {
            if (value is { } cap && (!(cap > 0) || double.IsInfinity(cap)))
                throw new ArgumentOutOfRangeException(nameof(value), "A maximum learning rate must be positive and finite.");
            if (_maxLearningRate != value)
            {
                _maxLearningRate = value;
                System.Threading.Interlocked.Increment(ref s_learningRatePolicyEpoch);
            }
        }
    }

    private double? _maxLearningRate;

    /// <summary>
    /// Learning-rate factors for slices of this layer's OWN flat parameter vector (offset and length into
    /// <see cref="GetParameters"/>), applied on top of <see cref="LearningRateScale"/>; null for none.
    /// </summary>
    /// <remarks>
    /// The per-tensor form of PyTorch's <c>param_groups</c>, for layers whose tensors need different rates
    /// (LoRA+ trains the B factor at <c>ratio x</c> the rate of A; Hayou et al. 2024). A layer that returns
    /// segments must call <see cref="NoteLearningRatePolicyChanged"/> whenever they change.
    /// </remarks>
    internal virtual IReadOnlyList<(int Offset, int Length, double Factor)>? OwnParameterLearningRateSegments => null;

    /// <summary>
    /// Learning-rate caps for slices of this layer's OWN flat parameter vector (offset and length into
    /// <see cref="GetParameters"/>); null for none.
    /// </summary>
    /// <remarks>
    /// The per-tensor form of <see cref="MaxLearningRate"/>, for layers where only some tensors are capped (S4 caps
    /// its state space parameters A, B and dt at 0.001 while C, D and the projections train at the model rate; Gu et
    /// al. 2022, Sec. 4). A layer that returns caps must call <see cref="NoteLearningRatePolicyChanged"/> whenever
    /// they change.
    /// </remarks>
    internal virtual IReadOnlyList<(int Offset, int Length, double MaxLearningRate)>? OwnParameterMaxLearningRates => null;

    /// <summary>
    /// Runs after every successful optimizer step of the network that holds this layer, for a layer whose parameters
    /// must stay in a set the optimizer does not know about (S4 keeps its state matrix stable). By default it reaches the
    /// child layers the step trained; an override constrains the layer's own parameters.
    /// </summary>
    internal virtual void ConstrainParametersAfterOptimizerStep()
    {
        foreach (var child in GetSubLayers())
            if (!IsFrozenChildOf(this, child)) (child as LayerBase<T>)?.ConstrainParametersAfterOptimizerStep();
    }

    /// <summary>
    /// Invalidates cached learning-rate policy walks after a change to <see cref="OwnParameterLearningRateSegments"/>.
    /// </summary>
    internal static void NoteLearningRatePolicyChanged() =>
        System.Threading.Interlocked.Increment(ref s_learningRatePolicyEpoch);

    /// <summary>Whether this layer declares any learning-rate policy of its own (scale, cap, segments or segment caps).</summary>
    internal bool DeclaresLearningRatePolicy =>
        _learningRateScale != 1.0 || _maxLearningRate.HasValue || OwnParameterLearningRateSegments is { Count: > 0 }
        || OwnParameterMaxLearningRates is { Count: > 0 };

    /// <summary>
    /// Whether this layer declares a rate that is not one constant factor per parameter tensor: a cap (its factor follows
    /// the schedule) or a rate for part of its parameters.
    /// </summary>
    internal bool DeclaresNonUniformLearningRatePolicy =>
        _maxLearningRate.HasValue || OwnParameterLearningRateSegments is { Count: > 0 }
        || OwnParameterMaxLearningRates is { Count: > 0 };

    /// <summary>
    /// Gets the number of tensors held by this layer's base registration list.
    /// </summary>
    /// <remarks>
    /// Source-generated parameter setters use this value to distinguish an already
    /// synchronized registry from lazy parameter fields that have not yet been
    /// registered. It intentionally does not call <see cref="GetTrainableParameters"/>,
    /// because generated overrides can expose field tensors before the base registry
    /// has been populated.
    /// </remarks>
    protected int RegisteredTrainableParameterCount => _registeredTensors.Count;

    /// <summary>
    /// Moves this layer's parameters and buffers (and, recursively, every registered sub-layer) to the given
    /// device — the layer-level equivalent of PyTorch's <c>module.to(device)</c>. Each persistent tensor is moved
    /// in place via <see cref="Tensor{T}.To(AiDotNet.Tensors.DeviceInfo)"/>, so subsequent ops on those tensors
    /// dispatch to that device. Deferred (zero-length, not-yet-materialized) parameters are skipped and move on
    /// first use. Returns this layer for fluent chaining.
    /// </summary>
    /// <param name="device">The target device (e.g. <c>DeviceInfo.Cuda(0)</c>, <c>DeviceInfo.OpenCL()</c>, <c>DeviceInfo.CPU</c>).</param>
    public virtual LayerBase<T> To(AiDotNet.Tensors.DeviceInfo device)
    {
        for (int i = 0; i < _registeredTensors.Count; i++)
        {
            var t = _registeredTensors[i];
            if (t is not null && t.Length > 0) t.To(device);
        }
        var registeredBuffers = GetRegisteredBuffers();
        for (int i = 0; i < registeredBuffers.Count; i++)
        {
            var t = registeredBuffers[i].Tensor;
            if (t is not null && t.Length > 0) t.To(device);
        }
        for (int i = 0; i < _registeredSubLayers.Count; i++)
            (_registeredSubLayers[i] as LayerBase<T>)?.To(device);
        return this;
    }

    /// <summary>
    /// Registers a single custom autograd node on the active gradient tape for a layer whose
    /// <see cref="Forward"/> is a manual (non-Engine-op) computation but which can supply a
    /// hand-written backward. This is the layer-level analog of PyTorch's
    /// <c>torch.autograd.Function</c>: the manual forward stays exactly as written (fast,
    /// paper-faithful) and the supplied <paramref name="backward"/> delegate becomes a node on
    /// the tape, so the layer's trainable parameters receive gradients under tape-based training
    /// even though no <see cref="IEngine"/> op recorded them.
    /// </summary>
    /// <param name="output">The tensor returned by the manual forward — becomes the node's output.</param>
    /// <param name="differentiableInputs">
    /// The differentiable inputs to the node, in a fixed order the <paramref name="backward"/>
    /// delegate mirrors. Conventionally <c>[layerInput, param0, param1, ...]</c> where the params
    /// are exactly <see cref="GetTrainableParameters"/>. Non-differentiable inputs are omitted.
    /// </param>
    /// <param name="backward">
    /// Given the gradient flowing into <paramref name="output"/>, returns the gradient w.r.t. each
    /// entry of <paramref name="differentiableInputs"/> in the same order (use <c>null</c> for an
    /// entry that receives no gradient). The hand-written gradient is taken as authoritative — it
    /// must match the manual forward (verified by the finite-difference invariant).
    /// </param>
    /// <returns><paramref name="output"/> unchanged, for fluent use as the Forward return value.</returns>
    /// <remarks>
    /// No-op when no tape is recording (eager inference), so this adds zero overhead off the tape.
    /// The node is recorded all-or-nothing: the layer's Forward must be wholly manual, otherwise
    /// any Engine ops it also ran would double-count against this node's hand-written gradient.
    /// </remarks>
    protected Tensor<T> RegisterManualBackwardNode(
        Tensor<T> output,
        Tensor<T>[] differentiableInputs,
        Func<Tensor<T>, Tensor<T>?[]> backward)
    {
        var tape = GradientTape<T>.Current;
        if (tape is null) return output;

        var entry = new TapeEntry<T>
        {
            OperationName = GetType().Name + ".ManualBackward",
            Output = output,
            InputCount = 0xFF,
            InputsOverflow = differentiableInputs,
            Backward = (gradOutput, inputs, _, _, eng, grads) =>
            {
                var inputGrads = backward(gradOutput);
                for (int i = 0; i < inputs.Length && i < inputGrads.Length; i++)
                {
                    var g = inputGrads[i];
                    if (g is null) continue;
                    if (grads.TryGetValue(inputs[i], out var existing))
                        eng.TensorAddInPlace(existing, g);
                    else
                        grads[inputs[i]] = g;
                }
            }
        };
        if (differentiableInputs.Length > 0) entry.Input0 = differentiableInputs[0];
        if (differentiableInputs.Length > 1) entry.Input1 = differentiableInputs[1];
        if (differentiableInputs.Length > 2) entry.Input2 = differentiableInputs[2];
        tape.Record(entry);
        return output;
    }

    [ThreadStatic]
    private static int t_installingFlatParameterBuffer;

    internal readonly struct FlatParameterBufferInstallScope : IDisposable
    {
        private readonly bool _entered;
        internal FlatParameterBufferInstallScope(bool enter)
        {
            _entered = enter;
            if (enter) t_installingFlatParameterBuffer++;
        }
        public void Dispose()
        {
            if (_entered && t_installingFlatParameterBuffer > 0)
                t_installingFlatParameterBuffer--;
        }
    }

    internal static FlatParameterBufferInstallScope EnterFlatParameterBufferInstallation()
        => new(enter: true);

    private sealed class NormalizedSliceEntry
    {
        public readonly Tensor<T> Standalone;
        public readonly int SourceVersion;
        public readonly int StandaloneVersion;

        public NormalizedSliceEntry(Tensor<T> standalone, int sourceVersion, int standaloneVersion)
        {
            Standalone = standalone;
            SourceVersion = sourceVersion;
            StandaloneVersion = standaloneVersion;
        }
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Tensor<T>, NormalizedSliceEntry>
        s_normalizedSlices = new();

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, System.Reflection.FieldInfo[]>
        s_readonlyTensorFieldsByType = new();

    private bool IsHeldByReadonlyField(Tensor<T> candidate)
    {
        var fields = s_readonlyTensorFieldsByType.GetOrAdd(GetType(), static layerType =>
        {
            var found = new List<System.Reflection.FieldInfo>();
            for (Type? t = layerType; t is not null && t != typeof(LayerBase<T>); t = t.BaseType)
            {
                var declared = t.GetFields(
                    System.Reflection.BindingFlags.Instance |
                    System.Reflection.BindingFlags.Public |
                    System.Reflection.BindingFlags.NonPublic |
                    System.Reflection.BindingFlags.DeclaredOnly);
                for (int i = 0; i < declared.Length; i++)
                {
                    if (declared[i].IsInitOnly && typeof(Tensor<T>).IsAssignableFrom(declared[i].FieldType))
                    {
                        found.Add(declared[i]);
                    }
                }
            }
            return found.Count == 0 ? Array.Empty<System.Reflection.FieldInfo>() : found.ToArray();
        });

        for (int i = 0; i < fields.Length; i++)
        {
            if (ReferenceEquals(fields[i].GetValue(this), candidate))
                return true;
        }
        return false;
    }

    private static bool SameParameterShape(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    private static bool SameSpanValues(ReadOnlySpan<T> left, ReadOnlySpan<T> right)
    {
        if (left.Length != right.Length) return false;
        var comparer = EqualityComparer<T>.Default;
        for (int i = 0; i < left.Length; i++)
        {
            if (!comparer.Equals(left[i], right[i]))
                return false;
        }
        return true;
    }

    private static Tensor<T> NormalizeSingleSlicedTensor(Tensor<T> tensor)
    {
        lock (s_normalizedSlices)
        {
            var contiguous = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var sourceSpan = contiguous.AsSpan().Slice(0, tensor.Length);
            if (s_normalizedSlices.TryGetValue(tensor, out var cached)
                && cached.SourceVersion == tensor.Version
                && cached.StandaloneVersion == cached.Standalone.Version
                && SameParameterShape(cached.Standalone._shape, tensor._shape)
                && SameSpanValues(cached.Standalone.AsSpan().Slice(0, cached.Standalone.Length), sourceSpan))
            {
                return cached.Standalone;
            }

            Tensor<T> standalone;
            if (contiguous._storageOffset == 0 && contiguous.DataVector.Length == contiguous.Length && !ReferenceEquals(contiguous, tensor))
            {
                standalone = contiguous;
            }
            else
            {
                standalone = new Tensor<T>((int[])tensor._shape.Clone());
                sourceSpan.CopyTo(standalone.AsWritableSpan());
            }

            s_normalizedSlices.Remove(tensor);
            s_normalizedSlices.Add(tensor, new NormalizedSliceEntry(standalone, tensor.Version, standalone.Version));
            return standalone;
        }
    }

    /// <summary>
    /// Materializes standalone contiguous <c>CoversWholeVector == true</c> (<c>_storageOffset == 0</c>) copies
    /// for non-shared sliced tensors when a flat <c>ParameterBuffer&lt;T&gt;</c> is not being installed,
    /// preserving reference identity across shared weight ties that install the same source slice.
    /// </summary>
    internal static IReadOnlyList<Tensor<T>> NormalizeIncomingTrainableParameters(IReadOnlyList<Tensor<T>> parameters)
        => NormalizeIncomingTrainableParametersCore(parameters, targetLayer: null);

    private IReadOnlyList<Tensor<T>> NormalizeIncomingTrainableParametersForLayer(IReadOnlyList<Tensor<T>> parameters)
        => NormalizeIncomingTrainableParametersCore(parameters, targetLayer: this);

    private static IReadOnlyList<Tensor<T>> NormalizeIncomingTrainableParametersCore(
        IReadOnlyList<Tensor<T>> parameters,
        LayerBase<T>? targetLayer)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (t_installingFlatParameterBuffer > 0 || parameters.Count == 0)
            return parameters;

        Tensor<T>[]? normalized = null;
        for (int i = 0; i < parameters.Count; i++)
        {
            var tensor = parameters[i] ?? throw new ArgumentNullException(nameof(parameters));
            if (tensor is SparseTensor<T>
                || tensor.IsCowShared
                || (tensor.IsContiguous && tensor._storageOffset == 0 && tensor.DataVector.Length == tensor.Length)
                || (targetLayer is not null && targetLayer.IsHeldByReadonlyField(tensor)))
            {
                if (normalized is not null)
                    normalized[i] = tensor;
                continue;
            }

            if (normalized is null)
            {
                normalized = new Tensor<T>[parameters.Count];
                for (int j = 0; j < i; j++)
                    normalized[j] = parameters[j];
            }

            normalized[i] = NormalizeSingleSlicedTensor(tensor);
        }

        return normalized ?? parameters;
    }

    /// <summary>
    /// Replaces this layer's trainable parameter tensors with the provided tensors.
    /// Used by <see cref="AiDotNet.Tensors.Engines.Autodiff.ParameterBuffer{T}"/> to replace
    /// independently-allocated tensors with views into a contiguous buffer.
    /// </summary>
    /// <param name="parameters">Replacement tensors in the same order as <see cref="GetTrainableParameters"/>.</param>
    /// <remarks>
    /// <para>
    /// The default implementation replaces tensors in the registered parameter list.
    /// Layers with private field references to their parameters should override this
    /// to also update those fields.
    /// </para>
    /// </remarks>
    public virtual void SetTrainableParameters(IReadOnlyList<Tensor<T>> parameters)
    {
        var incoming = parameters ?? throw new ArgumentNullException(nameof(parameters));
        parameters = NormalizeIncomingTrainableParametersForLayer(incoming);
        if (parameters.Count != _registeredTensors.Count)
        {
            // A count mismatch is not automatically an error: a caller may have asked
            // CanAdoptTrainableParametersWithoutMaterialization first and been told yes.
            // That predicate answers from the DECLARED shapes, which a lazy layer publishes
            // before it has allocated -- and registered -- anything, so a shape-deferred layer
            // legitimately arrives here with an empty registry and a full parameter list.
            //
            // Honour that answer instead of throwing over it. Before declared shapes existed the
            // predicate returned false for these layers and the copy-on-write clone path bailed
            // out to a materializing fallback, so this branch was unreachable; publishing shapes
            // made it reachable without giving it an implementation, which is why adoption failed
            // with "has 0 registered parameters but received N".
            //
            // Append rather than Register: declared parameters routinely share one role
            // (gamma and beta are both NormalizationParams), and replace-by-role would collapse
            // them to a single entry.
            if (CanAdoptTrainableParametersWithoutMaterialization(parameters))
            {
                if (!ReferenceEquals(parameters, incoming))
                {
                    RebindRuntimeParameterHandles(incoming, parameters);
                }

                var declared = DeclaredParameterShapes();
                ClearRegisteredParameters();
                for (int i = 0; i < parameters.Count; i++)
                    AppendTrainableParameter(parameters[i], declared[i].Role);

                AdoptTrainableParameterTensors(parameters);
                _cachedParameterCount = -1;
                InvalidateDerivedParameterCaches();
                BumpParameterEpoch();
                return;
            }

            throw new ArgumentException(
                $"{GetType().Name} has {_registeredTensors.Count} registered parameters but received {parameters.Count}.");
        }

        // Runtime-registered layers can keep their execution handles in fields or containers that
        // the generator cannot name. A common pattern is to allocate tensors in a loop, store them
        // in an array/dictionary, and register the loop local. In that case replacing only
        // _registeredTensors makes GetParameters report the new values while Forward continues to
        // read the old tensors. Copy-on-write cloning exposed this as a particularly deceptive
        // failure: source and clone parameter vectors were bit-identical, but their predictions
        // differed because the clone's execution field had never been rebound.
        //
        // Repoint every derived-class field/container entry that aliases an OLD registry tensor.
        // This is deliberately identity-based: unregistered buffers and external tensors are left
        // alone, and ordinary generated setters (which assign their fields before reaching here)
        // become a cheap no-op. Reflection is paid only at an explicit parameter-rebind boundary,
        // never during Forward.
        if (!ReferenceEquals(parameters, incoming))
        {
            RebindRuntimeParameterHandles(incoming, parameters);
        }
        RebindRuntimeParameterHandles(_registeredTensors, parameters);

        for (int i = 0; i < parameters.Count; i++)
            _registeredTensors[i] = parameters[i];

        // Runtime-registry layers can keep their execution handles in dictionaries or other
        // containers that the generator cannot rewrite. Give the same adoption hook used by the
        // declaration-driven path a chance to update those handles after the registry is rebound.
        AdoptTrainableParameterTensors(parameters);
        _cachedParameterCount = -1;
        InvalidateDerivedParameterCaches();
        BumpParameterEpoch();
    }

    /// <summary>
    /// Rebinds a legacy layer whose complete parameter order is exposed by an explicit
    /// <c>GetAllTensors()</c> convention consumed by source generation.
    /// </summary>
    /// <remarks>
    /// The convention supplies order; this shared boundary supplies the part a returned array
    /// cannot: replacing the tensor handles held in private fields, arrays, lists, or dictionaries
    /// and synchronizing the persistent engine registry. It is invoked only by generated setters.
    /// </remarks>
    protected void SetConventionEnumeratedTrainableParameters(
        IReadOnlyList<Tensor<T>> current,
        IReadOnlyList<Tensor<T>> parameters)
    {
        if (current is null) throw new ArgumentNullException(nameof(current));
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Count != current.Count)
        {
            throw new ArgumentException(
                $"{GetType().Name} exposes {current.Count} convention-enumerated parameters but received {parameters.Count}.",
                nameof(parameters));
        }

        var incoming = parameters;
        parameters = NormalizeIncomingTrainableParametersForLayer(incoming);

        var roles = new PersistentTensorRole[current.Count];
        for (int i = 0; i < current.Count; i++)
        {
            roles[i] = InferConventionParameterRole(current[i]);
            for (int registered = 0; registered < _registeredTensors.Count; registered++)
            {
                if (!ReferenceEquals(current[i], _registeredTensors[registered])) continue;
                roles[i] = _registeredTensorRoles[registered];
                break;
            }
        }

        if (!ReferenceEquals(parameters, incoming))
        {
            RebindRuntimeParameterHandles(incoming, parameters);
        }
        RebindRuntimeParameterHandles(current, parameters);
        ClearRegisteredParameters();
        for (int i = 0; i < parameters.Count; i++)
            AppendTrainableParameter(parameters[i], roles[i]);

        AdoptTrainableParameterTensors(parameters);
        MarkTrainableParametersRebound();
    }

    private PersistentTensorRole InferConventionParameterRole(Tensor<T> tensor)
    {
        for (Type? type = GetType(); type is not null && type != typeof(LayerBase<T>); type = type.BaseType)
        {
            var fields = type.GetFields(
                System.Reflection.BindingFlags.Instance |
                System.Reflection.BindingFlags.Public |
                System.Reflection.BindingFlags.NonPublic |
                System.Reflection.BindingFlags.DeclaredOnly);

            foreach (var field in fields)
            {
                object? value = field.GetValue(this);
                bool owns = ReferenceEquals(value, tensor);
                if (!owns && value is System.Collections.IDictionary dictionary)
                {
                    foreach (System.Collections.DictionaryEntry entry in dictionary)
                    {
                        if (!ReferenceEquals(entry.Value, tensor)) continue;
                        owns = true;
                        break;
                    }
                }
                else if (!owns && value is System.Collections.IEnumerable sequence && value is not string)
                {
                    foreach (object? item in sequence)
                    {
                        if (!ReferenceEquals(item, tensor)) continue;
                        owns = true;
                        break;
                    }
                }

                if (!owns) continue;
                string name = field.Name.ToLowerInvariant();
                if (name.Contains("bias") || name.Contains("beta"))
                    return PersistentTensorRole.Biases;
                if (name.Contains("embedding"))
                    return PersistentTensorRole.Embeddings;
                if (name.Contains("norm") || name.Contains("gamma"))
                    return PersistentTensorRole.NormalizationParams;
                if (name.Contains("scale"))
                    return PersistentTensorRole.ScaleParameters;
                return PersistentTensorRole.Weights;
            }
        }

        return PersistentTensorRole.Weights;
    }

    private void RebindRuntimeParameterHandles(
        IReadOnlyList<Tensor<T>> previous,
        IReadOnlyList<Tensor<T>> replacements)
    {
        if (previous.Count != replacements.Count || previous.Count == 0) return;

        Tensor<T>? ReplacementFor(object? candidate)
        {
            if (candidate is not Tensor<T> tensor) return null;
            for (int i = 0; i < previous.Count; i++)
                if (ReferenceEquals(tensor, previous[i])) return replacements[i];
            return null;
        }

        for (Type? type = GetType(); type is not null && type != typeof(LayerBase<T>); type = type.BaseType)
        {
            var fields = type.GetFields(
                System.Reflection.BindingFlags.Instance |
                System.Reflection.BindingFlags.Public |
                System.Reflection.BindingFlags.NonPublic |
                System.Reflection.BindingFlags.DeclaredOnly);

            foreach (var field in fields)
            {
                object? value = field.GetValue(this);
                if (value is Tensor<T>)
                {
                    var replacement = ReplacementFor(value);
                    if (replacement is not null && !field.IsInitOnly && field.FieldType.IsInstanceOfType(replacement))
                        field.SetValue(this, replacement);
                    continue;
                }

                if (value is System.Collections.IDictionary dictionary && !dictionary.IsReadOnly)
                {
                    var updates = new List<(object Key, Tensor<T> Value)>();
                    foreach (System.Collections.DictionaryEntry entry in dictionary)
                    {
                        var replacement = ReplacementFor(entry.Value);
                        if (replacement is not null && entry.Key is not null)
                            updates.Add((entry.Key, replacement));
                    }
                    foreach (var update in updates) dictionary[update.Key] = update.Value;
                    continue;
                }

                // System.Array implements IList, but the IList indexer is valid only for
                // one-dimensional arrays. Derived layers may legitimately keep rectangular
                // lookup tables (for example Swin's relative-position index) alongside tensor
                // arrays. Walk every array by its actual rank so merely rebinding parameters
                // cannot fail on unrelated multidimensional state.
                if (value is Array array)
                {
                    var indices = new int[array.Rank];
                    for (int dimension = 0; dimension < indices.Length; dimension++)
                        indices[dimension] = array.GetLowerBound(dimension);

                    for (long visited = 0; visited < array.LongLength; visited++)
                    {
                        var replacement = ReplacementFor(array.GetValue(indices));
                        if (replacement is not null)
                            array.SetValue(replacement, indices);

                        for (int dimension = indices.Length - 1; dimension >= 0; dimension--)
                        {
                            if (indices[dimension] < array.GetUpperBound(dimension))
                            {
                                indices[dimension]++;
                                break;
                            }

                            indices[dimension] = array.GetLowerBound(dimension);
                        }
                    }

                    continue;
                }

                if (value is System.Collections.IList list && !list.IsReadOnly)
                {
                    for (int i = 0; i < list.Count; i++)
                    {
                        var replacement = ReplacementFor(list[i]);
                        if (replacement is not null)
                            list[i] = replacement;
                    }
                }
            }
        }

    }

    /// <summary>
    /// Points this layer's own parameter fields at tensors adopted without materialization.
    /// </summary>
    /// <param name="parameters">
    /// The adopted tensors, in <see cref="DeclaredParameterShapes"/> order.
    /// </param>
    /// <remarks>
    /// Registering an adopted tensor updates the registry, but a layer that also holds its
    /// parameters in private fields would keep computing against the tensors it allocated for
    /// itself while the registry points somewhere else. Source-generated
    /// <c>SetTrainableParameters</c> overrides assign those fields directly; layers that reach
    /// the base setter instead override this hook. The default is a no-op, which is correct for
    /// layers whose only handle on a parameter IS its registry entry.
    /// </remarks>
    protected virtual void AdoptTrainableParameterTensors(IReadOnlyList<Tensor<T>> parameters)
    {
    }

    /// <summary>Whether the canonical dense-state restore can preserve this layer's setter contract.</summary>
    internal bool CanRestoreParameterChunksInPlace()
    {
        var type = GetType();
        if (type.GetMethod(nameof(GetParameters), Type.EmptyTypes)?.DeclaringType != typeof(LayerBase<T>)
            || type.GetMethod(nameof(SetParameters), new[] { typeof(Vector<T>) })?.DeclaringType != typeof(LayerBase<T>))
            return false;
        EnsureParametersMaterialized();
        foreach (var component in GetOrderedParameterComponents())
        {
            // These chunk payloads are projections, not writable live dense storage.
            if (component.LowPrecisionTensor is not null || component.Tensor is SparseTensor<T>) return false;
            if (component.Layer is { } child && !IsSubLayerParameterFrozen(child)
                && (child is not LayerBase<T> layer || !layer.CanRestoreParameterChunksInPlace())) return false;
        }
        return true;
    }

    internal static void NotifyParameterChunksRestored() => BumpParameterEpoch();

    internal bool TryRestoreParameterChunks(IReadOnlyList<Tensor<T>> sources)
    {
        if (!CanRestoreParameterChunksInPlace()) return false;
        var destinations = GetParameterStateChunks("$").ToArray();
        if (destinations.Length != sources.Count || destinations.Any(x => !x.IsWritableInPlace || !x.Tensor.IsContiguous || x.Tensor is SparseTensor<T>)) return false;
        for (int i = 0; i < destinations.Length; i++)
            if (sources[i].Length != destinations[i].Tensor.Length)
                throw new ArgumentException($"Parameter chunk {i} has an incompatible length.", nameof(sources));
        // Inputs may be live views of the destination, including reordered slots.
        var snapshot = AiDotNet.Training.TensorCheckpoint<T>.Capture(sources);
        for (int i = 0; i < destinations.Length; i++)
            AiDotNet.Training.TensorCheckpoint<T>.CopyValues(snapshot[i], destinations[i].Tensor);
        InvalidateDerivedParameterCaches();
        BumpParameterEpoch();
        return true;
    }

    /// <summary>
    /// Copies the values of <paramref name="sources"/> INTO this layer's existing trainable tensors,
    /// element for element, without rebinding or allocating — the allocation-free, aliasing-free
    /// counterpart to <see cref="SetTrainableParameters"/>. Foundation-scale chunked parameter
    /// streaming (#1624) uses this: rebinding (<see cref="SetTrainableParameters"/>) would alias a
    /// clone's weights onto the source's, whereas a span copy preserves each tensor's identity and
    /// storage so a clone stays independent. Each destination's persistent-tensor cache is invalidated
    /// so a GPU engine re-uploads the new values. Requires the layer to be materialized first
    /// (see <see cref="MaterializeParameters"/>); a length mismatch throws.
    /// </summary>
    internal virtual void CopyTrainableParametersFrom(IReadOnlyList<Tensor<T>> sources)
    {
        var dst = GetTrainableParameters();
        if (sources.Count != dst.Count)
            throw new ArgumentException(
                $"{GetType().Name} has {dst.Count} trainable tensors but received {sources.Count}.");
        for (int i = 0; i < dst.Count; i++)
        {
            if (sources[i].Length != dst[i].Length)
                throw new ArgumentException(
                    $"{GetType().Name} trainable tensor {i} has length {dst[i].Length} but received {sources[i].Length}.");
            AiDotNet.Training.TensorCheckpoint<T>.CopyValues(sources[i], dst[i]);
        }
        InvalidateDerivedParameterCaches();
        DerivedTensorCacheGeneration.NoteMutatedMany(dst);
    }

    /// <summary>
    /// Clears the registered trainable parameter list. Used by the source-generated
    /// <c>SetTrainableParameters</c> override to re-sync <c>_registeredTensors</c>
    /// after assigning new tensor views to the layer's fields. This ensures the
    /// runtime registration count matches the generator-discovered field count,
    /// which can differ when multiple parameters share the same
    /// <see cref="PersistentTensorRole"/> (e.g., MultiHeadAttentionLayer has 4
    /// Weights tensors that the replace-by-role logic in
    /// <see cref="RegisterTrainableParameter"/> would otherwise collapse to 1).
    /// </summary>
    protected void ClearRegisteredParameters()
    {
        foreach (var tensor in _registeredTensors)
            Engine.UnregisterPersistentTensor(tensor);
        _registeredTensors.Clear();
        _registeredTensorRoles.Clear();
        _cachedParameterCount = -1;
        InvalidateDerivedParameterCaches();
        BumpParameterEpoch();
    }

    /// <summary>
    /// Appends a trainable parameter without role-based deduplication.
    /// Used by source-generated <c>SetTrainableParameters</c> after
    /// <see cref="ClearRegisteredParameters"/> to rebuild the registration
    /// list from scratch. Unlike <see cref="RegisterTrainableParameter"/>,
    /// this does NOT replace existing entries with the same role — layers
    /// like MultiHeadAttentionLayer that have multiple parameters with
    /// <see cref="PersistentTensorRole.Weights"/> will retain all of them.
    /// </summary>
    protected void AppendTrainableParameter(Tensor<T> tensor, PersistentTensorRole role)
    {
        if (tensor is null)
            throw new ArgumentNullException(nameof(tensor));

        Engine.RegisterPersistentTensor(tensor, role);
        _registeredTensors.Add(tensor);
        _registeredTensorRoles.Add(role);
    }

    /// <summary>
    /// Clears all accumulated gradients. Default implementation is a no-op since
    /// tape-based training computes fresh gradients each step. Layers with explicit
    /// gradient tensor fields should override to zero/null them.
    /// </summary>
    public virtual void ZeroGrad() { }

    #endregion

    /// <summary>
    /// Returns all child layers registered via <see cref="RegisterSubLayer"/>.
    /// The recursive parameter collection system walks these to discover all trainable
    /// parameters in composite layer hierarchies.
    /// Override in composite layers that need to expose sub-layers not registered via RegisterSubLayer.
    /// </summary>
    public virtual IReadOnlyList<ILayer<T>> GetSubLayers() => _registeredSubLayers;

    /// <summary>
    /// Allocation-free structural parameter estimate given the incoming channel or feature width,
    /// propagating <paramref name="outputChannelsOrFeatures"/> to the next sequential layer so
    /// <see cref="NeuralNetworkBase{T}"/> can engage weight streaming before <see cref="OnFirstForward"/>
    /// materializes deferred weights on the heap.
    /// </summary>
    internal virtual long EstimateStructuralParameterCount(int inputChannelsOrFeatures, out int outputChannelsOrFeatures)
    {
        outputChannelsOrFeatures = inputChannelsOrFeatures;
        long ownResolved = 0L;
        if (this is AiDotNet.Models.Parameters.IParameterLayoutSource layoutSource)
        {
            var slots = layoutSource.GetParameterLayout();
            for (int i = 0; i < slots.Count; i++)
            {
                var slot = slots[i];
                if (slot.ParameterCount is long resolvedCount && resolvedCount > 0)
                    ownResolved += resolvedCount;
            }
        }

        long subTotal = 0L;
        int curWidth = inputChannelsOrFeatures;
        var subs = GetSubLayers();
        for (int i = 0; i < subs.Count; i++)
        {
            if (subs[i] is LayerBase<T> subBase)
            {
                subTotal += subBase.EstimateStructuralParameterCount(curWidth, out curWidth);
            }
        }

        if (subs.Count > 0)
        {
            outputChannelsOrFeatures = curWidth;
        }
        else if (OutputShape is { Length: > 0 } outShape)
        {
            int candidate = outShape.Length >= 3 ? outShape[0] : outShape[outShape.Length - 1];
            if (candidate > 0) outputChannelsOrFeatures = candidate;
        }

        return Math.Max(ownResolved, subTotal);
    }

    /// <summary>
    /// Tells the engine a trainable parameter tensor was changed outside it, so any cached (for example
    /// device-resident) copy is refreshed before its next use.
    /// </summary>
    /// <param name="tensor">The parameter tensor whose values were rewritten.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="tensor"/> is null.</exception>
    protected void InvalidateTrainableParameter(Tensor<T> tensor)
    {
        if (tensor is null)
            throw new ArgumentNullException(nameof(tensor));

        Engine.InvalidatePersistentTensor(tensor);
        InvalidateDerivedParameterCaches();
        DerivedTensorCacheGeneration.NoteMutated(tensor);
    }

    /// <summary>
    /// This layer's OWN trainable tensors (not its sub-layers'), materialized first, in registration order.
    /// </summary>
    /// <remarks>
    /// Named-weight loading (<see cref="AiDotNet.ModelLoading.ParameterRegistry{T}"/>) reads these for layers whose
    /// <see cref="GetWeights"/> is not overridden: a convolution registers [kernel, bias] and a normalization layer
    /// [gamma, beta], which is PyTorch's (weight, bias) order for both.
    /// </remarks>
    internal IReadOnlyList<Tensor<T>> GetOwnTrainableTensorsForWeightLoading()
    {
        EnsureParametersMaterialized();
        return _registeredTensors;
    }

    /// <summary>
    /// Overwrites, in place, the values of the own trainable tensor at <paramref name="index"/> (in the order
    /// <see cref="GetOwnTrainableTensorsForWeightLoading"/> returns) and tells the engine and the derived caches.
    /// </summary>
    /// <param name="index">Position of the tensor among this layer's own registered tensors.</param>
    /// <param name="values">The new values, in the tensor's row-major order.</param>
    internal void OverwriteOwnTrainableTensor(int index, ReadOnlySpan<T> values)
    {
        EnsureParametersMaterialized();
        if (index < 0 || index >= _registeredTensors.Count)
            throw new ArgumentOutOfRangeException(nameof(index), index,
                $"{GetType().Name} has {_registeredTensors.Count} registered parameter tensors.");

        var target = _registeredTensors[index];
        if (values.Length != target.Length)
            throw new ArgumentException(
                $"{GetType().Name} parameter {index} holds {target.Length} values but {values.Length} were given.",
                nameof(values));

        values.CopyTo(target.AsWritableSpan());
        InvalidateTrainableParameter(target);
        BumpParameterEpoch();
    }

    #region Derived Parameter Caching

    private readonly object _derivedParameterCacheLock = new();
    private List<(string Key, IDerivedParameterCache Cache)>? _derivedParameterCaches;

    /// <summary>
    /// Gets whether the current execution context is a non-differentiable, non-tracing pass eligible to serve
    /// cached derived parameter tensors.
    /// </summary>
    private protected bool CanUseDerivedParameterCache
        => DerivedTensorCache<T>.CanUse(Engine, requireEvalMode: false, isTrainingMode: IsTrainingMode);

    /// <summary>
    /// Gets whether the current execution context is both in evaluation mode (<c>IsTrainingMode == false</c>) and
    /// eligible to serve cached derived parameter tensors (for layers whose training pass mutates auxiliary state,
    /// such as power-iteration vectors in spectral normalization).
    /// </summary>
    private protected bool CanUseEvalDerivedParameterCache
        => DerivedTensorCache<T>.CanUse(Engine, requireEvalMode: true, isTrainingMode: IsTrainingMode);

    /// <summary>
    /// Returns a thread-safe cached parameter derivation keyed by <paramref name="cacheKey"/>, execution
    /// <see cref="IEngine"/>, source tensor storage identities, <c>Version</c>, <c>GpuCacheVersion</c>, training
    /// generation, and <paramref name="variantKey"/>, building it once under <c>TensorScope.Suspend()</c> +
    /// <c>NoGradScope</c> and optionally registering the result as a persistent device tensor.
    /// </summary>
    private protected Tensor<T> GetOrBuildDerivedParameter(
        string cacheKey,
        Func<IEngine, Tensor<T>[], Tensor<T>> build,
        Tensor<T> source0,
        Tensor<T>? source1 = null,
        Tensor<T>? source2 = null,
        Tensor<T>? source3 = null,
        long variantKey = 0,
        PersistentTensorRole persistentRole = PersistentTensorRole.Weights,
        bool registerPersistent = true,
        bool disposeReplacedValues = false)
    {
        if (string.IsNullOrWhiteSpace(cacheKey))
            throw new ArgumentException("Derived parameter cache key must not be empty.", nameof(cacheKey));
        if (build is null)
            throw new ArgumentNullException(nameof(build));
        if (source0 is null)
            throw new ArgumentNullException(nameof(source0));

        DerivedTensorCache<T> slot = GetOrCreateDerivedSingleSlot(
            cacheKey,
            persistentRole,
            registerPersistent,
            disposeReplacedValues);
        return slot.GetOrBuild(Engine, build, source0, source1, source2, source3, variantKey);
    }

    /// <summary>
    /// Returns a thread-safe cached pair of derived parameter tensors (or a single tensor with <c>Second == null</c>)
    /// keyed by <paramref name="cacheKey"/>, execution <see cref="IEngine"/>, source tensor storage identities,
    /// <c>Version</c>, <c>GpuCacheVersion</c>, training generation, and <paramref name="variantKey"/>.
    /// </summary>
    private protected (Tensor<T> First, Tensor<T>? Second) GetOrBuildDerivedParameterPair(
        string cacheKey,
        Func<IEngine, Tensor<T>[], (Tensor<T> First, Tensor<T>? Second)> build,
        Tensor<T> source0,
        Tensor<T>? source1 = null,
        Tensor<T>? source2 = null,
        Tensor<T>? source3 = null,
        long variantKey = 0,
        PersistentTensorRole persistentRole = PersistentTensorRole.Weights,
        bool registerPersistent = true,
        bool disposeReplacedValues = false)
    {
        if (string.IsNullOrWhiteSpace(cacheKey))
            throw new ArgumentException("Derived parameter cache key must not be empty.", nameof(cacheKey));
        if (build is null)
            throw new ArgumentNullException(nameof(build));
        if (source0 is null)
            throw new ArgumentNullException(nameof(source0));

        DerivedTensorPairCache<T> slot = GetOrCreateDerivedPairSlot(
            cacheKey,
            persistentRole,
            registerPersistent,
            disposeReplacedValues);
        return slot.GetOrBuild(Engine, build, source0, source1, source2, source3, variantKey);
    }

    /// <summary>
    /// Invalidates all derived-parameter caches owned by this layer so subsequent inference passes rebuild from
    /// updated weights. Fast no-op when no derived caches have been registered on this layer.
    /// </summary>
    private protected void InvalidateDerivedParameterCaches()
    {
        if (System.Threading.Volatile.Read(ref _derivedParameterCaches) is null)
            return;

        IDerivedParameterCache[] snapshot;
        lock (_derivedParameterCacheLock)
        {
            if (_derivedParameterCaches is null || _derivedParameterCaches.Count == 0)
                return;

            snapshot = new IDerivedParameterCache[_derivedParameterCaches.Count];
            for (int i = 0; i < _derivedParameterCaches.Count; i++)
                snapshot[i] = _derivedParameterCaches[i].Cache;
        }

        for (int i = 0; i < snapshot.Length; i++)
            snapshot[i].Invalidate();
    }

    private void ReleaseDerivedParameterCaches()
    {
        if (System.Threading.Volatile.Read(ref _derivedParameterCaches) is null)
            return;

        IDerivedParameterCache[] snapshot;
        lock (_derivedParameterCacheLock)
        {
            if (_derivedParameterCaches is null || _derivedParameterCaches.Count == 0)
            {
                _derivedParameterCaches = null;
                return;
            }

            snapshot = new IDerivedParameterCache[_derivedParameterCaches.Count];
            for (int i = 0; i < _derivedParameterCaches.Count; i++)
                snapshot[i] = _derivedParameterCaches[i].Cache;
            _derivedParameterCaches.Clear();
            _derivedParameterCaches = null;
        }

        for (int i = 0; i < snapshot.Length; i++)
            snapshot[i].Release();
    }

    private DerivedTensorCache<T> GetOrCreateDerivedSingleSlot(
        string cacheKey,
        PersistentTensorRole persistentRole,
        bool registerPersistent,
        bool disposeReplacedValues)
    {
        lock (_derivedParameterCacheLock)
        {
            if (_disposed)
                throw new ObjectDisposedException(GetType().Name);

            var list = _derivedParameterCaches;
            if (list is not null)
            {
                for (int i = 0; i < list.Count; i++)
                {
                    if (!string.Equals(list[i].Key, cacheKey, StringComparison.Ordinal))
                        continue;

                    if (list[i].Cache is DerivedTensorCache<T> existing)
                        return existing;

                    throw new InvalidOperationException(
                        $"Derived parameter cache slot '{cacheKey}' is already registered with a pair cache.");
                }
            }
            else
            {
                list = new List<(string Key, IDerivedParameterCache Cache)>(2);
                System.Threading.Volatile.Write(ref _derivedParameterCaches, list);
            }

            var created = new DerivedTensorCache<T>(disposeReplacedValues, registerPersistent, persistentRole);
            list.Add((cacheKey, created));
            return created;
        }
    }

    private DerivedTensorPairCache<T> GetOrCreateDerivedPairSlot(
        string cacheKey,
        PersistentTensorRole persistentRole,
        bool registerPersistent,
        bool disposeReplacedValues)
    {
        lock (_derivedParameterCacheLock)
        {
            if (_disposed)
                throw new ObjectDisposedException(GetType().Name);

            var list = _derivedParameterCaches;
            if (list is not null)
            {
                for (int i = 0; i < list.Count; i++)
                {
                    if (!string.Equals(list[i].Key, cacheKey, StringComparison.Ordinal))
                        continue;

                    if (list[i].Cache is DerivedTensorPairCache<T> existing)
                        return existing;

                    throw new InvalidOperationException(
                        $"Derived parameter cache slot '{cacheKey}' is already registered with a single-tensor cache.");
                }
            }
            else
            {
                list = new List<(string Key, IDerivedParameterCache Cache)>(2);
                System.Threading.Volatile.Write(ref _derivedParameterCaches, list);
            }

            var created = new DerivedTensorPairCache<T>(disposeReplacedValues, registerPersistent, persistentRole);
            list.Add((cacheKey, created));
            return created;
        }
    }

    #endregion

    #region OCP-Compliant Activation GPU Methods

    /// <summary>
    /// Checks if the layer's scalar activation function supports GPU training.
    /// </summary>
    /// <returns>True if the activation function has GPU kernels; false otherwise.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Not all activation functions have GPU implementations yet.
    /// This method checks whether the layer's activation can run entirely on the GPU.
    /// If false, the layer must fall back to CPU computation for the activation.
    /// </para>
    /// </remarks>
    protected bool HasGpuActivation()
    {
        return ScalarActivation?.SupportsGpuTraining ?? false;
    }

    /// <summary>
    /// Applies the layer's activation function forward pass on GPU using the activation's own GPU method.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <returns>True if the activation was applied on GPU; false if no activation or GPU not supported.</returns>
    /// <remarks>
    /// <para>
    /// This method follows the Open/Closed Principle by delegating to the activation function's
    /// own GPU implementation rather than using a switch statement on activation types.
    /// Each activation function knows how to apply itself on GPU.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Instead of having one giant switch statement that handles every
    /// possible activation type, each activation function has its own ForwardGpu method.
    /// This makes it easy to add new activation functions without modifying this code.
    /// </para>
    /// </remarks>
    protected bool ApplyActivationForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        if (ScalarActivation is not { SupportsGpuTraining: true })
        {
            return false;
        }

        ScalarActivation.ForwardGpu(backend, input, output, size);
        return true;
    }


    #endregion

    /// <summary>
    /// Gets the fused activation type for IEngine fused operations.
    /// </summary>
    /// <returns>The FusedActivationType enum value for the current activation function.</returns>
    /// <remarks>
    /// <para>
    /// This method maps the layer's activation function to a FusedActivationType enum value,
    /// allowing IEngine to use optimized fused GPU kernels (e.g., GEMM+Bias+ReLU in one kernel).
    /// </para>
    /// <para><b>For Beginners:</b> GPU operations are faster when combined.
    /// Instead of doing MatMul, then adding bias, then applying ReLU as separate steps,
    /// fused operations do all three in one GPU kernel - this is 20-50% faster.
    /// This method tells the GPU which activation to fuse with other operations.
    /// </para>
    /// <para><b>Supported Activations:</b></para>
    /// <list type="bullet">
    /// <item><description>ReLU → FusedActivationType.ReLU</description></item>
    /// <item><description>Sigmoid → FusedActivationType.Sigmoid</description></item>
    /// <item><description>Tanh → FusedActivationType.Tanh</description></item>
    /// <item><description>GELU → FusedActivationType.GELU</description></item>
    /// <item><description>LeakyReLU → FusedActivationType.LeakyReLU</description></item>
    /// <item><description>Swish/SiLU → FusedActivationType.Swish</description></item>
    /// <item><description>Other/None → FusedActivationType.None (activation applied separately)</description></item>
    /// </list>
    /// </remarks>
    protected FusedActivationType GetFusedActivationType()
    {
        return ScalarActivation switch
        {
            // A parametric activation whose parameter the fused kernel cannot reproduce (LeakyReLU with a slope other
            // than the kernel's 0.01, ELU with another alpha) declines fusion, so the layer applies it unfused instead
            // of silently getting the kernel's default parameter (#3096).
            AiDotNet.ActivationFunctions.Fused.IFusedActivation declined when !declined.TryGetFusedActivation(out _)
                => FusedActivationType.None,
            ReLUActivation<T> => FusedActivationType.ReLU,
            SigmoidActivation<T> => FusedActivationType.Sigmoid,
            TanhActivation<T> => FusedActivationType.Tanh,
            GELUActivation<T> => FusedActivationType.GELU,
            LeakyReLUActivation<T> => FusedActivationType.LeakyReLU,
            SwishActivation<T> => FusedActivationType.Swish,
            SiLUActivation<T> => FusedActivationType.Swish, // SiLU is the same as Swish
            _ => FusedActivationType.None
        };
    }

    /// <summary>
    /// Applies the specified activation function on GPU using the direct backend operations.
    /// </summary>
    /// <param name="backend">The GPU backend to use for activation.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <param name="activation">The type of activation function to apply.</param>
    /// <remarks>
    /// <para>
    /// This method is primarily used for fused kernel operations where the activation type
    /// is specified via the <see cref="FusedActivationType"/> enum. It maps enum values to
    /// the corresponding backend activation kernels.
    /// </para>
    /// <para>
    /// <b>Note:</b> For new code, prefer using <see cref="ApplyActivationForwardGpu"/> which
    /// follows the Open/Closed Principle by delegating to each activation function's own
    /// GPU implementation. This allows new activation functions to be added without modifying
    /// this switch statement.
    /// </para>
    /// <para>
    /// This static method only supports common activations (ReLU, Sigmoid, Tanh, GELU, LeakyReLU, Swish).
    /// For other activations, use the OCP-compliant method instead.
    /// </para>
    /// </remarks>
    protected static void ApplyGpuActivation(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size, FusedActivationType activation)
    {
        switch (activation)
        {
            case FusedActivationType.ReLU:
                backend.Relu(input, output, size);
                break;
            case FusedActivationType.Sigmoid:
                backend.Sigmoid(input, output, size);
                break;
            case FusedActivationType.Tanh:
                backend.Tanh(input, output, size);
                break;
            case FusedActivationType.GELU:
                backend.Gelu(input, output, size);
                break;
            case FusedActivationType.LeakyReLU:
                backend.LeakyRelu(input, output, 0.01f, size);
                break;
            case FusedActivationType.Swish:
                backend.Swish(input, output, size);
                break;
            default:
                backend.Copy(input, output, size);
                break;
        }
    }

    /// <summary>
    /// Applies the backward pass of the specified activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for activation backward.</param>
    /// <param name="gradOutput">The gradient from the next layer.</param>
    /// <param name="input">The input from the forward pass (needed for ReLU, LeakyReLU, GELU, Swish).</param>
    /// <param name="output">The output from the forward pass (needed for Sigmoid, Tanh).</param>
    /// <param name="gradInput">The buffer to store the input gradient.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <param name="activation">The type of activation function.</param>
    /// <param name="alpha">Alpha parameter for LeakyReLU (default 0.01).</param>
    /// <returns>True if the backward was handled on GPU, false if CPU fallback is needed.</returns>
    /// <remarks>
    /// <para>
    /// This method is primarily used for fused kernel operations where the activation type
    /// is specified via the <see cref="FusedActivationType"/> enum.
    /// </para>
    /// <para>
    /// <b>Note:</b> For new code, prefer using <see cref="ApplyActivationBackwardGpu"/> which
    /// follows the Open/Closed Principle by delegating to each activation function's own
    /// GPU backward implementation. This allows new activation functions to be added without
    /// modifying this switch statement.
    /// </para>
    /// <para>
    /// Different activation functions require different cached values from forward pass:
    /// <list type="bullet">
    /// <item><description>ReLU, LeakyReLU, GELU, Swish: Need the input from forward pass</description></item>
    /// <item><description>Sigmoid, Tanh: Need the output from forward pass</description></item>
    /// </list>
    /// </para>
    /// </remarks>
    protected static bool ApplyGpuActivationBackward(
        IDirectGpuBackend backend,
        IGpuBuffer gradOutput,
        IGpuBuffer? input,
        IGpuBuffer? output,
        IGpuBuffer gradInput,
        int size,
        FusedActivationType activation,
        float alpha = 0.01f)
    {
        switch (activation)
        {
            case FusedActivationType.ReLU:
                if (input == null) return false;
                backend.ReluBackward(gradOutput, input, gradInput, size);
                return true;

            case FusedActivationType.Sigmoid:
                if (output == null) return false;
                backend.SigmoidBackward(gradOutput, output, gradInput, size);
                return true;

            case FusedActivationType.Tanh:
                if (output == null) return false;
                backend.TanhBackward(gradOutput, output, gradInput, size);
                return true;

            case FusedActivationType.GELU:
                if (input == null) return false;
                backend.GeluBackward(gradOutput, input, gradInput, size);
                return true;

            case FusedActivationType.LeakyReLU:
                if (input == null) return false;
                backend.LeakyReluBackward(gradOutput, input, gradInput, alpha, size);
                return true;

            case FusedActivationType.Swish:
                if (input == null) return false;
                backend.SwishBackward(gradOutput, input, gradInput, size);
                return true;

            case FusedActivationType.None:
                // No activation means gradient passes through unchanged
                backend.Copy(gradOutput, gradInput, size);
                return true;

            default:
                // Unsupported activation - caller should use CPU fallback
                return false;
        }
    }

    #endregion

    /// <summary>
    /// Releases all resources used by this layer, including any GPU resources.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method releases any resources allocated by the layer, including GPU memory for
    /// persistent tensors. All layers that allocate resources should override Dispose(bool)
    /// to properly release them.
    /// </para>
    /// <para><b>For Beginners:</b> GPU memory is limited and precious.
    ///
    /// When you're done with a layer:
    /// - Call Dispose() or use a 'using' statement
    /// - This frees up GPU memory for other operations
    /// - Failing to dispose can cause memory leaks
    ///
    /// Example:
    /// <code>
    /// using var layer = new DenseLayer&lt;float&gt;(784, 128);
    /// // ... use layer ...
    /// // Automatically disposed when out of scope
    /// </code>
    /// </para>
    /// </remarks>
    public void Dispose()
    {
        // A repeated call must not re-enter a derived Dispose(bool) override. Overrides run their own
        // teardown before calling base -- DenseLayer's, for one, re-invalidates the engine's GPU cache
        // entry for _weights/_biases, tensors whose pooled storage the first call already handed back
        // and a newer layer may now own. Only this entry point can keep that teardown to one run.
        //
        // _disposed cannot be that gate. Dispose(bool) sets it after the derived override has
        // already run, so two concurrent callers both read false and both enter the override;
        // setting it here instead would make Dispose(bool) skip the base cleanup altogether. A
        // separate claim, taken under the same lock, keeps both properties.
        lock (_bufferRegistrationLock)
        {
            if (_disposed || _disposeClaimed) return;
            _disposeClaimed = true;
        }

        Dispose(disposing: true);
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Releases resources used by this layer.
    /// </summary>
    /// <param name="disposing">True if called from Dispose(), false if called from finalizer.</param>
    /// <remarks>
    /// <para>
    /// Override this method in derived classes to release layer-specific resources.
    /// Always call base.Dispose(disposing) after releasing your resources.
    /// </para>
    /// <para><b>For Beginners:</b> When creating a custom layer with resources:
    ///
    /// <code>
    /// protected override void Dispose(bool disposing)
    /// {
    ///     if (disposing)
    ///     {
    ///         // Release your managed resources here
    ///         _myGpuHandle?.Dispose();
    ///         _myGpuHandle = null;
    ///     }
    ///     base.Dispose(disposing);
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    protected virtual void Dispose(bool disposing)
    {
        List<Tensor<T>> bufferSnapshot;
        lock (InitializationLock)
        {
            lock (_bufferRegistrationLock)
            {
                if (_disposed)
                    return;

                // Initialization always takes InitializationLock before publishing a buffer. Taking
                // the same locks in the same order makes disposal a true lifecycle barrier: no
                // initializer can allocate state between the terminal flag and registry cleanup.
                _disposed = true;
                bufferSnapshot = new List<Tensor<T>>(_registeredBuffers.Count);
                for (int i = 0; i < _registeredBuffers.Count; i++)
                    bufferSnapshot.Add(_registeredBuffers[i].Tensor);
                _registeredBuffers.Clear();
            }
        }

        if (disposing)
        {
            // Issue #1136 plan part 3: return rented parameter tensors
            // back to the TensorAllocator pool BEFORE unregistering them
            // from the engine, so sequential model creation (255+ models
            // per Diffusion CI shard) doesn't leak pool-orphaned LOH
            // buffers. The hook is a no-op for layers that don't have
            // [TrainableParameter] fields and an auto-generated body for
            // those that do (TrainableParameterGenerator).
            ReturnPooledParameters();

            // Unregister all persistent tensors (parameters + buffers) from the engine
            // This releases GPU memory that was cached for these tensors.
            //
            // Skip SparseTensor<T> entries: Engine.UnregisterPersistentTensor calls
            // tensor.Contiguous() to canonicalize layout before evicting the engine
            // cache, but Contiguous() throws on sparse tensors (the CSR/CSC backing
            // store has no contiguous dense view by definition). Sparse-weight
            // layers (SparseLinearLayer, etc.) hold a SparseTensor<T> as a
            // _registeredTensors entry; skipping them here lets dispose complete
            // cleanly. The sparse tensor's own Dispose finalizer releases the
            // underlying CSR/CSC arrays.
            foreach (var tensor in _registeredTensors)
            {
                if (IsSparseTensor(tensor)) continue;
                Engine.UnregisterPersistentTensor(tensor);
            }
            _registeredTensors.Clear();

            foreach (var tensor in bufferSnapshot)
            {
                if (IsSparseTensor(tensor)) continue;
                Engine.UnregisterPersistentTensor(tensor);
            }

            ReleaseDerivedParameterCaches();

            if (_publishedDeviceGradBuffers is not null)
            {
                foreach (var buffer in _publishedDeviceGradBuffers.Values) buffer.Dispose();
                _publishedDeviceGradBuffers.Clear();
                _publishedDeviceGradBuffers = null;
            }
        }
    }

    /// <summary>
    /// Returns true when <paramref name="tensor"/> is a sparse-storage tensor
    /// (CSR/CSC). The base <c>Engine.UnregisterPersistentTensor</c> path calls
    /// <c>Contiguous()</c>, which sparse tensors don't support — sparse layers
    /// must skip the engine-side unregister and rely on the sparse tensor's
    /// own finalizer to release CSR/CSC arrays. Detected via type name to
    /// avoid a hard reference to a Tensors-side concrete type that may move
    /// between major versions.
    /// </summary>
    private static bool IsSparseTensor(Tensor<T> tensor)
        => tensor is not null && tensor.GetType().Name.StartsWith("SparseTensor", System.StringComparison.Ordinal);

    /// <summary>
    /// Hook called by <see cref="Dispose(bool)"/> to return rented parameter
    /// tensors to the <c>TensorAllocator</c> pool. Default is a no-op for
    /// layers without trainable parameters; layers with [TrainableParameter]
    /// fields get an auto-generated override via <c>TrainableParameterGenerator</c>
    /// that calls <c>TensorAllocator.Return</c> on each parameter tensor that
    /// was Rent'd. Issue #1136 plan part 3.
    /// </summary>
    protected virtual void ReturnPooledParameters()
    {
        // No-op for layers without [TrainableParameter] fields.
    }

    // Note: No finalizer in base class - derived classes should implement their own
    // finalizer only if they have unmanaged resources that need cleanup.
    // Calling virtual methods from finalizers is unsafe because the derived class
    // may have already been finalized.

    #region IWeightLoadable Implementation

    /// <summary>
    /// Standard parameter name for weight tensors.
    /// </summary>
    protected const string WeightParameterName = "weight";

    /// <summary>
    /// Standard parameter name for bias tensors.
    /// </summary>
    protected const string BiasParameterName = "bias";

    /// <summary>
    /// Sets the weight tensor for this layer.
    /// </summary>
    /// <param name="weights">The weight tensor to set.</param>
    /// <exception cref="InvalidOperationException">Thrown if the layer does not support weights.</exception>
    /// <remarks>
    /// <para>
    /// Derived classes with trainable weights should override this method to update their internal weight storage.
    /// The default implementation throws an exception since LayerBase doesn't know the layer's weight structure.
    /// </para>
    /// </remarks>
    protected virtual void SetWeights(Tensor<T> weights)
    {
        throw new InvalidOperationException(
            $"Layer type {GetType().Name} does not support setting weights. " +
            $"Override SetWeights(Tensor<T>) in derived class to enable weight loading.");
    }

    /// <summary>
    /// Sets the bias tensor for this layer.
    /// </summary>
    /// <param name="biases">The bias tensor to set.</param>
    /// <exception cref="InvalidOperationException">Thrown if the layer does not support biases.</exception>
    /// <remarks>
    /// <para>
    /// Derived classes with trainable biases should override this method to update their internal bias storage.
    /// The default implementation throws an exception since LayerBase doesn't know the layer's bias structure.
    /// </para>
    /// </remarks>
    protected virtual void SetBiases(Tensor<T> biases)
    {
        throw new InvalidOperationException(
            $"Layer type {GetType().Name} does not support setting biases. " +
            $"Override SetBiases(Tensor<T>) in derived class to enable bias loading.");
    }

    /// <summary>
    /// Gets all parameter names in this layer.
    /// </summary>
    /// <returns>A collection of parameter names ("weight", "bias", or both depending on layer type).</returns>
    /// <remarks>
    /// <para>
    /// The default implementation returns "weight" and/or "bias" based on whether
    /// GetWeights() and GetBiases() return non-null values.
    /// </para>
    /// </remarks>
    public virtual IEnumerable<string> GetParameterNames()
    {
        var names = new List<string>();

        if (GetWeights() is not null)
        {
            names.Add(WeightParameterName);
        }

        if (GetBiases() is not null)
        {
            names.Add(BiasParameterName);
        }

        return names;
    }

    /// <summary>
    /// Tries to get a parameter tensor by name.
    /// </summary>
    /// <param name="name">The parameter name ("weight" or "bias").</param>
    /// <param name="tensor">The parameter tensor if found.</param>
    /// <returns>True if the parameter was found, false otherwise.</returns>
    public virtual bool TryGetParameter(string name, out Tensor<T>? tensor)
    {
        if (string.Equals(name, WeightParameterName, StringComparison.OrdinalIgnoreCase))
        {
            tensor = GetWeights();
            return tensor is not null;
        }

        if (string.Equals(name, BiasParameterName, StringComparison.OrdinalIgnoreCase))
        {
            tensor = GetBiases();
            return tensor is not null;
        }

        tensor = null;
        return false;
    }

    /// <summary>
    /// Sets a parameter tensor by name.
    /// </summary>
    /// <param name="name">The parameter name ("weight" or "bias").</param>
    /// <param name="value">The tensor value to set.</param>
    /// <returns>True if the parameter was set successfully, false if the name was not found.</returns>
    /// <exception cref="ArgumentException">Thrown when the tensor shape doesn't match expected shape.</exception>
    public virtual bool SetParameter(string name, Tensor<T> value)
    {
        var expectedShape = GetParameterShape(name);
        if (expectedShape is null)
        {
            return false;
        }

        // Validate shape
        var actualShape = value._shape;
        if (actualShape.Length != expectedShape.Length)
        {
            throw new ArgumentException(
                $"Shape mismatch for '{name}': expected rank {expectedShape.Length}, got {actualShape.Length}");
        }

        for (int i = 0; i < expectedShape.Length; i++)
        {
            if (actualShape[i] != expectedShape[i])
            {
                throw new ArgumentException(
                    $"Shape mismatch for '{name}': expected [{string.Join(", ", expectedShape)}], " +
                    $"got [{string.Join(", ", actualShape)}]");
            }
        }

        if (string.Equals(name, WeightParameterName, StringComparison.OrdinalIgnoreCase))
        {
            SetWeights(value);
            return true;
        }

        if (string.Equals(name, BiasParameterName, StringComparison.OrdinalIgnoreCase))
        {
            SetBiases(value);
            return true;
        }

        return false;
    }

    /// <summary>
    /// Gets the expected shape for a parameter.
    /// </summary>
    /// <param name="name">The parameter name ("weight" or "bias").</param>
    /// <returns>The expected shape, or null if the parameter doesn't exist.</returns>
    public virtual int[]? GetParameterShape(string name)
    {
        if (string.Equals(name, WeightParameterName, StringComparison.OrdinalIgnoreCase))
        {
            var weights = GetWeights();
            return weights?.Shape.ToArray() ?? Array.Empty<int>();
        }

        if (string.Equals(name, BiasParameterName, StringComparison.OrdinalIgnoreCase))
        {
            var biases = GetBiases();
            return biases?.Shape.ToArray() ?? Array.Empty<int>();
        }

        return null;
    }

    /// <summary>
    /// Gets the total number of named parameters.
    /// </summary>
    public virtual int NamedParameterCount
    {
        get
        {
            int count = 0;
            if (GetWeights() is not null) count++;
            if (GetBiases() is not null) count++;
            return count;
        }
    }

    /// <summary>
    /// Validates that a set of weight names can be loaded into this layer.
    /// </summary>
    /// <param name="weightNames">Names of weights to validate.</param>
    /// <param name="mapping">Optional weight name mapping function.</param>
    /// <returns>Validation result with matched and unmatched names.</returns>
    public virtual WeightLoadValidation ValidateWeights(
        IEnumerable<string> weightNames,
        Func<string, string?>? mapping = null)
    {
        var result = new WeightLoadValidation();
        var paramNames = new HashSet<string>(GetParameterNames(), StringComparer.OrdinalIgnoreCase);
        var matchedParams = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var weightName in weightNames)
        {
            var targetName = mapping?.Invoke(weightName) ?? weightName;
            if (targetName is null)
            {
                result.UnmatchedWeights.Add(weightName);
                continue;
            }

            if (paramNames.Contains(targetName))
            {
                result.Matched.Add(targetName);
                matchedParams.Add(targetName);
            }
            else
            {
                result.UnmatchedWeights.Add(weightName);
            }
        }

        // Find missing parameters
        foreach (var paramName in paramNames)
        {
            if (!matchedParams.Contains(paramName))
            {
                result.MissingParameters.Add(paramName);
            }
        }

        return result;
    }

    /// <summary>
    /// Loads weights from a dictionary of tensors using optional name mapping.
    /// </summary>
    /// <param name="weights">Dictionary of weight name to tensor.</param>
    /// <param name="mapping">Optional function to map source names to target names.</param>
    /// <param name="strict">If true, fails when any mapped weight fails to load.</param>
    /// <returns>Load result with statistics.</returns>
    public virtual WeightLoadResult LoadWeights(
        Dictionary<string, Tensor<T>> weights,
        Func<string, string?>? mapping = null,
        bool strict = false)
    {
        var result = new WeightLoadResult { Success = true };

        foreach (var kvp in weights)
        {
            var sourceName = kvp.Key;
            var tensor = kvp.Value;

            var targetName = mapping?.Invoke(sourceName) ?? sourceName;
            if (targetName is null)
            {
                result.SkippedCount++;
                continue;
            }

            try
            {
                if (SetParameter(targetName, tensor))
                {
                    result.LoadedCount++;
                    result.LoadedParameters.Add(targetName);
                }
                else
                {
                    if (strict)
                    {
                        result.FailedCount++;
                        result.FailedParameters.Add((targetName, "Parameter not found"));
                        result.Success = false;
                    }
                    else
                    {
                        result.SkippedCount++;
                    }
                }
            }
            catch (ArgumentException ex)
            {
                result.FailedCount++;
                result.FailedParameters.Add((targetName, ex.Message));
                if (strict)
                {
                    result.Success = false;
                    result.ErrorMessage = $"Failed to load '{targetName}': {ex.Message}";
                }
            }
        }

        return result;
    }

    #endregion

    #region Shared Weight Initialization

    /// <summary>
    /// Initializes a weight tensor using the given strategy, or Xavier uniform by default.
    /// Uses the IInitializationStrategy pattern for extensibility — users can provide
    /// any custom strategy (He, LeCun, Orthogonal, etc.) via the layer constructor.
    /// </summary>
    /// <param name="tensor">The tensor to initialize in-place.</param>
    /// <param name="fanIn">Number of input units.</param>
    /// <param name="fanOut">Number of output units.</param>
    /// <param name="strategy">Optional strategy. If null, uses Xavier uniform (industry standard default).</param>
    // Cached default strategy ONLY for the non-reproducible path (no
    // RandomSeed set). It backs onto RandomHelper.ThreadSafeRandom whose
    // state advances cumulatively across calls — fine when the caller
    // explicitly opted out of reproducibility by leaving RandomSeed null,
    // BUT NOT FINE when RandomSeed is set (closes #1383: consecutive
    // trainings at the same seed must produce bit-identical weights).
    // The seeded path below builds a fresh EagerInitializationStrategy
    // per call using a layer-RandomSeed-derived seeded Random, so each
    // initialization is reproducible.
    private static readonly Lazy<IInitializationStrategy<T>> DefaultStrategy =
        new(() => new Initialization.EagerInitializationStrategy<T>());

    // Per-layer counter so multiple InitializeLayerWeights calls on the
    // same layer instance produce different (but still deterministic)
    // weight tensors. Without this, e.g. the four Q/K/V/O weight matrices
    // in an MHA layer would all be initialized from the same RNG draw and
    // end up bit-identical to each other.
    private int _initWeightsCallCounter;

    /// <summary>
    /// Restarts the per-instance sequence that seeded weight initialization mixes into each draw, so a layer that
    /// redoes its initialization from a newly assigned seed draws exactly what a layer constructed with that seed
    /// draws. Without it, a construction-time initialization from an earlier seed had already advanced the
    /// sequence, and two layers given equal seeds came out different.
    /// </summary>
    protected void RestartSeededInitializationSequence() => System.Threading.Interlocked.Exchange(ref _initWeightsCallCounter, 0);
    /// <summary>
    /// Initializes weights using this layer's <see cref="InitializationStrategy"/>,
    /// falling back to Xavier/Glorot normal if none was set.
    /// Layers should set <see cref="InitializationStrategy"/> in their constructor
    /// to the appropriate default for their activation function.
    /// </summary>
    protected void InitializeLayerWeights(Tensor<T> tensor, int fanIn, int fanOut)
    {
        var used = InitializeLayerWeightsCore(tensor, fanIn, fanOut);
        // The bias that follows may depend on the weight just drawn (PyTorch's bound uses its fan-in), which only the seeded
        // copy knows; the configured strategy would start the bias at zero.
        _seededBiasStrategy = RandomSeed.HasValue && InitializationStrategy is { IsLazy: false } configured
            && !ReferenceEquals(used, configured) ? used : null;
    }

    /// <summary>Returns the strategy that drew the weights so a paired bias can use its fan-in and RNG state.</summary>
    private protected IInitializationStrategy<T> InitializeLayerWeightsCore(Tensor<T> tensor, int fanIn, int fanOut)
    {
        // An interface-only strategy owns its initialization semantics. Without a reseeding
        // contract, substituting Xavier would silently discard custom fills and failure behavior.
        if (InitializationStrategy is { IsLazy: false } custom
            && custom is not Initialization.InitializationStrategyBase<T>)
        {
            custom.InitializeWeights(tensor, fanIn, fanOut);
            return custom;
        }

        // Closes #1383, #1539: when this layer has a RandomSeed pinned (set by
        // LayerHelper from architecture.RandomSeed), drive initialization from a
        // FRESH seeded RNG so init is reproducible / order-independent. This
        // takes precedence over the configured strategy's own (process-shared)
        // RNG even when the strategy is NON-LAZY — e.g. the He init that
        // Conv1DLayer/ConvolutionalLayer use samples from
        // RandomHelper.ThreadSafeRandom, whose per-thread state advances
        // cumulatively across consecutive model constructions. Two back-to-back
        // trainings at the same architecture seed must produce identical
        // initial weights (flaky training invariants like
        // MoreData_ShouldNotDegrade for conv-based models otherwise break).
        // The lazy contract still works here because the WithSeededRandom /
        // EagerInitializationStrategy branch below handles both lazy and
        // non-lazy strategies uniformly when RandomSeed is set.
        // A strategy that cannot be re-seeded is used as configured even under a pinned seed: one that loads external
        // weights (FromFile) keeps its per-layer cursor only on the shared instance, so a seeded clone made every layer
        // load weights_0 while its biases advanced; and a custom IInitializationStrategy outside InitializationStrategyBase
        // has no WithSeededRandom, so replacing it with seeded Xavier discarded the caller's distribution.
        if (InitializationStrategy is { IsLazy: false } configured
            && (configured.LoadFromExternal || configured is not Initialization.InitializationStrategyBase<T>))
        {
            configured.InitializeWeights(tensor, fanIn, fanOut);
            return configured;
        }

        if (RandomSeed.HasValue)
        {
            // Mix the tensor shape (fanIn, fanOut) into the derivation alongside
            // the layer's RandomSeed and a per-instance call counter so two
            // distinct layers (or two weight tensors in one layer) that share a
            // RandomSeed value + shape don't land on bit-identical weights and
            // break the symmetry the architecture relies on.
            int derived = unchecked((int)(
                ((uint)RandomSeed.Value * 2654435761u)
                ^ ((uint)fanIn * 40503u)
                ^ ((uint)fanOut * 2654435789u)
                ^ (uint)System.Threading.Interlocked.Increment(ref _initWeightsCallCounter)));
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(derived);

            // Preserve the configured distribution (He for conv layers, Xavier
            // for dense, etc.) but drive it from the seeded RNG. A non-lazy
            // strategy that supports re-seeding returns a seeded copy via
            // WithSeededRandom; a lazy/null strategy defers to the seeded Xavier
            // EagerInitializationStrategy (the lazy contract expects this path).
            IInitializationStrategy<T> seeded =
                (InitializationStrategy is Initialization.InitializationStrategyBase<T> sb
                    && !InitializationStrategy.IsLazy)
                    ? sb.WithSeededRandom(rng)
                    : new Initialization.EagerInitializationStrategy<T>(rng);
            seeded.InitializeWeights(tensor, fanIn, fanOut);
            return seeded;
        }

        // No pinned seed: use the configured non-lazy strategy as-is (its own
        // distribution + RNG), else the process default.
        if (InitializationStrategy is not null && !InitializationStrategy.IsLazy)
        {
            InitializationStrategy.InitializeWeights(tensor, fanIn, fanOut);
            return InitializationStrategy;
        }

        DefaultStrategy.Value.InitializeWeights(tensor, fanIn, fanOut);
        return DefaultStrategy.Value;
    }

    /// <summary>
    /// Initializes biases using this layer's <see cref="InitializationStrategy"/>,
    /// falling back to zero initialization if none was set.
    /// </summary>
    protected void InitializeLayerBiases(Tensor<T> tensor)
    {
        var strategy = _seededBiasStrategy ?? InitializationStrategy;
        _seededBiasStrategy = null;
        if (strategy is not null)
            strategy.InitializeBiases(tensor);
        else
            tensor.AsWritableSpan().Clear();
    }

    // The seeded copy that drew the last weight, until the bias beside it is drawn.
    [Scratch]
    private IInitializationStrategy<T>? _seededBiasStrategy;

    #endregion

    #region ONNX Export

    /// <summary>
    /// Emits this layer as one or more ONNX nodes into <paramref name="builder"/>.
    /// Overrides on individual layer types make those types ONNX-exportable; the
    /// default implementation throws so unsupported layer types fail loudly with
    /// a clear error message rather than silently producing a broken ONNX graph.
    /// </summary>
    /// <remarks>
    /// This is part of the protobuf-based ONNX export path that lives alongside
    /// the legacy <see cref="AiDotNet.Onnx.OnnxExporter"/> (which hand-rolls
    /// protobuf bytes and is documented as proof-of-concept). New layer types
    /// should override this method; the old exporter stays available until
    /// parity tests confirm the new path matches its behavior for all currently
    /// supported layer types.
    /// </remarks>
    /// <param name="builder">Graph the layer should write its nodes into.</param>
    /// <param name="inputs">Named tensors flowing into this layer.</param>
    /// <returns>Named tensors this layer produces (consumed by the next layer).</returns>
    /// <exception cref="AiDotNet.Onnx.OnnxExportUnsupportedException">
    /// Thrown when no override has been provided for this layer type.
    /// </exception>
    public virtual AiDotNet.Onnx.OnnxLayerOutputs ConvertToOnnx(
        AiDotNet.Onnx.OnnxGraphBuilder builder,
        AiDotNet.Onnx.OnnxLayerInputs inputs)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));

        return ConvertToOnnxCore(builder, inputs)
            ?? throw new AiDotNet.Onnx.OnnxExportUnsupportedException(
                GetType().Name,
                "Add a ConvertToOnnx override to this layer type.");
    }

    /// <summary>
    /// The library's own converters for layer types whose public <see cref="ConvertToOnnx"/> is inherited from this
    /// class. Returns <see langword="null"/> when the layer has no ONNX mapping, which makes
    /// <see cref="ConvertToOnnx"/> throw <see cref="AiDotNet.Onnx.OnnxExportUnsupportedException"/>.
    /// </summary>
    /// <param name="builder">Graph the layer writes its nodes into.</param>
    /// <param name="inputs">Named tensors flowing into this layer.</param>
    internal virtual AiDotNet.Onnx.OnnxLayerOutputs? ConvertToOnnxCore(
        AiDotNet.Onnx.OnnxGraphBuilder builder,
        AiDotNet.Onnx.OnnxLayerInputs inputs) => null;

    /// <summary>
    /// The activation the forward pass applies: the vector activation when the layer has one, otherwise the scalar
    /// activation (the same precedence as <c>ApplyActivation</c>). ONNX converters export this one, so a layer built
    /// with a vector activation such as Softmax does not lose it.
    /// </summary>
    internal object? ActiveActivationForExport => VectorActivation ?? (object?)ScalarActivation;

    #endregion

    /// <summary>Notifies the layer after successfully restoring a nonempty parameter payload.</summary>
    protected virtual void OnParameterValuesChanged()
    {
    }

    /// <summary>Rebinds a lazy layer to the shape implied by a parameter count, if it can.</summary>
    protected virtual bool TryRebindForParameterCount(int parameterCount) => false;

    /// <summary>Whether this count is achievable at SOME input shape, checked while unresolved.</summary>
    protected virtual bool CanEverAcceptParameterCount(int parameterCount) => true;
}
