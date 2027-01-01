using AiDotNet.Helpers;
using AiDotNet.Interfaces;

// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds when this import shadows them from a nearer scope.
using AiDotNet.Attributes;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.LoRA.Adapters;

/// <summary>
/// Abstract base class for LoRA (Low-Rank Adaptation) adapters that wrap existing layers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// This base class provides common functionality for all LoRA adapter implementations.
/// It manages the base layer, LoRA layer, and parameter synchronization, while allowing
/// derived classes to implement layer-type-specific logic such as merging and validation.
/// </para>
/// <para><b>For Beginners:</b> This is the foundation for all LoRA adapters in the library.
///
/// A LoRA adapter wraps an existing layer (like a dense or convolutional layer) and adds
/// a small "correction layer" that learns what adjustments are needed. This base class:
/// - Manages both the original layer and the LoRA correction layer
/// - Handles parameter synchronization between them
/// - Provides common forward/backward pass logic (original + correction)
/// - Lets specialized adapters handle layer-specific details
///
/// This design allows you to create LoRA adapters for any layer type by:
/// 1. Inheriting from this base class
/// 2. Implementing layer-specific validation
/// 3. Implementing how to merge the LoRA weights back into the original layer
///
/// The result is parameter-efficient fine-tuning that works across different layer architectures!
/// </para>
/// </remarks>
// LoRA targets linear projections, so the shapes it sees are [Batch, Features] and, for attention
// projections over a sequence, [Batch, Time, Features]. Declared on the BASE: TensorLayoutAttribute is
// Inherited, and IShapeContract on a base is inherited by definition, so all 34 adapters in this family
// are covered by this one declaration rather than 34 transcriptions of the same thing.
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public abstract partial class LoRAAdapterBase<T> : LayerBase<T>, ILoRAAdapter<T>, ILayerSerializationExtras<T>, IShapeContract
{
    /// <summary>
    /// The base layer being adapted.
    /// </summary>
    protected readonly ILayer<T> _baseLayer;

    /// <summary>
    /// The LoRA layer that provides the adaptation.
    /// </summary>
    protected readonly LoRALayer<T> _loraLayer;

    /// <summary>
    /// Whether the base layer's parameters are frozen (not trainable).
    /// </summary>
    protected readonly bool _freezeBaseLayer;

    /// <summary>
    /// Whether the standard low-rank child participates in this adapter's parameter graph.
    /// Specialized parameterizations can reuse rank/alpha metadata while supplying their own
    /// trainable tensors, without exposing an unused second adaptation.
    /// </summary>
    private readonly bool _usesStandardLoRAParameters;

    private DropoutLayer<T>? _inputDropout;

    /// <summary>
    /// Force-resolve <see cref="_baseLayer"/>'s lazy shape using the input
    /// dim that the LoRA layer already settled on. Adapters call this
    /// before any path that needs the base layer's parameter buffer to
    /// be allocated (parameter merge, gradient round-trip, weight
    /// inspection, etc.). Without it, an unresolved LayerBase returns an
    /// empty parameter Vector and the caller indexes past the end.
    /// Centralized here so DenseLoRAAdapter / VBLoRAAdapter / future
    /// adapters share the same guard rather than copy-pasting the
    /// LayerBase / IsShapeResolved / ResolveShapesOnly dance.
    /// </summary>
    /// <returns>
    /// True when the base layer already had — or now has — a resolved
    /// shape; false when the LoRA layer's input shape was non-positive
    /// (lazy itself) and the resolve was skipped.
    /// </returns>
    protected bool EnsureBaseLayerShapeResolved()
    {
        if (_baseLayer is not LayerBase<T> baseLayerBase)
            return true;
        if (baseLayerBase.IsShapeResolved)
            return true;
        var loraInputShape = _loraLayer.GetInputShape();
        if (loraInputShape.Length == 0) return false;
        int loraInputSize = loraInputShape[0];
        if (loraInputSize <= 0) return false;
        baseLayerBase.ResolveShapesOnly(new[] { loraInputSize });
        return true;
    }

    /// <summary>
    /// Materializes the wrapped layer before an operation reads its parameter values.
    /// </summary>
    /// <remarks>
    /// Shape resolution and parameter materialization are deliberately separate: ordinary
    /// construction and count queries must remain allocation-free, while an explicit merge needs
    /// the actual base weights. Keeping that distinction here prevents value-reading paths from
    /// mistaking a shape-resolved placeholder for a populated parameter buffer.
    /// </remarks>
    protected void MaterializeBaseLayerParameters()
    {
        if (!EnsureBaseLayerShapeResolved())
        {
            throw new InvalidOperationException(
                $"Cannot materialize {_baseLayer.GetType().Name} because its input shape is unresolved.");
        }

        if (_baseLayer is LayerBase<T> baseLayerBase)
            baseLayerBase.MaterializeParameters();
    }

    /// <summary>
    /// Gets the base layer being adapted with LoRA.
    /// </summary>
    /// <remarks>
    /// This is the original layer that's being enhanced with LoRA adaptations.
    /// It may be frozen (non-trainable) during fine-tuning for maximum efficiency.
    /// </remarks>
    public ILayer<T> BaseLayer => _baseLayer;

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// A LoRA adapter adds a low-rank delta to the wrapped layer's output and returns it, so its shape
    /// law IS the wrapped layer's shape law - the constructor says as much, passing
    /// <c>baseLayer.GetOutputShape()</c> straight through as this layer's output shape. The contract
    /// therefore delegates rather than restating anything.
    /// </para>
    /// <para>
    /// This is only possible because <c>OutputAxesFor</c> is an INSTANCE method: the answer depends on
    /// which layer this adapter was constructed around, which no type-level attribute could express.
    /// Wrap a Dense and the feature axis is <c>Fixed</c> at that Dense's width; wrap something with no
    /// contract and this declines, which is the honest answer rather than a guess.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => (_baseLayer as IShapeContract)?.OutputAxesFor(inputRank);

    /// <summary>
    /// Gets the LoRA layer providing the low-rank adaptation.
    /// </summary>
    /// <remarks>
    /// This layer implements the low-rank decomposition (A and B matrices)
    /// that provides the adaptation to the base layer's behavior.
    /// </remarks>
    public LoRALayer<T> LoRALayer => _loraLayer;

    /// <summary>
    /// Gets whether the base layer's parameters are frozen during training.
    /// </summary>
    /// <remarks>
    /// When true, only the LoRA parameters are trained, dramatically reducing
    /// memory requirements and training time. This is the typical use case for LoRA.
    /// </remarks>
    public bool IsBaseLayerFrozen => _freezeBaseLayer;

    /// <summary>
    /// Gets the rank of the low-rank decomposition.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The rank determines how many parameters the LoRA adaptation uses.
    /// Lower rank = fewer parameters = more efficient but less flexible.
    /// </para>
    /// <para>
    /// Typical values:
    /// - rank=1-4: Very efficient, minimal parameters
    /// - rank=8: Good balance (default for many applications)
    /// - rank=16-32: More flexibility, more parameters
    /// - rank=64+: Diminishing returns, approaching full fine-tuning
    /// </para>
    /// </remarks>
    public int Rank => _loraLayer.Rank;

    /// <summary>
    /// Gets the scaling factor (alpha) for the LoRA adaptation.
    /// </summary>
    /// <remarks>
    /// Alpha controls how strongly the LoRA adaptation affects the output.
    /// The actual LoRA contribution is scaled by alpha/rank.
    /// Common practice: alpha = rank (scaling factor of 1.0)
    /// </remarks>
    public double Alpha => Convert.ToDouble(_loraLayer.Alpha);

    /// <summary>
    /// Gets whether this adapter supports training.
    /// </summary>
    public override bool SupportsTraining => true;

    // Adapters that keep nothing computed from the base layer's weights, or compute it again in OnFrozenBaseRestored, can be
    // rebuilt before those weights are read. Others (an SVD initialization, for example) need them in the description.
    private protected override bool ExtraStateIncludes(object inner)
        => _freezeBaseLayer && ReferenceEquals(inner, _baseLayer) && HasConfigurableKind;

    // The adapters LoRAAdapterKind names.
    private bool HasConfigurableKind => IsConfigurableKind(GetType());

    internal static bool IsConfigurableKind(Type adapterType) => new[]
    {
        typeof(StandardLoRAAdapter<T>), typeof(LoRAPlusAdapter<T>), typeof(DoRAAdapter<T>), typeof(AdaLoRAAdapter<T>),
        typeof(VeRAAdapter<T>), typeof(LoHaAdapter<T>), typeof(LoKrAdapter<T>), typeof(QLoRAAdapter<T>)
    }.Any(kind => kind.IsAssignableFrom(adapterType));

    /// <summary>
    /// The share of the adapter's input values that training sets to zero at random, as PEFT's <c>lora_dropout</c> does. The
    /// wrapped layer always sees the whole input, and predictions use no dropout. 0 means none.
    /// </summary>
    public double Dropout { get; private set; }

    /// <summary>Sets <see cref="Dropout"/>, once, on a new adapter.</summary>
    internal void UseDropout(double rate)
    {
        if (rate == 0) return;
        if (!HasConfigurableKind) throw new NotSupportedException($"{GetType().Name} has no input dropout.");
        // A child like any other: it follows the training mode, and a seeded model draws the same masks again.
        _inputDropout = new DropoutLayer<T>(rate);
        RegisterSubLayer(_inputDropout);
        Dropout = rate;
    }

    /// <summary>What the adapter's own weights read: the input, with <see cref="Dropout"/> applied while training.</summary>
    private protected Tensor<T> AdapterInput(Tensor<T> input) => _inputDropout is null ? input : _inputDropout.Forward(input);

    /// <summary>Whether <see cref="AdapterInput"/> differs from the input now.</summary>
    private protected bool DropsInput => _inputDropout is { InTrainingMode: true };

    /// <summary>Called after the frozen base layer's saved weights were written back.</summary>
    private protected virtual void OnFrozenBaseRestored()
    {
    }

    int ILayerSerializationExtras<T>.ExtraParameterCount => _freezeBaseLayer ? _baseLayer.GetParameters().Length : 0;

    Vector<T> ILayerSerializationExtras<T>.GetExtraParameters()
    {
        return _freezeBaseLayer ? _baseLayer.GetParameters() : Vector<T>.Empty();
    }

    void ILayerSerializationExtras<T>.SetExtraParameters(Vector<T> extraParameters)
    {
        if (!_freezeBaseLayer)
        {
            return;
        }

        var expected = _baseLayer.GetParameters().Length;
        if (extraParameters.Length != expected)
        {
            throw new InvalidOperationException($"Expected {expected} extra parameters for frozen base layer, but got {extraParameters.Length}.");
        }

        _baseLayer.SetParameters(extraParameters);
        OnFrozenBaseRestored();
    }

    /// <summary>
    /// Initializes a new LoRA adapter base with the specified parameters.
    /// </summary>
    /// <param name="baseLayer">The layer to adapt with LoRA.</param>
    /// <param name="rank">The rank of the LoRA decomposition.</param>
    /// <param name="alpha">The LoRA scaling factor (defaults to rank if negative).</param>
    /// <param name="freezeBaseLayer">Whether to freeze the base layer's parameters during training.</param>
    /// <exception cref="ArgumentNullException">Thrown when baseLayer is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates the foundation for a LoRA adapter.
    ///
    /// Parameters:
    /// - baseLayer: The layer you want to make more efficient to fine-tune
    /// - rank: How much compression (lower = fewer parameters, less flexibility)
    /// - alpha: How strong the LoRA adaptation is
    /// - freezeBaseLayer: Whether to lock the original layer's weights (usually true for efficiency)
    ///
    /// Derived classes will call this constructor and then add their own layer-specific logic.
    /// </para>
    /// </remarks>
    protected LoRAAdapterBase(
        ILayer<T> baseLayer,
        int rank,
        double alpha = -1,
        bool freezeBaseLayer = true,
        bool usesStandardLoRAParameters = true)
        : this(baseLayer ?? throw new ArgumentNullException(nameof(baseLayer)),
               rank, alpha, freezeBaseLayer, usesStandardLoRAParameters,
               ResolveBaseInputShapeWithProvenance(baseLayer))
    {
    }

    /// <summary>
    /// Internal ctor that takes the resolved-input-shape result tuple from
    /// <see cref="ResolveBaseInputShapeWithProvenance"/>. The IsAuthoritative
    /// flag tells us whether the shape came from the layer itself (or its
    /// trainable parameters). An unresolved result remains deferred and is
    /// never used to allocate real weight tensors.
    /// </summary>
    private LoRAAdapterBase(
        ILayer<T> baseLayer, int rank, double alpha, bool freezeBaseLayer,
        bool usesStandardLoRAParameters,
        (int[] Shape, bool IsAuthoritative) resolvedInput)
        : base(resolvedInput.Shape, baseLayer.GetOutputShape())
    {
        // Read before anything below touches the wrapped layer.
        bool wrappedLayerTraining = baseLayer is not LayerBase<T> wrappedLayer || wrappedLayer.InTrainingMode;
        _baseLayer = baseLayer;
        _freezeBaseLayer = freezeBaseLayer;
        _usesStandardLoRAParameters = usesStandardLoRAParameters;

        // Only eagerly resolve when the shape we just gave the base ctor is
        // authoritative (came from the layer or its actual weights). A deferred
        // shape stays deferred; allocating against anything else would burn RNG
        // state and produce wrong-shape kernels.
        //
        // ALSO skip the eager resolve when the layer's TryDeclareShape()
        // oracle reports its parameters are already materialised
        // (AiDotNet#1370): the whole point of this block is weight
        // materialisation, and layers like MultiHeadAttentionLayer both
        // (a) don't need it (Q/K/V/O are allocated from ctor dims) and
        // (b) reject the rank-1 [features] shape the weight probe yields
        // (their OnFirstForward requires rank >= 2 input), so forcing
        // ResolveFromShape on them throws instead of helping.
        if (resolvedInput.IsAuthoritative
            && _baseLayer is LayerBase<T> baseLb
            && !baseLb.IsShapeResolved
            && !DeclaresShapeWithoutInput(baseLb))
        {
            var resolvedIn = GetInputShape();
            if (resolvedIn.Length > 0 && resolvedIn.All(d => d > 0))
                baseLb.ResolveFromShape(resolvedIn);
        }

        // Create the LoRA layer - derived classes may override this via CreateLoRALayer
        _loraLayer = CreateLoRALayer(rank, alpha);

        // Freezing is stated once, here. The generator discovers _baseLayer and _loraLayer as
        // sub-layers and that discovered set is authoritative, so a frozen base cannot be
        // expressed by declining to register it -- it is expressed by marking it frozen, which
        // keeps it in Forward and in the serialized layout while taking its weights out of the
        // parameter surface. ParameterCount, GetParameters and SetParameters then all fall out
        // of the one fold, so the adapter no longer maintains a shadow copy that has to be
        // re-packed after every update and can disagree with the count that describes it.
        // Register unconditionally. Doing this only on the frozen path left an UNFROZEN adapter
        // with no registered children at all, so its ParameterCount answered 0 instead of
        // base + LoRA. The frozen case looked correct purely because freezing happened to force
        // registration on the way past.
        EnsureSubLayersRegistered();
        if (!_usesStandardLoRAParameters)
        {
            FreezeSubLayerParameters(_loraLayer);
        }
        if (_freezeBaseLayer)
        {
            FreezeSubLayerParameters(_baseLayer);
        }

        // The adapter replaces the wrapped layer in its network, so it takes over that layer's execution mode.
        // A layer starts in training mode, so without this an adapter added to a network in eval mode ran its
        // sub-layers in training mode (dropout on, two identical forwards differing) until the next
        // SetTrainingMode call on the network.
        SetTrainingMode(wrappedLayerTraining);
    }

    /// <summary>
    /// Creates the LoRA layer for this adapter.
    /// </summary>
    /// <param name="rank">The rank of the LoRA decomposition.</param>
    /// <param name="alpha">The LoRA scaling factor.</param>
    /// <returns>A LoRA layer configured for this adapter.</returns>
    /// <remarks>
    /// <para>
    /// This method can be overridden by derived classes to customize LoRA layer creation.
    /// By default, it creates a standard LoRA layer with the adapter's input and output dimensions.
    /// </para>
    /// <para><b>For Beginners:</b> This creates the "correction layer" that learns adaptations.
    ///
    /// Different adapter types might need different LoRA layer configurations:
    /// - Dense layers: Standard 1D LoRA
    /// - Convolutional layers: LoRA with spatial dimensions
    /// - Attention layers: LoRA for query/key/value projections
    ///
    /// This method lets each adapter type create the right kind of LoRA layer.
    /// </para>
    /// </remarks>
    private static int InferInputSizeFromWeights(ILayer<T>? baseLayer, IReadOnlyList<Tensor<T>> weights)
    {
        TryInferBothDimsFromWeights(baseLayer, weights, out var inSize, out _);
        return inSize;
    }

    /// <summary>
    /// Try to infer BOTH input and output dimensions from the base layer's
    /// trainable weight matrix in a single pass. Returns true when at least
    /// one dimension was resolved.
    /// </summary>
    /// <remarks>
    /// FullyConnectedLayer&lt;T&gt; stores weights as [outputSize, inputSize];
    /// DenseLayer&lt;T&gt; and the LoRA test suite's canonical convention store
    /// weights as [inputSize, outputSize]. For Conv (rank ≥ 3) we use the
    /// [outC, inC, ...spatial] convention so axis 1 is input channels and
    /// axis 0 is output channels. A single weight matrix yields both dims —
    /// extracting them together replaces the prior pattern that read the
    /// fan-in axis only and then fabricated outputSize via heuristics
    /// (review #1368: "try harder before falling back").
    /// </remarks>
    private static bool TryInferBothDimsFromWeights(
        ILayer<T>? baseLayer,
        IReadOnlyList<Tensor<T>> weights,
        out int inputSize,
        out int outputSize)
    {
        inputSize = -1;
        outputSize = -1;

        // A graph layer states its feature widths directly, and its weight layout is not the Dense / Conv one a
        // shape probe assumes: GraphAttentionLayer stores [numHeads, inputFeatures, outputFeatures], which the
        // rank-3 (Conv) rule below would read as outputSize = numHeads.
        // A graph layer that adapts its primary weight inside its forward sizes the factors from that weight
        // (GIN's first MLP weight is [inputFeatures, mlpHiddenDim]).
        if (baseLayer is IPrimaryWeightDeltaGraphLayer<T> deltaLayer && deltaLayer.PrimaryWeightShape.Rows > 0
            && deltaLayer.PrimaryWeightShape.Columns > 0)
        {
            inputSize = deltaLayer.PrimaryWeightShape.Rows;
            outputSize = deltaLayer.PrimaryWeightShape.Columns;
            return true;
        }

        if (baseLayer is IGraphConvolutionLayer<T> graphLayer && graphLayer.InputFeatures > 0 && graphLayer.OutputFeatures > 0)
        {
            inputSize = graphLayer.InputFeatures;
            outputSize = graphLayer.OutputFeatures;
            return true;
        }

        if (weights.Count == 0) return false;

        // Find the first WEIGHT-MATRIX-shaped tensor (rank >= 2). A naive
        // weights[0] inspection breaks when the first parameter is a 1-D
        // bias / LayerNorm gamma — those have outSize as their only axis,
        // so reading [0] would return outSize as inputSize and produce wrong
        // adapter dimensions on every Dense layer once lazily resolved.
        // Scan for the first rank-≥-2 tensor first; only if none is found
        // do we fall back to the rank-1 case (LayerNorm/BatchNorm: in == out).
        Tensor<T>? matrix = null;
        for (int i = 0; i < weights.Count; i++)
        {
            if (weights[i].Shape.Length >= 2)
            {
                matrix = weights[i];
                break;
            }
        }

        if (matrix is null)
        {
            // No weight matrix — fall back to the first 1-D tensor's length
            // (LayerNorm / BatchNorm wrappers where in == out).
            var w0 = weights[0];
            if (w0.Shape.Length == 1 && w0.Shape[0] > 0)
            {
                inputSize = w0.Shape[0];
                outputSize = w0.Shape[0];
                return true;
            }
            return false;
        }

        if (matrix.Shape.Length == 2)
        {
            if (baseLayer is FullyConnectedLayer<T>)
            {
                if (matrix.Shape[0] > 0) outputSize = matrix.Shape[0];
                if (matrix.Shape[1] > 0) inputSize = matrix.Shape[1];
            }
            else
            {
                // DenseLayer convention: [inputSize, outputSize].
                if (matrix.Shape[0] > 0) inputSize = matrix.Shape[0];
                if (matrix.Shape[1] > 0) outputSize = matrix.Shape[1];
            }
            return BothDimsResolved(inputSize, outputSize);
        }

        // Conv weight convention (rank ≥ 3): [outC, inC, ...spatial].
        if (matrix.Shape[0] > 0) outputSize = matrix.Shape[0];
        if (matrix.Shape[1] > 0) inputSize = matrix.Shape[1];
        return BothDimsResolved(inputSize, outputSize);
    }

    /// <summary>
    /// Contract helper for <see cref="TryInferBothDimsFromWeights"/>: bool
    /// return is true iff BOTH dims were resolved (review #1368 C6WO4 /
    /// C6WPP / C7mmB / C7G8-). Partial resolutions (only one dim positive)
    /// are still surfaced via the out params for callers that want
    /// best-effort information, but the bool reflects "is this layer
    /// fully shape-known from its weight matrix?" — which is what the
    /// CreateLoRALayer / InferInputSizeFromWeights call sites need.
    /// </summary>
    private static bool BothDimsResolved(int inputSize, int outputSize)
    {
        return inputSize > 0 && outputSize > 0;
    }

    /// <summary>
    /// Returns the base-input shape and whether it came from an authoritative source: either the
    /// wrapped layer's resolved shape or an actual parameter tensor. An unresolved shape remains
    /// unresolved; this method never fabricates a width from the output size.
    /// </summary>
    private static (int[] Shape, bool IsAuthoritative) ResolveBaseInputShapeWithProvenance(ILayer<T> baseLayer)
    {
        var shape = baseLayer.GetInputShape();
        if (shape.Length > 0 && shape.All(d => d > 0)) return (shape, true);

        if (baseLayer is LayerBase<T> layerBase)
        {
            int inferred = InferInputSizeFromWeights(
                baseLayer,
                layerBase.GetTrainableParametersWithoutMaterialization());
            if (inferred > 0) return (new[] { inferred }, true);

            // A lazy affine layer may have received a flat checkpoint before its input width was
            // known. LayerBase marks that payload explicitly; for Dense/FC the exact inverse of
            // total = input*output + bias(output) recovers the width without a heuristic or a
            // warm-up forward. Resolving from this authoritative value materializes the generated
            // slots, and LayerBase then replays the parked payload into them.
            int deferredLength = layerBase.DeferredParameterPayloadLength;
            var deferredOutputShape = baseLayer.GetOutputShape();
            int outputSize = deferredOutputShape.Length > 0
                ? deferredOutputShape[deferredOutputShape.Length - 1]
                : -1;
            if (deferredLength > outputSize && outputSize > 0
                && (baseLayer is DenseLayer<T> || baseLayer is FullyConnectedLayer<T>)
                && (deferredLength - outputSize) % outputSize == 0)
            {
                int exactInputSize = (deferredLength - outputSize) / outputSize;
                if (exactInputSize > 0) return (new[] { exactInputSize }, true);
            }
        }

        return (shape.Length == 0 ? new[] { -1 } : shape, false);
    }

    /// <summary>
    /// Exception-safe probe of the <see cref="LayerBase{T}.TryDeclareShape"/> oracle:
    /// <c>true</c> means the layer's parameters are materialised without needing a
    /// synthetic input shape forced on it. A throwing oracle is treated as
    /// <c>false</c> so the ctor falls back to the pre-existing eager-resolve path.
    /// </summary>
    private static bool DeclaresShapeWithoutInput(LayerBase<T> layer)
    {
        try
        {
            return layer.TryDeclareShape();
        }
        catch (Exception ex) when (
            ex is not OperationCanceledException
            && ex is not OutOfMemoryException
            && ex is not StackOverflowException)
        {
            return false;
        }
    }

    protected virtual LoRALayer<T> CreateLoRALayer(int rank, double alpha)
    {
        // Resolution strategy: try every authoritative source for each
        // dimension BEFORE falling through to a ShapeDeferred error. Callers
        // either get the right dimensions from real state or a clear readiness
        // result naming the unresolved layer.
        //
        // Sources, in preference order:
        //   1. Weight-matrix probe (TryInferBothDimsFromWeights): a
        //      rank-≥-2 trainable tensor gives both dims via the
        //      Dense / FullyConnected / Conv convention.
        //   2. Shape API (GetInputShape / GetOutputShape) using the
        //      last-axis-is-features rule so batched shapes like
        //      [batch, features] return features, not batch.
        //   3. Rank-1 fallback (LayerNorm / BatchNorm where in == out)
        //      already handled inside TryInferBothDimsFromWeights.
        int inputSize = -1;
        int outputSize = -1;

        // 1. Weight matrix
        if (_baseLayer is LayerBase<T> layerBase)
        {
            var weights = layerBase.GetTrainableParametersWithoutMaterialization();
            if (TryInferBothDimsFromWeights(_baseLayer, weights, out var winSize, out var woutSize))
            {
                if (winSize > 0) inputSize = winSize;
                if (woutSize > 0) outputSize = woutSize;
            }
        }

        // 2. Shape API — multi-dim shapes have the feature axis as the
        // LAST element, NOT [0] (which is typically batch). Reading [0]
        // would silently feed the batch dim into LoRALayer as
        // inputSize/outputSize, which then crashes on first forward with
        // "Input size N does not match expected input size 1".
        if (inputSize <= 0)
        {
            var inShape = GetInputShape();
            if (inShape.Length > 0)
            {
                inputSize = inShape.Length == 1
                    ? inShape[0]
                    : inShape[inShape.Length - 1];
            }
        }
        if (outputSize <= 0)
        {
            var outShape = GetOutputShape();
            if (outShape.Length > 0)
            {
                outputSize = outShape.Length == 1
                    ? outShape[0]
                    : outShape[outShape.Length - 1];
            }
        }

        // If either dimension is still unresolved, report shape readiness instead of silently
        // constructing factors with a made-up width. Builder/configuration paths resolve or skip
        // lazy targets before wrapping; a direct caller can run a first forward, call
        // ResolveFromShape, or restore a shape-describing parameter payload first.
        if (inputSize <= 0 || outputSize <= 0)
        {
            throw new InvalidOperationException(
                $"LoRAAdapterBase.CreateLoRALayer cannot resolve " +
                (inputSize <= 0 && outputSize <= 0
                    ? "either input or output dimension"
                    : inputSize <= 0 ? "the input dimension" : "the output dimension") +
                $" for base layer of type {_baseLayer.GetType().Name}. " +
                $"Probe results: weight-matrix infer yielded inputSize={inputSize}, outputSize={outputSize} " +
                $"(<=0 means the probe couldn't determine that dim); " +
                $"GetInputShape() returned [{string.Join(", ", GetInputShape())}]; " +
                $"GetOutputShape() returned [{string.Join(", ", GetOutputShape())}]. " +
                "Parameter readiness is ShapeDeferred; resolve the wrapped layer from a real input, " +
                "an explicit shape, or a shape-describing restore before constructing the adapter.");
        }
        return new LoRALayer<T>(inputSize, outputSize, rank, alpha);
    }

    /// <summary>
    /// Performs the forward pass through both base and LoRA layers.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Sum of base layer output and LoRA output.</returns>
    /// <remarks>
    /// <para>
    /// The forward pass computes: output = base_layer(input) + lora_layer(input)
    /// </para>
    /// <para><b>For Beginners:</b> This runs the input through both the original layer and the
    /// LoRA correction layer, then adds their outputs together. The result is the original
    /// behavior plus the learned adaptation.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Forward through base layer
        Tensor<T> baseOutput = _baseLayer.Forward(input);

        // Forward through LoRA layer
        Tensor<T> loraOutput = _loraLayer.Forward(AdapterInput(input));

        // Sum the outputs (vectorized)
        return Engine.TensorAdd(baseOutput, loraOutput);
    }

    /// <summary>
    /// Updates parameters using the specified learning rate.
    /// </summary>
    /// <param name="learningRate">The learning rate for parameter updates.</param>
    public override void UpdateParameters(T learningRate)
    {
        // Always update LoRA layer
        _loraLayer.UpdateParameters(learningRate);

        // Only update base layer if not frozen
        if (!_freezeBaseLayer)
        {
            _baseLayer.UpdateParameters(learningRate);
        }

    }

    /// <summary>
    /// Merges the LoRA adaptation into the base layer and returns the merged layer.
    /// </summary>
    /// <returns>A new layer with LoRA weights merged into the base layer's weights.</returns>
    /// <remarks>
    /// <para>
    /// This method must be implemented by derived classes to handle layer-type-specific
    /// merging logic. Each type of adapter (Dense, Convolutional, etc.) needs to know
    /// how to combine its LoRA weights with the base layer's weights.
    /// </para>
    /// <para><b>For Beginners:</b> This "bakes in" your LoRA adaptation to create a regular layer.
    /// After training with LoRA, you can merge the adaptation into the original weights for:
    /// - Faster inference (no need to compute LoRA separately)
    /// - Simpler deployment (single layer instead of two)
    /// - Compatibility with systems that don't support LoRA
    ///
    /// Each layer type implements this differently because they have different internal structures.
    /// </para>
    /// </remarks>
    public abstract ILayer<T> MergeToOriginalLayer();

    /// <summary>
    /// Helper method to create a merged layer by cloning the base layer and updating its parameters.
    /// </summary>
    /// <param name="mergedParams">The merged parameters to set on the cloned layer.</param>
    /// <returns>A cloned layer with merged parameters and preserved activation function.</returns>
    /// <exception cref="InvalidOperationException">Thrown when base layer is not DenseLayer or FullyConnectedLayer.</exception>
    /// <remarks>
    /// <para>
    /// This helper method preserves the activation function and other settings from the base layer
    /// by using Clone() instead of creating a new layer. This ensures the merged layer behaves
    /// identically to the original adapted layer.
    /// </para>
    /// <para><b>For Beginners:</b> This is a utility method that derived classes can use to create
    /// a properly merged layer without duplicating the Clone() pattern everywhere.
    /// </para>
    /// </remarks>
    protected ILayer<T> CreateMergedLayerWithClone(Vector<T> mergedParams)
    {
        DenseLayer<T>? denseBase = _baseLayer as DenseLayer<T>;
        FullyConnectedLayer<T>? fcBase = _baseLayer as FullyConnectedLayer<T>;

        if (denseBase != null)
        {
            ILayer<T> merged = denseBase.Clone();
            merged.SetParameters(mergedParams);
            return merged;
        }
        else if (fcBase != null)
        {
            ILayer<T> merged = fcBase.Clone();
            merged.SetParameters(mergedParams);
            return merged;
        }
        else
        {
            throw new InvalidOperationException(
                $"Base layer type {_baseLayer.GetType().Name} is not supported for merging. " +
                "Only DenseLayer and FullyConnectedLayer are currently supported.");
        }
    }

    /// <summary>
    /// Adds a weight delta, laid out in the base layer's parameter order, to the leading weight block
    /// of a flat parameter vector and keeps the trailing parameters (biases) unchanged.
    /// </summary>
    /// <param name="baseParams">The base layer's flat parameters ([weights..., biases...]).</param>
    /// <param name="weightDelta">The weight delta whose row-major flattening matches the weight block.</param>
    /// <param name="weightCount">The number of leading weight parameters.</param>
    /// <returns>A new parameter vector with the delta added to the weights.</returns>
    private protected Vector<T> AddFlatWeightsToParameters(Vector<T> baseParams, Matrix<T> weightDelta, int weightCount)
    {
        if (weightDelta.Rows * weightDelta.Columns != weightCount)
        {
            throw new ArgumentException(
                $"Weight delta has {weightDelta.Rows * weightDelta.Columns} elements but the weight block has {weightCount}.",
                nameof(weightDelta));
        }

        Vector<T> mergedWeights = Engine.Add(baseParams.GetSubVector(0, weightCount), weightDelta.ToRowVector());
        int trailingCount = baseParams.Length - weightCount;
        return trailingCount > 0
            ? Vector<T>.Concatenate(mergedWeights, baseParams.GetSubVector(weightCount, trailingCount))
            : mergedWeights;
    }

    /// <summary>
    /// Gets whether the wrapped layer stores its flat weight block output-major ([outputSize, inputSize]),
    /// as <see cref="FullyConnectedLayer{T}"/> does. <see cref="DenseLayer{T}"/> stores it input-major.
    /// </summary>
    private protected bool BaseWeightsAreOutputMajor => _baseLayer is FullyConnectedLayer<T>;

    /// <summary>
    /// Adds an input-major ([inputSize, outputSize], the <see cref="LoRALayer{T}.MergeWeights"/> layout)
    /// weight delta to the base layer's flat parameters, transposing it first when the base layer stores
    /// its weights output-major. Trailing parameters (biases) are kept unchanged.
    /// </summary>
    private protected Vector<T> AddInputMajorDeltaToParameters(Vector<T> baseParams, Matrix<T> inputMajorDelta, int weightCount)
        => AddFlatWeightsToParameters(
            baseParams, BaseWeightsAreOutputMajor ? Engine.MatrixTranspose(inputMajorDelta) : inputMajorDelta, weightCount);

    /// <summary>
    /// Adds an output-major ([outputSize, inputSize]) weight delta to the base layer's flat parameters,
    /// transposing it first when the base layer stores its weights input-major. Biases are kept unchanged.
    /// </summary>
    private protected Vector<T> AddOutputMajorDeltaToParameters(Vector<T> baseParams, Matrix<T> outputMajorDelta, int weightCount)
        => AddFlatWeightsToParameters(
            baseParams, BaseWeightsAreOutputMajor ? outputMajorDelta : Engine.MatrixTranspose(outputMajorDelta), weightCount);

    /// <summary>
    /// Reads the leading weight block of the base layer's flat parameters as an output-major
    /// [outputSize, inputSize] matrix, whatever order the base layer stores it in.
    /// </summary>
    private protected Matrix<T> ReadOutputMajorBaseWeights(Vector<T> baseParams, int outputSize, int inputSize)
    {
        int weightCount = inputSize * outputSize;
        if (baseParams.Length < weightCount)
        {
            throw new ArgumentException(
                $"Base parameters have {baseParams.Length} values but the weight block needs {weightCount}.",
                nameof(baseParams));
        }

        Tensor<T> flat = Tensor<T>.FromVector(baseParams.GetSubVector(0, weightCount));
        return BaseWeightsAreOutputMajor
            ? Engine.Reshape(flat, [outputSize, inputSize]).ToMatrix()
            : Engine.MatrixTranspose(Engine.Reshape(flat, [inputSize, outputSize]).ToMatrix());
    }

    /// <summary>
    /// Replaces the leading weight block of the base layer's flat parameters with an output-major
    /// [outputSize, inputSize] matrix written in the base layer's own order; biases are kept unchanged.
    /// </summary>
    private protected Vector<T> ReplaceBaseWeightsWithOutputMajor(Vector<T> baseParams, Matrix<T> outputMajorWeights)
    {
        Vector<T> flatWeights = (BaseWeightsAreOutputMajor ? outputMajorWeights : Engine.MatrixTranspose(outputMajorWeights)).ToRowVector();
        int trailingCount = baseParams.Length - flatWeights.Length;
        return trailingCount > 0
            ? Vector<T>.Concatenate(flatWeights, baseParams.GetSubVector(flatWeights.Length, trailingCount))
            : flatWeights;
    }

    /// <summary>
    /// The base layer's bias broadcast to [batchSize, outputSize], or <c>null</c> when it has no bias
    /// block (for example a <see cref="DenseLayer{T}"/> built without a bias).
    /// </summary>
    private protected Tensor<T>? BaseBiasRows(Vector<T> baseParams, int weightCount, int outputSize, int batchSize)
    {
        if (baseParams.Length < weightCount + outputSize)
        {
            return null;
        }

        Tensor<T> bias = Engine.Reshape(Tensor<T>.FromVector(baseParams.GetSubVector(weightCount, outputSize)), [1, outputSize]);
        return Engine.TensorBroadcastTo(bias, [batchSize, outputSize]);
    }

    /// <summary>
    /// Merges LoRA weights into the base layer for DenseLayer or FullyConnectedLayer.
    /// </summary>
    /// <returns>A new layer with merged weights.</returns>
    /// <exception cref="InvalidOperationException">Thrown when base layer is not DenseLayer or FullyConnectedLayer.</exception>
    /// <remarks>
    /// <para>
    /// This helper method implements the standard LoRA merge logic for Dense and FullyConnected layers:
    /// 1. Get LoRA weight contribution from low-rank matrices
    /// 2. Add to base layer weights element-wise
    /// 3. Preserve biases unchanged
    /// 4. Create new layer with merged parameters
    /// </para>
    /// <para><b>For Beginners:</b> This combines the base weights with the LoRA adaptation,
    /// creating a single layer that doesn't need the adapter anymore. Useful for deployment!
    /// </para>
    /// </remarks>
    protected ILayer<T> MergeToDenseOrFullyConnected()
    {
        DenseLayer<T>? denseBase = _baseLayer as DenseLayer<T>;
        FullyConnectedLayer<T>? fcBase = _baseLayer as FullyConnectedLayer<T>;

        if (denseBase == null && fcBase == null)
        {
            throw new InvalidOperationException(
                $"{GetType().Name} merging only supports DenseLayer or FullyConnectedLayer base layers");
        }

        // Get the LoRA weight contribution
        Matrix<T> loraWeights = _loraLayer.MergeWeights();

        // Get base layer parameters
        Vector<T> baseParams = _baseLayer.GetParameters();

        // Calculate dimensions
        int inputSize = GetInputShape()[0];
        int outputSize = GetOutputLayerShape().RequireConcrete("Sizing a LoRA adapter's low-rank factors")[0];
        int weightCount = inputSize * outputSize;

        // Merge weights — loraWeights from MergeWeights() is [inputSize, outputSize].
        // DenseLayer stores weights as [inputSize, outputSize] (input-major).
        // FullyConnectedLayer stores weights as [outputSize, inputSize] (output-major).
        bool isOutputMajor = _baseLayer is FullyConnectedLayer<T>;
        Vector<T> mergedParams = AddFlatWeightsToParameters(
            baseParams, isOutputMajor ? loraWeights.Transpose() : loraWeights, weightCount);

        // Use helper to clone base layer and preserve activation function
        return CreateMergedLayerWithClone(mergedParams);
    }

    /// <summary>
    /// Resets the internal state of both the base layer and LoRA layer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This clears the memory of both the base layer and the LoRA layer.
    /// It's useful when starting to process a completely new, unrelated batch of data.
    /// </para>
    /// </remarks>
    public override void ResetState()
    {
        _baseLayer.ResetState();
        _loraLayer.ResetState();
    }

    /// <summary>
    /// Persists the inner-layer type name and shape so DeserializationHelper
    /// can reconstruct the WRAPPED base layer with the right concrete type
    /// instead of the prior <c>DenseLayer&lt;T&gt;</c> placeholder. This is
    /// the round-trip path for issue #1239's wrapped-layer concern: every
    /// LoRA adapter (35 implementations as of this commit, all derived from
    /// this base) inherits this metadata persistence automatically.
    /// </summary>
    /// <remarks>
    /// <para>
    /// What's persisted:
    /// <list type="bullet">
    /// <item><b>InnerLayerTypeName</b> — the wrapped layer's short type
    /// name (<see cref="System.Type.Name"/>, e.g., <c>DenseLayer`1</c>),
    /// generic-arity suffix included, no namespace prefix. This is the
    /// form <c>DeserializationHelper.LayerTypes</c> is keyed on, so the
    /// recursive <c>CreateLayerFromType</c> lookup resolves against
    /// it. Fully-qualified or assembly-qualified names would break
    /// that lookup.</item>
    /// <item><b>InnerLayerInputShape</b> / <b>InnerLayerOutputShape</b>
    /// — comma-separated dim lists. Used as the recursive deser call's
    /// inputShape / outputShape parameters.</item>
    /// <item><b>Rank</b> / <b>Alpha</b> / <b>FreezeBaseLayer</b> — LoRA
    /// adapter scalar config that doesn't depend on the inner layer.</item>
    /// </list>
    /// </para>
    /// <para>
    /// What's NOT persisted by this base method (subclasses with extra
    /// state must override and chain): adapter-specific fields like
    /// VBLoRA's bank indices, AdaLoRA's importance scores, DyLoRA's
    /// rank schedule, MoRA's hash table size, etc. Subclass overrides
    /// should call <c>base.GetMetadata()</c> first then add their own.
    /// </para>
    /// <para>
    /// Frozen-base inner-layer parameter VALUES round-trip via the
    /// existing <see cref="ILayerSerializationExtras{T}"/> path
    /// (<see cref="ILayerSerializationExtras{T}.GetExtraParameters"/>);
    /// non-frozen inner-layer parameters are part of the wrapper's flat
    /// <see cref="GetParameters"/> output already.
    /// </para>
    /// </remarks>
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();

        // Inner layer's runtime type name. Strip any assembly qualification
        // and namespace prefix so it matches what DeserializationHelper's
        // LayerTypes dictionary keys on (Type.Name, generic-arity suffix
        // included).
        metadata["InnerLayerTypeName"] = _baseLayer.GetType().Name;
        if (Dropout > 0) metadata[nameof(Dropout)] = Dropout.ToString("R", System.Globalization.CultureInfo.InvariantCulture);

        // Shape strings as comma-joined int lists (mirrors the format
        // used by other layer GetMetadata sites that round-trip arrays).
        var innerInput = _baseLayer.GetInputShape();
        var innerOutput = _baseLayer.GetOutputShape();
        metadata["InnerLayerInputShape"] = string.Join(",", innerInput);
        metadata["InnerLayerOutputShape"] = string.Join(",", innerOutput);

        // LoRA-specific scalars. Rank reads from the LoRA layer; alpha
        // is the scaling factor (already exposed publicly); FreezeBaseLayer
        // controls whether the base's params count toward Parameters.
        // Use InvariantCulture for numeric serialization so the round-trip
        // works on locales where ',' is the decimal separator (German,
        // French, etc.) — the deser side parses with TryGetDouble which
        // also uses invariant rules.
        metadata["Rank"] = _loraLayer.Rank.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Alpha"] = Convert.ToDouble(_loraLayer.Alpha).ToString("G", System.Globalization.CultureInfo.InvariantCulture);
        metadata["FreezeBaseLayer"] = _freezeBaseLayer.ToString();

        return metadata;
    }
}
