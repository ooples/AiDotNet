using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Pre-Layer-Normalization transformer block with RMSNorm and a caller-supplied
/// self-attention sublayer. Matches the decoder-style architecture used by T5,
/// LLaMA, Gemma, Qwen2, and ChatGLM3 text encoders / language models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Block structure (Raffel 2020 §2.1, Touvron 2023 §2.2):
/// </para>
/// <list type="number">
/// <item>y = x + Attn(RMSNorm(x))</item>
/// <item>z = y + FFN(RMSNorm(y))</item>
/// </list>
/// <para>
/// The attention sublayer is injected through the constructor so the same
/// block class supports T5's relative-bias attention, Gemma's RoPE
/// multi-head attention, Qwen2's RoPE grouped-query attention, and
/// ChatGLM3's RoPE multi-query attention. The FFN is a paper-canonical
/// two-matrix linear → activation → linear stack with no biases (matching
/// the T5 / LLaMA / Gemma / Qwen2 / ChatGLM3 convention).
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = false, TestInputShape = "1, 4, 8", TestConstructorArgs = "8, 16, new AiDotNet.NeuralNetworks.Layers.MultiHeadAttentionLayer<double>(2, 4)")]
// Roles from this block's own forward: "Self-attention sublayer expects [B, S, H] (or [S, H])", so one
// declaration with BatchOptional covers both ranks. Time rather than Length because the block is built
// for causal decoder stacks (T5 / LLaMA / Gemma / Qwen2), where the sequence axis IS temporal.
//
// No OutputAxesFor is written by hand, and that is the whole claim: the pre-LN residual form
// x + Attn(RMSNorm(x)) then y + FFN(RMSNorm(y)) is a sum of terms that each carry x's shape, and the
// forward's final Engine.Reshape(ffnDownOut, afterAttnShape) makes that explicit - the FFN result is
// reshaped BACK to the post-attention shape before the second residual add. In and out are identical at
// every axis, so the generated Same(role) per axis is exactly right.
//
// Deliberately NOT Fixed(_hiddenSize) on the feature axis. The width is pinned by the parameters, but
// declaring it Fixed would say the block RESIZES the feature axis; it does not - it requires that width
// and returns it. Same(Features) is what the arithmetic does. The sequence axis is likewise Same and not
// pinned, matching OnFirstForward's own note that "the sequence axis stays dynamic".
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class PreLNTransformerBlock<T> : LayerBase<T>, IShapeContract, ILayerSerializationExtras<T>
{
    // Every child reads the block input; only the down-projection reads the expanded width.
    // Chained sizing walked registration order instead and built the second projection from
    // the first's output, so a restore met a differently shaped layer than the checkpoint.
    [SubLayerInput("_hiddenSize")]
    private readonly RMSNormalizationLayer<T> _norm1;
    // Non-readonly so the inference optimizer can swap the attention sublayer in place (e.g.
    // GroupedQueryAttentionLayer -> CachedGroupedQueryAttention for KV-cached decode) via ReplaceAttention,
    // the same contract TransformerEncoderBlock uses.
    [SubLayerInput("1, _hiddenSize")]
    private LayerBase<T> _attention;
    [SubLayerInput("_hiddenSize")]
    private readonly RMSNormalizationLayer<T> _norm2;
    [SubLayerInput("_hiddenSize")]
    private LayerBase<T>? _ffnGate;
    [SubLayerInput("_hiddenSize")]
    private LayerBase<T> _ffnUp;
    [SubLayerInput("_ffnDim")]
    private LayerBase<T> _ffnDown;
    // The FFN activation normally runs inside the gate (or, without a gate, the up-projection). Once that projection is
    // replaced the replacement is linear and the block applies the activation: an adapter corrects the projection, and a
    // correction added after the activation would be another function than the one its merged weights compute.
    private bool _activatesProjection;
    private readonly IActivationFunction<T> _ffnActivation;
    private readonly bool _gated;

    /// <summary>Construction state: whether the FFN projections add a bias.</summary>
    private readonly BiasMode _ffnBiasMode;

    /// <summary>Construction state: the 'normEpsilon' the layer was built with.</summary>
    private readonly double _normEpsilon;
    private readonly int _hiddenSize;
    private readonly int _ffnDim;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>The pre-attention RMSNorm sublayer (exposed for tensor-parallel serving partitioning).</summary>
    public RMSNormalizationLayer<T> Norm1 => _norm1;

    /// <summary>The pre-FFN RMSNorm sublayer (exposed for tensor-parallel serving partitioning).</summary>
    public RMSNormalizationLayer<T> Norm2 => _norm2;

    /// <summary>The self-attention sublayer (exposed for tensor-parallel serving partitioning).</summary>
    public LayerBase<T> AttentionLayer => _attention;

    /// <summary>
    /// Swaps the attention sublayer in place (e.g. the inference optimizer replacing
    /// <see cref="GroupedQueryAttentionLayer{T}"/> with a KV-cached
    /// <see cref="AiDotNet.Inference.PagedAttention.CachedGroupedQueryAttention{T}"/> for incremental decode).
    /// Keeps the registered-sublayer set consistent so parameter enumeration still discovers the block's weights.
    /// </summary>
    public void ReplaceAttention(LayerBase<T> replacement)
    {
        if (replacement is null) throw new ArgumentNullException(nameof(replacement));
        UnregisterSubLayer(_attention);
        _attention = replacement;
        RegisterInOrder();
    }

    // Always in the constructor's order: a saved block's weights are matched to its children by position.
    private void RegisterInOrder()
    {
        foreach (var layer in new[] { _norm1, _attention, _norm2, _ffnGate, _ffnUp, _ffnDown })
        {
            if (layer is null) continue;
            UnregisterSubLayer(layer);
            RegisterSubLayer(layer);
        }
    }

    /// <summary>
    /// The FFN gate-projection DenseLayer (hidden -&gt; ffnDim, activation), present only in
    /// gated SwiGLU mode; <c>null</c> for the classic two-matrix FFN. Exposed for
    /// tensor-parallel serving partitioning and pretrained weight loading.
    /// </summary>
    public DenseLayer<T>? FfnGate => _ffnGate is null ? null : AsDense(_ffnGate);

    /// <summary>
    /// Whether the FFN is a gated SwiGLU (LLaMA/Mistral/Qwen2: <c>down(act(gate(x)) * up(x))</c>)
    /// rather than the classic two-matrix <c>down(act(up(x)))</c>.
    /// </summary>
    public bool IsGated => _gated;

    /// <summary>Whether the FFN projections add a bias, as requested at construction.</summary>
    internal BiasMode FfnBiasMode => _ffnBiasMode;

    /// <summary>The FFN up-projection DenseLayer (hidden -&gt; ffnDim). In gated mode this is the
    /// linear value path (no activation); in classic mode it carries the FFN activation.</summary>
    public DenseLayer<T> FfnUp => AsDense(_ffnUp);

    /// <summary>The FFN down-projection DenseLayer (ffnDim -&gt; hidden, identity).</summary>
    public DenseLayer<T> FfnDown => AsDense(_ffnDown);

    /// <summary>The FFN activation function applied after the up-projection.</summary>
    public IActivationFunction<T> FfnActivation => _ffnActivation;

    /// <summary>The FFN hidden dimension.</summary>
    public int FfnDim => _ffnDim;

    /// <summary>The model (input/output) feature dimension.</summary>
    public int HiddenSize => _hiddenSize;

    /// <summary>
    /// Initialises a pre-LN transformer block.
    /// </summary>
    /// <param name="hiddenSize">Input/output feature dimension.</param>
    /// <param name="ffnDim">Hidden dimension of the FFN (typically 4× hiddenSize for T5,
    /// 8/3 × hiddenSize for SwiGLU-style FFNs in LLaMA/Gemma).</param>
    /// <param name="attention">Pre-constructed self-attention sublayer. The caller
    /// chooses the attention variant: <see cref="T5RelativeBiasAttentionLayer{T}"/>
    /// for T5/DistilledT5, <see cref="MultiHeadAttentionLayer{T}"/> with
    /// <c>ConfigurePositionalEncoding(Rotary)</c> for Gemma, or
    /// <see cref="GroupedQueryAttentionLayer{T}"/> for Qwen2/ChatGLM3.</param>
    /// <param name="ffnActivation">FFN activation function. Paper canonical:
    /// <see cref="GELUActivation{T}"/> for T5/DistilledT5,
    /// <see cref="SiLUActivation{T}"/> for Gemma/Qwen2/ChatGLM3.</param>
    /// <param name="gated">Whether the FFN is gated (SwiGLU/GeGLU).</param>
    /// <param name="ffnBiasMode">Whether the FFN projections add a bias. <see cref="BiasMode.Auto"/> (the default) keeps
    /// the biases this block has always had; <see cref="BiasMode.Never"/> builds the bias-free FFN of LLaMA, Qwen2,
    /// Mistral and T5, whose parameter count then matches those checkpoints exactly.</param>
    public PreLNTransformerBlock(
        int hiddenSize,
        int ffnDim,
        LayerBase<T> attention,
        IActivationFunction<T>? ffnActivation,
        bool gated,
        BiasMode ffnBiasMode)
        : this(hiddenSize, ffnDim, attention, ffnActivation, gated, DefaultNormEpsilon, ffnBiasMode)
    {
    }

    /// <summary>
    /// Initialises a pre-LN transformer block whose FFN projections keep their biases (<see cref="BiasMode.Auto"/>).
    /// </summary>
    /// <param name="hiddenSize">Input/output feature dimension.</param>
    /// <param name="ffnDim">Hidden dimension of the FFN.</param>
    /// <param name="attention">Pre-constructed self-attention sublayer.</param>
    /// <param name="ffnActivation">FFN activation function, or null for the default.</param>
    /// <param name="gated">Whether the FFN is gated (SwiGLU/GeGLU).</param>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider required-argument one.
#pragma warning disable RS0027
    public PreLNTransformerBlock(
        int hiddenSize,
        int ffnDim,
        LayerBase<T> attention,
        IActivationFunction<T>? ffnActivation = null,
        bool gated = false)
        : this(hiddenSize, ffnDim, attention, ffnActivation, gated, BiasMode.Auto)
    {
    }
#pragma warning restore RS0027

    // RMSNormalizationLayer's own default: the epsilon every block used before checkpoints could set it.
    internal const double DefaultNormEpsilon = 1e-6;

    /// <summary>Creates the block with both RMSNorms using <paramref name="normEpsilon"/> (a checkpoint's <c>rms_norm_eps</c>).</summary>
    /// <param name="hiddenSize">Input/output feature dimension.</param>
    /// <param name="ffnDim">Hidden dimension of the FFN.</param>
    /// <param name="attention">Pre-constructed self-attention sublayer.</param>
    /// <param name="ffnActivation">FFN activation function.</param>
    /// <param name="gated">Whether the FFN is gated (SwiGLU/GeGLU).</param>
    /// <param name="normEpsilon">The epsilon added to the mean square inside each RMSNorm.</param>
    /// <param name="ffnBiasMode">Whether the FFN projections add a bias.</param>
    internal PreLNTransformerBlock(
        int hiddenSize,
        int ffnDim,
        LayerBase<T> attention,
        IActivationFunction<T>? ffnActivation,
        bool gated,
        double normEpsilon,
        BiasMode ffnBiasMode = BiasMode.Auto)
        : base(new[] { -1, hiddenSize }, new[] { -1, hiddenSize })
    {
        if (!(normEpsilon > 0.0) || double.IsInfinity(normEpsilon))
            throw new ArgumentOutOfRangeException(nameof(normEpsilon), normEpsilon, "The RMSNorm epsilon must be positive and finite.");
        if (hiddenSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        if (ffnDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(ffnDim));
        if (attention is null)
            throw new ArgumentNullException(nameof(attention));

        _hiddenSize = hiddenSize;
        _ffnDim = ffnDim;
        _attention = attention;
        _ffnActivation = ffnActivation ?? new GELUActivation<T>();
        _gated = gated;
        _ffnBiasMode = ffnBiasMode;

        // hiddenSize is known here, so these parameters must exist before the
        // first GetParameters()/serialization call. Leaving them lazy made a
        // pre-forward parameter vector shorter than the post-forward layout.
        _normEpsilon = normEpsilon;
        _norm1 = new RMSNormalizationLayer<T>(hiddenSize, normEpsilon);
        _norm2 = new RMSNormalizationLayer<T>(hiddenSize, normEpsilon);

        // DenseLayer(outputSize, activation): lazy-resolves input dim on first forward
        // and (with no init strategy) zero-inits biases, matching the bias-free FFN
        // convention of T5 / LLaMA / Gemma / Qwen2 / ChatGLM3.
        if (_gated)
        {
            // Gated SwiGLU (LLaMA/Mistral/Qwen2, Shazeer 2020): down( act(gate(x)) * up(x) ).
            // The activation sits on the gate path; the up (value) path stays linear.
            _ffnGate = new DenseLayer<T>(outputSize: ffnDim, activationFunction: _ffnActivation, biasMode: ffnBiasMode);
            _ffnUp = new DenseLayer<T>(outputSize: ffnDim, activationFunction: new IdentityActivation<T>(), biasMode: ffnBiasMode);
        }
        else
        {
            // Classic two-matrix FFN (T5/Gemma-style): linear → activation → linear.
            _ffnUp = new DenseLayer<T>(outputSize: ffnDim, activationFunction: _ffnActivation, biasMode: ffnBiasMode);
        }

        _ffnDown = new DenseLayer<T>(outputSize: hiddenSize, activationFunction: new IdentityActivation<T>(), biasMode: ffnBiasMode);

        // The FFN input widths are also constructor-known. Resolve only the
        // sublayers—not this block's sequence dimension—so sequence length stays
        // dynamic while parameter enumeration is complete and stable from birth.
        // Shapes only: the declared shapes give an exact count, and the weights
        // materialize on first read or forward. Allocating here made every block
        // of a text encoder allocate at construction, which ran T5-XXL (24 blocks
        // of 2 x 4096x10240) out of memory before it was ever used.
        if (_ffnGate is not null)
            _ffnGate.ResolveShapesOnly(new[] { hiddenSize });
        _ffnUp.ResolveShapesOnly(new[] { hiddenSize });
        _ffnDown.ResolveShapesOnly(new[] { ffnDim });

        // Register every sublayer so TapeTrainingStep<T>.CollectParameters
        // recursively discovers their trainable tensors. Without this the
        // gradient tape only sees the parameters of layers in the top-level
        // Layers list — every weight inside this block (RMSNorm γ, Q/K/V/O
        // projections, relative-position bias table, FFN matrices) would
        // remain frozen during training. Caught by the
        // T5Conditioner_Training_ChangesParameters test.
        RegisterSubLayer(_norm1);
        RegisterSubLayer(_attention);
        RegisterSubLayer(_norm2);
        if (_ffnGate is not null)
            RegisterSubLayer(_ffnGate);
        RegisterSubLayer(_ffnUp);
        RegisterSubLayer(_ffnDown);
    }

    /// <summary>
    /// Forward pass. Routes every shape op through <see cref="LayerBase{T}.Engine"/>
    /// so the gradient tape records the residual additions and sublayer outputs.
    /// </summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        // Resolve the sequence-preserving block contract from the real tensor when a
        // static chain walk could only provide the feature width. Composite layers
        // override Forward directly, so they must opt into LayerBase's lazy-shape hook
        // explicitly just like the leaf layers do.
        EnsureInitializedFromInput(input);

        // Self-attention sublayer expects [B, S, H] (or [S, H]).
        var normed1 = _norm1.Forward(input);
        var attnOut = _attention.Forward(normed1);
        var afterAttn = Engine.TensorAdd(input, attnOut);

        var normed2 = _norm2.Forward(afterAttn);

        // FFN expects 2D input [N, hiddenSize] per the existing DenseLayer
        // contract. Flatten the leading dims, run FFN, reshape back.
        int rank = afterAttn.Shape.Length;
        int featureDim = afterAttn.Shape[rank - 1];
        int flatN = 1;
        for (int i = 0; i < rank - 1; i++) flatN *= afterAttn.Shape[i];

        var normed2Flat = Engine.Reshape(normed2, new[] { flatN, featureDim });

        Tensor<T> ffnHidden;
        if (_ffnGate is not null)
        {
            // Gated SwiGLU: act(gate(x)) * up(x). The gate carries the activation
            // (applied inside _ffnGate); the up path is linear.
            var gateOut = _ffnGate.Forward(normed2Flat);
            if (_activatesProjection) gateOut = _ffnActivation.Activate(gateOut);
            var upOut = _ffnUp.Forward(normed2Flat);
            ffnHidden = Engine.TensorMultiply(gateOut, upOut);
        }
        else
        {
            // Classic FFN: activation is applied inside _ffnUp.
            ffnHidden = _ffnUp.Forward(normed2Flat);
            if (_activatesProjection) ffnHidden = _ffnActivation.Activate(ffnHidden);
        }

        var ffnDownOut = _ffnDown.Forward(ffnHidden);
        var afterAttnShape = afterAttn._shape;
        var ffnReshaped = Engine.Reshape(ffnDownOut, afterAttnShape);

        var output = Engine.TensorAdd(afterAttn, ffnReshaped);
        return output;
    }

    /// <summary>
    /// The block fixes its feature width and preserves the sequence axis, per the pre-LN residual
    /// definition: every term of <c>x + Attn(LN(x))</c> and <c>x + FFN(LN(x))</c> keeps S.
    /// </summary>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.FeatureOnly;

    /// <summary>
    /// Resolves every sublayer's shape without a data-carrying forward. This runs both through
    /// <see cref="LayerBase{T}.ResolveFromShape"/> (the deserialization / shape-oracle path) and from
    /// the first real <see cref="Forward"/> when a static chain could not preserve the sequence axis. The norms and
    /// FFN DenseLayers are lazy (input dim resolved on first use), so without this the reconstructed block
    /// reported a too-small <see cref="ParameterCount"/> and <c>SetParameters</c> rejected the saved vector.
    /// Sublayers resolve in forward order so any RNG-based weight init consumes the stream exactly as a
    /// natural forward would.
    /// </summary>
    protected override void OnFirstForward(Tensor<T> input)
    {
        int hidden = _hiddenSize;
        var hiddenShape = new[] { 1, hidden };
        if (!_norm1.IsShapeResolved) _norm1.ResolveFromShape(hiddenShape);
        if (!_attention.IsShapeResolved) _attention.ResolveFromShape(hiddenShape);
        if (!_norm2.IsShapeResolved) _norm2.ResolveFromShape(hiddenShape);
        if (_ffnGate is not null && !_ffnGate.IsShapeResolved) _ffnGate.ResolveFromShape(hiddenShape);
        if (!_ffnUp.IsShapeResolved) _ffnUp.ResolveFromShape(hiddenShape);
        if (!_ffnDown.IsShapeResolved) _ffnDown.ResolveFromShape(new[] { 1, _ffnDim });

        // The sequence axis stays dynamic, whatever this particular input carried. A pre-LN block
        // is x + Attn(LN(x)) then x + FFN(LN(x)): every term preserves S exactly, and none of its
        // parameters are sized by it, so S is not this block's to fix. Pinning whichever length
        // arrived first made the block's own metadata contradict every later batch of a different
        // length -- it declared [8, 16] while correctly producing [S, 16] for the real S -- which
        // is the ordinary case for variable-length text, not an edge case.
        //
        // The rank-1 probe reaches here too: T5's embedding intentionally omits its data-dependent
        // sequence axis, so the shape walk can arrive with just [hiddenSize]. Both paths now want
        // the same declaration, so there is no longer a case to split on.
        ResolveShapes(new[] { -1, hidden }, new[] { -1, hidden });
    }

    /// <summary>
    /// The block's sublayers in flat-parameter order. The gate (when present) sits
    /// immediately before the up-projection, so a non-gated block keeps its original
    /// layout and a gated block appends the gate deterministically.
    /// </summary>
    private IEnumerable<LayerBase<T>> OrderedSubLayers()
    {
        yield return _norm1;
        yield return _attention;
        yield return _norm2;
        if (_ffnGate is not null)
            yield return _ffnGate;
        yield return _ffnUp;
        yield return _ffnDown;
    }

    private static void SetSubParams(LayerBase<T> layer, Vector<T> source, ref int offset)
    {
        int count = (int)layer.ParameterCount;
        if (count == 0) return;
        var slice = source.Slice(offset, count);
        layer.SetParameters(slice);
        offset += count;
    }

    /// <inheritdoc/>
    internal override System.Collections.Generic.Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        metadata["HiddenSize"] = _hiddenSize.ToString(ci);
        metadata["FfnDim"] = _ffnDim.ToString(ci);
        metadata["Gated"] = _gated.ToString();
        metadata["FfnBiasMode"] = _ffnBiasMode.ToString();
        metadata["NormEpsilon"] = _normEpsilon.ToString("R", ci);
        var ffnActivationType = _ffnActivation.GetType();
        string? qualifiedName = ffnActivationType.AssemblyQualifiedName;
        metadata["FfnActivationType"] = qualifiedName ?? ffnActivationType.FullName ?? string.Empty;

        // Persist the injected (polymorphic T5 / MHA / GQA) attention sublayer as a self-contained sub-blob
        // under an "Attn." prefix: its concrete type, its own metadata, and its shapes. The block's ctor
        // rebuilds the norms + FFN from HiddenSize/FfnDim/Gated/FfnActivation, so only the attention needs to
        // round-trip; the deserializer reconstructs it recursively via CreateLayerFromType (which restores its
        // full config, e.g. GQA RoPE / causal mask). Without this the block had no known deserialization
        // constructor and cloning it threw — leaving the paged incremental-serving clone of a decoder inert.
        WriteNestedLayerMetadata(metadata, "Attn.", _attention);

        if (_norm1.OwnParametersFrozen && _norm2.OwnParametersFrozen) metadata[NormsFrozenMetadataKey] = bool.TrueString;
        foreach (FeedForwardProjection projection in AllProjections)
        {
            if (Installed(projection) is not { } layer) continue;
            // The constructor rebuilds a plain FFN; only a replaced projection has to describe itself.
            if (!IsBuiltIn(projection, layer)) WriteNestedLayerMetadata(metadata, ProjectionMetadataPrefix(projection), layer);
            else if (layer.OwnParametersFrozen) metadata[ProjectionMetadataPrefix(projection) + FrozenMetadataKey] = bool.TrueString;
        }
        return metadata;
    }

    internal const string NormsFrozenMetadataKey = "NormsFrozen";

    internal static readonly FeedForwardProjection[] AllProjections =
        { FeedForwardProjection.Gate, FeedForwardProjection.Up, FeedForwardProjection.Down };

    internal static string ProjectionMetadataPrefix(FeedForwardProjection projection) => "Ffn." + projection + ".";

    private LayerBase<T>? Installed(FeedForwardProjection projection) => projection switch
    {
        FeedForwardProjection.Gate => _ffnGate,
        FeedForwardProjection.Up => _ffnUp,
        FeedForwardProjection.Down => _ffnDown,
        _ => throw new ArgumentOutOfRangeException(nameof(projection), projection, "Unknown projection.")
    };

    private bool IsActivated(FeedForwardProjection projection)
        => projection == (_gated ? FeedForwardProjection.Gate : FeedForwardProjection.Up);

    private bool IsBuiltIn(FeedForwardProjection projection, LayerBase<T> layer)
        => layer is DenseLayer<T> && !(IsActivated(projection) && _activatesProjection);

    /// <summary>
    /// One of the FFN projections as a linear layer: the layer put there with <see cref="ReplaceProjection"/>, the
    /// projection itself when it has no activation, or a linear copy of it when it has (the gate, or the up-projection of an
    /// ungated block).
    /// </summary>
    /// <param name="projection">Which projection.</param>
    /// <exception cref="InvalidOperationException">The block has no gate.</exception>
    public LayerBase<T> GetProjection(FeedForwardProjection projection)
    {
        var installed = Installed(projection) ?? throw new InvalidOperationException("This block's feed-forward network has no gate projection.");
        return IsActivated(projection) && !_activatesProjection && installed is DenseLayer<T> dense
            ? CopyOf(dense, new IdentityActivation<T>())
            : installed;
    }

    /// <summary>
    /// Runs <paramref name="replacement"/> in place of an FFN projection, for example a LoRA adapter around the layer
    /// <see cref="GetProjection"/> returned. The replacement must be linear: where the projection is followed by the FFN
    /// activation, the block applies it.
    /// </summary>
    /// <param name="projection">Which projection.</param>
    /// <param name="replacement">The linear layer to run.</param>
    /// <exception cref="InvalidOperationException">The block has no gate.</exception>
    public void ReplaceProjection(FeedForwardProjection projection, LayerBase<T> replacement)
    {
        if (replacement is null) throw new ArgumentNullException(nameof(replacement));
        var previous = Installed(projection) ?? throw new InvalidOperationException("This block's feed-forward network has no gate projection.");

        if (IsActivated(projection))
        {
            // A plain layer (a merged adapter) goes back to running the activation itself.
            _activatesProjection = replacement is not DenseLayer<T>;
            if (replacement is DenseLayer<T> dense) replacement = CopyOf(dense, _ffnActivation);
        }

        UnregisterSubLayer(previous);
        switch (projection)
        {
            case FeedForwardProjection.Gate: _ffnGate = replacement; break;
            case FeedForwardProjection.Up: _ffnUp = replacement; break;
            default: _ffnDown = replacement; break;
        }

        RegisterInOrder();
    }

    /// <summary>Puts back what <see cref="GetMetadata"/> says about the norms and the feed-forward projections.</summary>
    internal void RestoreFeedForward(Func<string, LayerBase<T>?> savedLayer, Func<string, bool> savedFlag)
    {
        bool normsFrozen = savedFlag(NormsFrozenMetadataKey);
        _norm1.SetOwnParametersFrozen(normsFrozen);
        _norm2.SetOwnParametersFrozen(normsFrozen);
        foreach (FeedForwardProjection projection in AllProjections)
        {
            if (Installed(projection) is not { } builtIn) continue;
            string prefix = ProjectionMetadataPrefix(projection);
            if (savedLayer(prefix) is { } saved) ReplaceProjection(projection, saved);
            else builtIn.SetOwnParametersFrozen(savedFlag(prefix + FrozenMetadataKey));
        }
    }

    private static DenseLayer<T> CopyOf(DenseLayer<T> source, IActivationFunction<T> activation)
    {
        var weights = source.GetWeights();
        var copy = new DenseLayer<T>(weights.Shape[1], activationFunction: activation, biasMode: source.UseBias ? BiasMode.Always : BiasMode.Never);
        copy.ResolveFromShape(new[] { weights.Shape[0] });
        copy.SetParameters(source.GetParameters());
        copy.SetTrainingMode(source.InTrainingMode);
        return copy;
    }

    // A layer standing in for a projection is shown as the plain layer it amounts to, with its adapter merged.
    private static DenseLayer<T> AsDense(LayerBase<T> layer)
        => layer as DenseLayer<T>
            ?? (layer as ILoRAAdapter<T>)?.MergeToOriginalLayer() as DenseLayer<T>
            ?? throw new InvalidOperationException($"The projection is a {layer.GetType().Name}, which has no plain linear form.");

    /// <summary>True when a layer stands in for an FFN projection or for one of the attention's projections.</summary>
    internal bool HasReplacedProjections =>
        _ffnGate is not (null or DenseLayer<T>) || _ffnUp is not DenseLayer<T> || _ffnDown is not DenseLayer<T>
        || _attention is GroupedQueryAttentionLayer<T> { HasReplacedProjections: true };

    private LayerBase<T>?[] LayersWithExtras => new[] { _attention, _ffnGate, _ffnUp, _ffnDown };

    /// <inheritdoc/>
    private protected override bool ExtraStateIncludes(object inner) => NestedSerializationExtras.Include(LayersWithExtras, inner);

    int ILayerSerializationExtras<T>.ExtraParameterCount => NestedSerializationExtras.Count<T>(LayersWithExtras);

    Vector<T> ILayerSerializationExtras<T>.GetExtraParameters() => NestedSerializationExtras.Get<T>(LayersWithExtras);

    void ILayerSerializationExtras<T>.SetExtraParameters(Vector<T> extraParameters)
        => NestedSerializationExtras.Set<T>(LayersWithExtras, extraParameters);

    /// <inheritdoc/>
    public override void ClearGradients()
    {
        base.ClearGradients();
        foreach (var layer in OrderedSubLayers())
            layer.ClearGradients();
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in OrderedSubLayers())
            layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var layer in OrderedSubLayers())
            layer.ResetState();
    }
}
