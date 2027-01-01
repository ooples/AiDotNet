using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Attention;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements Grouped-Query Attention (GQA) from Ainslie et al., 2023.
/// </summary>
/// <remarks>
/// <para>
/// GQA generalizes standard Multi-Head Attention (MHA) and Multi-Query Attention (MQA).
/// Instead of having one set of Key/Value projections per head, GQA uses fewer K/V heads
/// that are shared among groups of Query heads. This reduces the KV-cache memory by
/// a factor of numHeads/numKVHeads while preserving most of the model quality.
/// </para>
/// <para>
/// When numKVHeads == numHeads, GQA is equivalent to standard MHA.
/// When numKVHeads == 1, GQA is equivalent to MQA.
/// </para>
/// <para><b>For Beginners:</b> GQA is a memory-efficient attention mechanism used by modern LLMs.
///
/// In standard attention with 64 heads:
/// - 64 Query projections, 64 Key projections, 64 Value projections
/// - KV-cache stores 64 sets of keys and values per layer
///
/// With GQA (64 Q heads, 8 KV heads):
/// - 64 Query projections, but only 8 Key and 8 Value projections
/// - Each K/V head is shared by 8 Query heads (64/8 = 8)
/// - KV-cache stores only 8 sets â†’ 8x less memory!
///
/// Used by Llama 2 70B, Llama 3, Mistral, Gemma 2, and most modern large LLMs.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.AttentionComputation)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, Cost = ComputeCost.High, TestInputShape = "4, 16", TestConstructorArgs = "4, 16, 4, 2")]
// Grouped-query attention: shape-preserving at rank 2 [Time, Features], the rank the sweep probed.
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class GroupedQueryAttentionLayer<T> : LayerBase<T>, IShapeContract, IAttentionSinkFreeGatedLayer, IRotaryScalingHost, ILayerSerializationExtras<T>
{
    private readonly int _numHeads;
    private readonly int _numKVHeads;
    private readonly int _headDimension;
    private readonly int _embeddingDimension;
    private readonly int _headsPerGroup;

    // Deferred (lazy) weight allocation (#1671). When true, the projection weights are left
    // zero-sized at construction and materialized (allocated + initialized) on first use. A
    // foundation-scale stack (e.g. Flag-DiT's 32 layers Ã— 4096 hidden) otherwise eagerly
    // allocates ~1.3 B weights per model in the constructor â€” gigabytes and >10 s before a
    // single forward, which defeats the weight-streaming forward path and the cheap-construction
    // contract the sibling DenseLayer lazy path (NoisePredictorBase.LazyDense) already honors.
    // The weight shapes are fully derivable from the dimension fields above, so ParameterCount is
    // exact while deferred and GetParameters/SetParameters are correct once materialized. Eager
    // callers (the default) are completely unaffected.
    //
    // volatile + _materializeLock make the one-time materialization safe even if a future caller
    // invokes Forward on a shared instance from multiple threads (today CheckpointBlocks and the
    // diffusion sampling loop are sequential, so it never races): the lock-free fast path reads the
    // flag with acquire semantics, and EnsureWeightsMaterialized flips it to false LAST (release)
    // so any thread seeing false also sees the fully-allocated tensors â€” never a half-built state.
    private volatile bool _weightsDeferred;
    private readonly object _materializeLock = new();

    // Q projection: [embDim, numHeads * headDim]
    [TrainableParameter(
        Role = PersistentTensorRole.Weights,
        Shape = "_embeddingDimension, _numHeads * _headDimension",
        Condition = nameof(OwnsQueryWeights))]
    private Tensor<T> _queryWeights;
    // K projection: [embDim, numKVHeads * headDim] (smaller!)
    [TrainableParameter(
        Role = PersistentTensorRole.Weights,
        Shape = "_embeddingDimension, _numKVHeads * _headDimension",
        Condition = nameof(OwnsKeyWeights))]
    private Tensor<T> _keyWeights;
    // V projection: [embDim, numKVHeads * headDim] (smaller!)
    [TrainableParameter(
        Role = PersistentTensorRole.Weights,
        Shape = "_embeddingDimension, _numKVHeads * _headDimension",
        Condition = nameof(OwnsValueWeights))]
    private Tensor<T> _valueWeights;
    // Output projection: [numHeads * headDim, embDim]
    [TrainableParameter(
        Role = PersistentTensorRole.Weights,
        Shape = "_numHeads * _headDimension, _embeddingDimension",
        Condition = nameof(OwnsOutputWeights))]
    private Tensor<T> _outputWeights;
    // Output-projection bias. Zero-length when the layer is built without it (LLaMA / Qwen2 / Mistral o_proj), so
    // it is absent from the parameter count, the gradients and checkpoints rather than a bias frozen at zero.
    [TrainableParameter(
        Role = PersistentTensorRole.Biases,
        Shape = "_embeddingDimension",
        Condition = nameof(OwnsOutputBias))]
    private Tensor<T> _outputBias;
    private readonly bool _useOutputBias;
    // Optional projection biases (StarCoder2-style attention). Zero-length when unused, so the parameter
    // layout is byte-identical to the bias-free default; Optional=true also omits them from the
    // source-generated trainable-parameter set when zero-sized.
    [TrainableParameter(
        Role = PersistentTensorRole.Biases,
        Shape = "_numHeads * _headDimension",
        Condition = nameof(OwnsQueryBias))]
    private Tensor<T> _queryBias;
    [TrainableParameter(
        Role = PersistentTensorRole.Biases,
        Shape = "_numKVHeads * _headDimension",
        Condition = nameof(OwnsKeyBias))]
    private Tensor<T> _keyBias;
    [TrainableParameter(
        Role = PersistentTensorRole.Biases,
        Shape = "_numKVHeads * _headDimension",
        Condition = nameof(OwnsValueBias))]
    private Tensor<T> _valueBias;
    private readonly bool _useProjectionBias;

    // Layers standing in for a projection, normally a LoRA adapter around it (ReplaceProjection). Null on every model
    // without adapters, which then runs exactly the code it ran before; a replaced projection's own tensors are empty.
    [SubLayerInput("_embeddingDimension")]
    private LayerBase<T>? _queryProjection;
    [SubLayerInput("_embeddingDimension")]
    private LayerBase<T>? _keyProjection;
    [SubLayerInput("_embeddingDimension")]
    private LayerBase<T>? _valueProjection;
    [SubLayerInput("_numHeads * _headDimension")]
    private LayerBase<T>? _outputProjection;

    private bool OwnsQueryWeights => _queryProjection is null;
    private bool OwnsKeyWeights => _keyProjection is null;
    private bool OwnsValueWeights => _valueProjection is null;
    private bool OwnsOutputWeights => _outputProjection is null;
    private bool OwnsQueryBias => _useProjectionBias && _queryProjection is null;
    private bool OwnsKeyBias => _useProjectionBias && _keyProjection is null;
    private bool OwnsValueBias => _useProjectionBias && _valueProjection is null;
    private bool OwnsOutputBias => _useOutputBias && _outputProjection is null;

    // Attention-sink-free output gate W_θ: [embDim, numHeads * headDim] (Qiu et al. 2025, G1). Zero-length while
    // UseAttentionSinkFreeSigmoidGate is off, and the Condition keeps it out of the parameter set, so the default
    // layout is unchanged. Declared after every other parameter so enabling it only appends to the layout.
    [TrainableParameter(
        Role = PersistentTensorRole.Weights,
        Shape = "_embeddingDimension, _numHeads * _headDimension",
        Condition = nameof(_useSinkFreeGate))]
    private Tensor<T> _sinkFreeGateWeights;
    private bool _useSinkFreeGate;

    // Attention-logit soft-cap (Gemma-2 attn_logit_softcapping): when > 0, each scaled QÂ·Káµ€ score is
    // passed through softcapÂ·tanh(score / softcap) before the softmax. 0 disables it (standard SDPA).
    private readonly double _attnLogitSoftcap;

    // Gemma-2 query_pre_attn_scalar: scores are scaled by 1/sqrt(this) instead of 1/sqrt(headDim). 0 = headDim.
    private double _queryPreAttentionScalar;

    // Causal masking: when true, position i attends only to positions <= i (decoder / autoregressive LM).
    // Without it the attention is bidirectional, which silently corrupts every multi-token forward of a
    // causal decoder while leaving single-token forwards (one position, no future) correct.
    private readonly bool _useCausalMask;

    // Causal sliding-window (local) attention: when > 0, query i attends only to keys j with
    // i - _slidingWindowSize < j <= i (the window includes the query's own position), the convention of
    // Mistral / Samba / Griffin local attention (HF Mistral masks i - j >= sliding_window). 0 = full causal.
    private readonly int _slidingWindowSize;

    /// <summary>The table length the positional encoding was configured with (its <c>maxSequenceLength</c>).</summary>
    private int _positionalMaxSequenceLength = 2048;

    // Shape-keyed cache of the flat causal row-pattern (see GetCausalMask): the [seqQ*seqKV] boolean plane
    // is computed once per (seqQ, seqKV) and block-replicated across batch*heads on demand.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(int, int), bool[]> _causalPatternCache = new();

    // Positional encoding
    private RotaryPositionalEncodingLayer<T>? _ropeLayer;
    private ALiBiPositionalBiasLayer<T>? _alibiLayer;

    // Cached values for backward pass
    [Scratch]
    private Tensor<T>? _lastProjectedQueries;
    [Scratch]
    private Tensor<T>? _lastProjectedKeys;
    [Scratch]
    private Tensor<T>? _lastProjectedValues;
    [Scratch]
    private Tensor<T>? _lastExpandedKeys;
    [Scratch]
    private Tensor<T>? _lastExpandedValues;
    [Scratch]
    private Tensor<T>? _lastAttentionWeights;
    private int[]? _originalInputShape;

    // Gradients
    [Scratch]
    private Tensor<T>? _queryWeightsGradient;
    [Scratch]
    private Tensor<T>? _keyWeightsGradient;
    [Scratch]
    private Tensor<T>? _valueWeightsGradient;
    [Scratch]
    private Tensor<T>? _outputWeightsGradient;
    [Scratch]
    private Tensor<T>? _outputBiasGradient;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the total number of query heads.
    /// </summary>
    public int NumHeads => _numHeads;

    /// <summary>
    /// Gets the number of key/value heads (fewer than query heads in GQA).
    /// </summary>
    public int NumKVHeads => _numKVHeads;

    /// <summary>
    /// Gets whether this layer adds separate learned biases to the Q/K/V projections (e.g. Qwen2-style).
    /// Standard LLaMA-family models leave this off.
    /// </summary>
    public bool UsesProjectionBias => _useProjectionBias;

    /// <summary>Whether the output projection adds a bias (false for LLaMA / Qwen2 / Mistral-style <c>o_proj</c>).</summary>
    internal bool UsesOutputBias => _useOutputBias;

    // OLMoE's RMSNorm over the whole query and key projections (q_norm, k_norm), before the heads split and the
    // rotary embedding. Frozen pretrained constants: not trainable parameters, so they are absent from the
    // parameter vector; a layer carrying them is not rebuilt by the KV-cache or tensor-parallel rewrites.
    private Tensor<T>? _queryProjectionNorm;
    private Tensor<T>? _keyProjectionNorm;
    private double _projectionNormEpsilon;

    /// <summary>
    /// Gets whether the query and key projections pass through an RMSNorm over their full width before the heads
    /// split (OLMoE's <c>q_norm</c> and <c>k_norm</c>).
    /// </summary>
    public bool UsesProjectionNorm => _queryProjectionNorm is not null;

    /// <summary>
    /// Normalizes the query projection [N, heads * headDim] and the key projection [N, kvHeads * headDim] with an
    /// RMSNorm over the whole projection, scaled by the given weights, before the heads split and the rotary
    /// embedding (OLMoE: <c>q_norm(q_proj(x))</c>, <c>k_norm(k_proj(x))</c>). The weights are frozen.
    /// </summary>
    public void ConfigureProjectionNorm(Tensor<T> queryNormWeight, Tensor<T> keyNormWeight, double epsilon)
    {
        Guard.NotNull(queryNormWeight);
        Guard.NotNull(keyNormWeight);
        if (queryNormWeight.Length != _numHeads * _headDimension)
            throw new ArgumentException($"Query norm weight has {queryNormWeight.Length} values; expected {_numHeads * _headDimension}.", nameof(queryNormWeight));
        if (keyNormWeight.Length != _numKVHeads * _headDimension)
            throw new ArgumentException($"Key norm weight has {keyNormWeight.Length} values; expected {_numKVHeads * _headDimension}.", nameof(keyNormWeight));
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        _queryProjectionNorm = Engine.Reshape(queryNormWeight, new[] { _numHeads * _headDimension });
        _keyProjectionNorm = Engine.Reshape(keyNormWeight, new[] { _numKVHeads * _headDimension });
        _projectionNormEpsilon = epsilon;
    }

    /// <summary>
    /// Gets the dimension of each attention head.
    /// </summary>
    public int HeadDimension => _headDimension;

    /// <summary>
    /// Gets the attention-logit soft-cap magnitude (Gemma-2 <c>attn_logit_softcapping</c>);
    /// 0 when disabled. When positive, each scaled QÂ·Káµ€ score is passed through
    /// <c>softcapÂ·tanh(score / softcap)</c> before the softmax.
    /// </summary>
    public double AttnLogitSoftcap => _attnLogitSoftcap;

    /// <summary>The attention score scale: 1/sqrt(query_pre_attn_scalar) when configured (Gemma-2), else 1/sqrt(head dim).</summary>
    internal double AttentionScale => 1.0 / Math.Sqrt(_queryPreAttentionScalar > 0.0 ? _queryPreAttentionScalar : _headDimension);

    /// <summary>
    /// Scales attention scores by <c>1/sqrt(scalar)</c> instead of <c>1/sqrt(headDim)</c>, as Gemma-2's
    /// <c>query_pre_attn_scalar</c> does (its 27B model uses 144 with a head dimension of 128).
    /// </summary>
    internal void ConfigureQueryPreAttentionScalar(double scalar)
    {
        if (!(scalar > 0.0) || double.IsInfinity(scalar))
            throw new ArgumentOutOfRangeException(nameof(scalar), scalar, "query_pre_attn_scalar must be positive and finite.");
        _queryPreAttentionScalar = scalar;
    }

    /// <summary>
    /// Gets the number of query heads per KV head group.
    /// </summary>
    public int HeadsPerGroup => _headsPerGroup;

    /// <summary>
    /// Gets the attention variant this layer implements.
    /// </summary>
    public AttentionVariant Variant
    {
        get
        {
            if (_numKVHeads == _numHeads) return AttentionVariant.MultiHead;
            if (_numKVHeads == 1) return AttentionVariant.MultiQuery;
            return AttentionVariant.GroupedQuery;
        }
    }

    /// <summary>
    /// Gets the positional encoding type used by this attention layer.
    /// </summary>
    public PositionalEncodingType PositionalEncoding { get; private set; } = PositionalEncodingType.None;

    /// <summary>
    /// Gets the RoPE theta parameter if RoPE is configured, or the default 10000.0.
    /// </summary>
    public double RoPETheta => _ropeLayer?.Theta ?? 10000.0;

    /// <summary>Construction state: the 'sequenceLength' the layer was built with.</summary>
    private readonly int _sequenceLength;

    /// <summary>Construction state: the 'deferAllocation' the layer was built with.</summary>
    private readonly bool _deferAllocation;

    /// <summary>
    /// Creates a new Grouped-Query Attention layer.
    /// </summary>
    /// <param name="sequenceLength">Maximum sequence length.</param>
    /// <param name="embeddingDimension">Embedding dimension (must be divisible by numHeads).</param>
    /// <param name="numHeads">Total number of query heads.</param>
    /// <param name="numKVHeads">Number of key/value heads (must divide numHeads evenly).</param>
    /// <param name="activationFunction">Optional activation function (defaults to identity).</param>
    /// <param name="slidingWindowSize">
    /// Causal local-attention window. When greater than zero, each query attends only to the
    /// <paramref name="slidingWindowSize"/> most recent keys, its own position included (Mistral, Samba and
    /// Griffin local attention). Requires <paramref name="useCausalMask"/>. 0 (default) disables the window.
    /// </param>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider required-argument one.
#pragma warning disable RS0027
    public GroupedQueryAttentionLayer(
        int sequenceLength,
        int embeddingDimension,
        int numHeads,
        int numKVHeads,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null,
        bool deferAllocation = false,
        int? headDimension = null,
        bool useProjectionBias = false,
        double attnLogitSoftcap = 0.0,
        bool useCausalMask = false,
        int slidingWindowSize = 0)
        : this(sequenceLength, embeddingDimension, numHeads, numKVHeads, activationFunction, initializationStrategy,
            deferAllocation, headDimension, useProjectionBias, attnLogitSoftcap, useCausalMask, slidingWindowSize, useOutputBias: true)
    {
    }
#pragma warning restore RS0027

    /// <summary>
    /// Creates a new Grouped-Query Attention layer, choosing whether the output projection adds a bias.
    /// </summary>
    /// <param name="sequenceLength">Maximum sequence length.</param>
    /// <param name="embeddingDimension">Embedding dimension (must be divisible by numHeads).</param>
    /// <param name="numHeads">Total number of query heads.</param>
    /// <param name="numKVHeads">Number of key/value heads (must divide numHeads evenly).</param>
    /// <param name="activationFunction">Activation function, or null for identity.</param>
    /// <param name="initializationStrategy">Weight initialization strategy, or null for the default.</param>
    /// <param name="deferAllocation">Whether to defer weight allocation until first use.</param>
    /// <param name="headDimension">Per-head dimension, or null for <paramref name="embeddingDimension"/> / <paramref name="numHeads"/>.</param>
    /// <param name="useProjectionBias">Whether the Q/K/V projections add a bias.</param>
    /// <param name="attnLogitSoftcap">Attention logit soft cap; 0 disables it.</param>
    /// <param name="useCausalMask">Whether attention is causal.</param>
    /// <param name="slidingWindowSize">Causal local-attention window; 0 disables it. Requires <paramref name="useCausalMask"/>.</param>
    /// <param name="useOutputBias">Whether the output projection adds a bias (false for LLaMA/Qwen2-style checkpoints).</param>
    public GroupedQueryAttentionLayer(
        int sequenceLength,
        int embeddingDimension,
        int numHeads,
        int numKVHeads,
        IActivationFunction<T>? activationFunction,
        IInitializationStrategy<T>? initializationStrategy,
        bool deferAllocation,
        int? headDimension,
        bool useProjectionBias,
        double attnLogitSoftcap,
        bool useCausalMask,
        int slidingWindowSize,
        bool useOutputBias)
        : base(
            [sequenceLength, embeddingDimension],
            [sequenceLength, embeddingDimension],
            activationFunction ?? new IdentityActivation<T>())
    {
        _deferAllocation = deferAllocation;
        _sequenceLength = sequenceLength;
        // With an explicit head dimension the projection widths are numHeads*headDim (which may differ
        // from embeddingDimension, e.g. Gemma-style decoders), so embeddingDimension need not be divisible
        // by numHeads. Only the default (headDim = embeddingDimension/numHeads) requires that divisibility.
        if (headDimension is null && embeddingDimension % numHeads != 0)
        {
            throw new ArgumentException(
                $"Embedding dimension ({embeddingDimension}) must be divisible by numHeads ({numHeads}).");
        }
        if (headDimension is { } hd && hd <= 0)
        {
            throw new ArgumentException($"headDimension ({hd}) must be positive.", nameof(headDimension));
        }

        if (numHeads % numKVHeads != 0)
        {
            throw new ArgumentException(
                $"numHeads ({numHeads}) must be divisible by numKVHeads ({numKVHeads}).");
        }

        _numHeads = numHeads;
        _numKVHeads = numKVHeads;
        _headDimension = headDimension ?? (embeddingDimension / numHeads);
        _embeddingDimension = embeddingDimension;
        _headsPerGroup = numHeads / numKVHeads;
        _useProjectionBias = useProjectionBias;
        _useOutputBias = useOutputBias;
        if (attnLogitSoftcap < 0.0)
        {
            throw new ArgumentException(
                $"attnLogitSoftcap ({attnLogitSoftcap}) must be non-negative (0 disables the cap).",
                nameof(attnLogitSoftcap));
        }
        _attnLogitSoftcap = attnLogitSoftcap;
        _useCausalMask = useCausalMask;
        if (slidingWindowSize < 0)
        {
            throw new ArgumentException(
                $"slidingWindowSize ({slidingWindowSize}) must be non-negative (0 disables the window).",
                nameof(slidingWindowSize));
        }
        if (slidingWindowSize > 0 && !useCausalMask)
        {
            throw new ArgumentException(
                "slidingWindowSize requires useCausalMask: the window is defined over past positions.",
                nameof(slidingWindowSize));
        }
        _slidingWindowSize = slidingWindowSize;

        InitializationStrategy = initializationStrategy ?? Initialization.InitializationStrategies<T>.Eager;
        _weightsDeferred = deferAllocation;

        if (deferAllocation)
        {
            // Defer the expensive projection-weight allocation to first use (see _weightsDeferred).
            // Zero-sized placeholders keep the fields non-null; EnsureWeightsMaterialized allocates
            // the real shapes and runs InitializeParameters before any forward / GetParameters /
            // SetParameters reads them.
            _queryWeights = new Tensor<T>([0]);
            _keyWeights = new Tensor<T>([0]);
            _valueWeights = new Tensor<T>([0]);
            _outputWeights = new Tensor<T>([0]);
            _outputBias = new Tensor<T>([0]);
            _queryBias = new Tensor<T>([0]);
            _keyBias = new Tensor<T>([0]);
            _valueBias = new Tensor<T>([0]);
            _sinkFreeGateWeights = new Tensor<T>([0]);
        }
        else
        {
            // Q projection: full-sized [embDim, numHeads * headDim]
            _queryWeights = new Tensor<T>([embeddingDimension, numHeads * _headDimension]);
            // K/V projections: reduced [embDim, numKVHeads * headDim]
            _keyWeights = new Tensor<T>([embeddingDimension, numKVHeads * _headDimension]);
            _valueWeights = new Tensor<T>([embeddingDimension, numKVHeads * _headDimension]);
            // Output projection: [numHeads * headDim, embDim]
            _outputWeights = new Tensor<T>([numHeads * _headDimension, embeddingDimension]);
            _outputBias = new Tensor<T>([useOutputBias ? embeddingDimension : 0]);
            // Projection biases: zero-length unless enabled (StarCoder2-style).
            _queryBias = new Tensor<T>([useProjectionBias ? numHeads * _headDimension : 0]);
            _keyBias = new Tensor<T>([useProjectionBias ? numKVHeads * _headDimension : 0]);
            _valueBias = new Tensor<T>([useProjectionBias ? numKVHeads * _headDimension : 0]);
            _sinkFreeGateWeights = new Tensor<T>([0]);

            InitializeParameters();
        }
    }

    /// <summary>
    /// Materializes deferred projection weights on first use (allocate at the real shape, then
    /// initialize via <see cref="InitializeParameters"/>). No-op for eager-constructed layers and
    /// after the first materialization. See the <c>deferAllocation</c> constructor parameter.
    /// </summary>
    private void EnsureWeightsMaterialized()
    {
        // Lock-free fast path: once materialized the volatile read observes false and (by the
        // release write below) the fully-published weight tensors.
        if (!_weightsDeferred) return;
        lock (_materializeLock)
        {
            // Double-check under the lock: another thread may have materialized while we waited.
            if (!_weightsDeferred) return;

            // ParameterBuffer/deserialization/copy-on-write may rebind the zero-sized
            // placeholders to fully materialized trained tensors before this fresh
            // layer's first Forward. Those tensors are authoritative. Synchronize the
            // deferred-state latch instead of allocating over them, matching PyTorch's
            // lazy-module materialization contract. The old behavior silently replaced
            // every shared GQA projection on a COW clone's first prediction
            // (VideoLLaMA2 Clone_AfterTraining).
            bool reboundWeightsAreMaterialized =
                WeightsAlreadyAllocated(
                    _queryWeights, _embeddingDimension, _numHeads * _headDimension)
                && WeightsAlreadyAllocated(
                    _keyWeights, _embeddingDimension, _numKVHeads * _headDimension)
                && WeightsAlreadyAllocated(
                    _valueWeights, _embeddingDimension, _numKVHeads * _headDimension)
                && WeightsAlreadyAllocated(
                    _outputWeights, _numHeads * _headDimension, _embeddingDimension)
                && (!_useOutputBias || WeightsAlreadyAllocated(_outputBias, _embeddingDimension))
                && (!_useProjectionBias
                    || (WeightsAlreadyAllocated(_queryBias, _numHeads * _headDimension)
                        && WeightsAlreadyAllocated(_keyBias, _numKVHeads * _headDimension)
                        && WeightsAlreadyAllocated(_valueBias, _numKVHeads * _headDimension)));
            if (reboundWeightsAreMaterialized)
            {
                // The gate is optional: a gate enabled while deferred (or restored projections without a gate tensor)
                // gets only its own fresh W_theta. The restored Q/K/V/O must never be replaced and re-initialized.
                AllocateSinkFreeGateWeights();
                _weightsDeferred = false;
                BumpParameterEpoch();
                return;
            }

            _queryWeights = new Tensor<T>([_embeddingDimension, _numHeads * _headDimension]);
            _keyWeights = new Tensor<T>([_embeddingDimension, _numKVHeads * _headDimension]);
            _valueWeights = new Tensor<T>([_embeddingDimension, _numKVHeads * _headDimension]);
            _outputWeights = new Tensor<T>([_numHeads * _headDimension, _embeddingDimension]);
            _outputBias = new Tensor<T>([_useOutputBias ? _embeddingDimension : 0]);
            _queryBias = new Tensor<T>([_useProjectionBias ? _numHeads * _headDimension : 0]);
            _keyBias = new Tensor<T>([_useProjectionBias ? _numKVHeads * _headDimension : 0]);
            _valueBias = new Tensor<T>([_useProjectionBias ? _numKVHeads * _headDimension : 0]);
            _sinkFreeGateWeights = new Tensor<T>([0]);
            InitializeParameters();
            // Flip the flag LAST (volatile release): a concurrent reader either sees true and
            // blocks on the lock above, or sees false with every tensor allocated + initialized â€”
            // never the in-between state the previous flag-first ordering allowed.
            _weightsDeferred = false;
            // Whoever listed the weights before now cached the empty placeholders; without this a save after training
            // would leave this layer's weights out.
            BumpParameterEpoch();
        }
    }

    /// <summary>
    /// A deferred-allocation layer reports NOT initialized until its weights are materialized. Eager layers
    /// are always initialized. (The <c>[TrainableParameter]</c> source generator owns this layer's
    /// <c>EnsureInitialized</c> â€” it has sub-layer fields â€” so the deferred-weight allocation is driven
    /// through <see cref="EnsureParametersMaterialized"/> instead, which <c>MaterializeParameters()</c> calls.)
    /// </summary>
    public override bool IsInitialized => !_weightsDeferred;

    /// <inheritdoc />
    private protected override void MaterializeDeferredOwnWeights() => EnsureWeightsMaterialized();

    /// <inheritdoc/>
    /// <remarks>Forces the deferred projection weights to materialize â€” the hook
    /// <see cref="LayerBase{T}.MaterializeParameters"/> invokes, so the foundation-scale chunk-streaming
    /// path (#1624) reads real weights rather than zero-length placeholders.</remarks>
    protected override void EnsureParametersMaterialized()
    {
        EnsureWeightsMaterialized();

        // Then the base, for the registered sub-layers (_ropeLayer / _alibiLayer). Overriding
        // without chaining used to be harmless because the base only touched THIS layer; it now
        // also recurses into GetSubLayers(), and skipping that would leave this layer's children
        // unmaterialized on a save while a restored copy brings them up -- the same asymmetry that
        // made a VideoCLIP clone reject its own checkpoint.
        base.EnsureParametersMaterialized();
    }

    /// <summary>
    /// Configures positional encoding for this GQA layer.
    /// </summary>
    public void ConfigurePositionalEncoding(
        PositionalEncodingType encodingType,
        double ropeTheta = 10000.0,
        int maxSequenceLength = 2048)
    {
        PositionalEncoding = encodingType;
        _positionalMaxSequenceLength = maxSequenceLength;

        // Unregister previous sub-layers before replacing
        if (_ropeLayer is not null) UnregisterSubLayer(_ropeLayer);
        if (_alibiLayer is not null) UnregisterSubLayer(_alibiLayer);

        _ropeLayer = null;
        _alibiLayer = null;

        switch (encodingType)
        {
            case PositionalEncodingType.Rotary:
                _ropeLayer = new RotaryPositionalEncodingLayer<T>(
                    maxSequenceLength, _headDimension, ropeTheta);
                RegisterSubLayer(_ropeLayer);
                RegisterProjectionsLast();
                break;
            case PositionalEncodingType.ALiBi:
                _alibiLayer = new ALiBiPositionalBiasLayer<T>(_numHeads, maxSequenceLength);
                RegisterSubLayer(_alibiLayer);
                RegisterProjectionsLast();
                break;
            case PositionalEncodingType.None:
                break;
            default:
                throw new ArgumentException(
                    $"Unsupported positional encoding type for GroupedQueryAttentionLayer: {encodingType}.",
                    nameof(encodingType));
        }
    }

    /// <summary>The Hugging Face <c>rope_scaling</c> rule on this layer's RoPE, or null for plain RoPE (or no RoPE).</summary>
    internal RotaryScaling? RotaryScaling => _ropeLayer?.Scaling;

    /// <summary>The causal sliding-window width (0 = full causal attention).</summary>
    internal int SlidingWindowSize => _slidingWindowSize;

    /// <summary>
    /// Rebuilds the configured RoPE with a Hugging Face <c>rope_scaling</c> rule (null restores plain RoPE), keeping its
    /// base frequency and table length. Requires <see cref="PositionalEncodingType.Rotary"/> to be configured.
    /// </summary>
    internal void ConfigureRotaryScaling(RotaryScaling? scaling)
    {
        var rope = _ropeLayer;
        if (PositionalEncoding != PositionalEncodingType.Rotary || rope is null)
            throw new InvalidOperationException("Rotary scaling requires rotary positional encoding to be configured first.");

        UnregisterSubLayer(rope);
        _ropeLayer = new RotaryPositionalEncodingLayer<T>(_positionalMaxSequenceLength, _headDimension, rope.Theta, scaling?.Serialize() ?? string.Empty);
        RegisterSubLayer(_ropeLayer);
        RegisterProjectionsLast();
    }

    RotaryScaling? IRotaryScalingHost.RotaryScaling => RotaryScaling;

    void IRotaryScalingHost.ConfigureRotaryScaling(RotaryScaling? scaling) => ConfigureRotaryScaling(scaling);

    private void InitializeParameters()
    {
        InitializeLayerWeights(_queryWeights, _queryWeights.Shape[0], _queryWeights.Shape[1]);
        InitializeLayerWeights(_keyWeights, _keyWeights.Shape[0], _keyWeights.Shape[1]);
        InitializeLayerWeights(_valueWeights, _valueWeights.Shape[0], _valueWeights.Shape[1]);
        InitializeLayerWeights(_outputWeights, _outputWeights.Shape[0], _outputWeights.Shape[1]);
        if (_useOutputBias) InitializeLayerBiases(_outputBias);
        AllocateSinkFreeGateWeights();
    }

    /// <summary>
    /// Gets or sets whether each head's attention read-out passes through the attention-sink-free sigmoid gate
    /// before the output projection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When on, the layer computes <c>Y' = Y ⊙ sigmoid(X · W_θ)</c> on the concatenated per-head attention output Y
    /// [N, numHeads·headDim], where X is the layer input and W_θ is a new trainable [embeddingDimension,
    /// numHeads·headDim] weight - the elementwise, head-specific G1 gate of Qiu et al., "Gated Attention for Large
    /// Language Models: Non-linearity, Sparsity, and Attention-Sink-Free", NeurIPS 2025 (arXiv:2505.06708). The
    /// default is off, which leaves the outputs and the parameter layout exactly as they were.
    /// </para>
    /// <para>
    /// The flag can be changed at any time. Turning it on allocates and initializes W_θ immediately (or, for a layer
    /// built with <c>deferAllocation</c>, together with the other weights on first use); W_θ is appended after the
    /// existing parameters. Turning it off discards W_θ. The flag is saved with the layer and restored on load and
    /// clone. A gated layer is left as-is by the KV-cache and tensor-parallel rewrites, which cannot carry the gate.
    /// </para>
    /// <para><b>For Beginners:</b> This adds a learned "dimmer switch" between 0 and 1 for every value each attention
    /// head produces, chosen from the current token. Heads can then switch off output they do not need instead of
    /// parking attention on the first token.</para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var gqa = new GroupedQueryAttentionLayer&lt;float&gt;(128, 64, numHeads: 8, numKVHeads: 2)
    /// {
    ///     UseAttentionSinkFreeSigmoidGate = true
    /// };
    /// </code>
    /// </example>
    public bool UseAttentionSinkFreeSigmoidGate
    {
        get => _useSinkFreeGate;
        set
        {
            lock (_materializeLock)
            {
                if (value == _useSinkFreeGate) return;
                _useSinkFreeGate = value;
                if (value)
                {
                    // A deferred layer allocates the gate with the rest of its weights on first use.
                    if (!_weightsDeferred) AllocateSinkFreeGateWeights();
                }
                else
                {
                    _sinkFreeGateWeights = new Tensor<T>([0]);
                }
            }

            InvalidateDerivedParameterCaches();
            BumpParameterEpoch();
        }
    }


    /// <summary>Allocates and initializes W_θ when the gate is on and it is not already the right shape.</summary>
    private void AllocateSinkFreeGateWeights()
    {
        if (!_useSinkFreeGate) return;
        int width = _numHeads * _headDimension;
        if (WeightsAlreadyAllocated(_sinkFreeGateWeights, _embeddingDimension, width)) return;
        _sinkFreeGateWeights = new Tensor<T>([_embeddingDimension, width]);
        InitializeLayerWeights(_sinkFreeGateWeights, _embeddingDimension, width);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureWeightsMaterialized();
        _originalInputShape = input._shape;

        int rank = input.Shape.Length;
        int seqLen = rank >= 2 ? input.Shape[rank - 2] : 1;
        int embDim = input.Shape[rank - 1];

        // Flatten to 3D [batch, seq, embDim]
        int batchSize = 1;
        for (int d = 0; d < rank - 2; d++)
            batchSize *= input.Shape[d];
        if (rank < 3) batchSize = 1;

        // Every shape op via Engine so the gradient tape records the transformation.
        var input3D = rank == 2
            ? Engine.Reshape(input, new[] { 1, seqLen, embDim })
            : Engine.Reshape(input, new[] { batchSize, seqLen, embDim });

        bool cacheBwd = ShouldCacheForBackward; // #1668: gate all backward caches (arena safety)

        // Project Q, K, V
        var input2D = Engine.Reshape(input3D, new[] { batchSize * seqLen, embDim });
        var Q_flat = _queryProjection is null ? Engine.TensorMatMul(input2D, _queryWeights) : _queryProjection.Forward(input2D);
        var K_flat = _keyProjection is null ? Engine.TensorMatMul(input2D, _keyWeights) : _keyProjection.Forward(input2D);
        var V_flat = _valueProjection is null ? Engine.TensorMatMul(input2D, _valueWeights) : _valueProjection.Forward(input2D);

        // Optional projection biases (StarCoder2). Broadcast [outDim] over the flattened [N, outDim] projection.
        // A replaced projection adds its own bias, and the one kept here is empty.
        if (_queryBias.Length > 0)
            Q_flat = Engine.TensorAdd(Q_flat, Engine.Reshape(_queryBias, new[] { 1, _numHeads * _headDimension }));
        if (_keyBias.Length > 0)
            K_flat = Engine.TensorAdd(K_flat, Engine.Reshape(_keyBias, new[] { 1, _numKVHeads * _headDimension }));
        if (_valueBias.Length > 0)
            V_flat = Engine.TensorAdd(V_flat, Engine.Reshape(_valueBias, new[] { 1, _numKVHeads * _headDimension }));

        if (_queryProjectionNorm is not null && _keyProjectionNorm is not null)
        {
            Q_flat = Engine.RMSNorm(Q_flat, _queryProjectionNorm, _projectionNormEpsilon, out _);
            K_flat = Engine.RMSNorm(K_flat, _keyProjectionNorm, _projectionNormEpsilon, out _);
        }

        // Reshape Q: [batch, seq, numHeads, headDim] -> [batch, numHeads, seq, headDim]
        var queries = Engine.TensorPermute(
            Engine.Reshape(Q_flat, new[] { batchSize, seqLen, _numHeads, _headDimension }),
            new[] { 0, 2, 1, 3 });

        // Reshape K/V: [batch, seq, numKVHeads, headDim] -> [batch, numKVHeads, seq, headDim]
        var keys = Engine.TensorPermute(
            Engine.Reshape(K_flat, new[] { batchSize, seqLen, _numKVHeads, _headDimension }),
            new[] { 0, 2, 1, 3 });
        var values = Engine.TensorPermute(
            Engine.Reshape(V_flat, new[] { batchSize, seqLen, _numKVHeads, _headDimension }),
            new[] { 0, 2, 1, 3 });

        Tensor<T> context;
        // The fused GQA / Flash kernels only know full causal masking, so a sliding window always takes the
        // explicitly masked SDPA path (ComputeStandardAttention) below.
        if (!cacheBwd
            && _alibiLayer == null
            && _slidingWindowSize == 0
            && AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is null
            && !AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsTrainingTrace)
        {
            // â”€â”€ Inference fast path â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
            // Fused interleaved RoPE + GQA-aware scaled-dot-product attention, both
            // dispatched to the device engine (float-specialized CPU / GPU kernels).
            // This eliminates the two dominant CPU self-time costs on the decoder
            // forward: the managed RoPE rotate loop (RotateTensor) and the scalar
            // ExpandKVHeads copy. The SDPA kernel broadcasts the shared KV heads
            // internally, so no expanded [batch, numHeads, seq, headDim] K/V is ever
            // materialized. Numerically identical to the training path below:
            //   - ApplyRoPEInterleaved matches RotateTensor exactly (GPT-J/GGML 2i,2i+1)
            //   - ScaledDotProductAttentionGqa uses scale = 1/sqrt(headDim), the same
            //     causal offset (key j visible to query i iff j <= i + (seqK - seqQ)),
            //     and the same attn-logit soft-cap.
            // Only taken outside training (no backward caches / no tape) and without
            // ALiBi (which needs the additive-bias FlashAttention path).
            if (_ropeLayer != null)
            {
                var (cosCache, sinCache) = _ropeLayer.GetInterleavedCaches(seqLen);
                queries = Engine.ApplyRoPEInterleaved(queries, cosCache, sinCache, startPosition: 0);
                keys = Engine.ApplyRoPEInterleaved(keys, cosCache, sinCache, startPosition: 0);
            }

            context = Engine.ScaledDotProductAttentionGqa(
                queries, keys, values,
                scale: AttentionScale,
                isCausal: _useCausalMask,
                softcap: _attnLogitSoftcap);
        }
        else
        {
            // â”€â”€ Training / ALiBi path (tape-recorded, manual-backward caches) â”€â”€â”€â”€â”€
            // Apply RoPE to Q and K (before KV head expansion)
            if (_ropeLayer != null)
            {
                (queries, keys) = _ropeLayer.ApplyRoPE(queries, keys, startPosition: 0);
            }

            _lastProjectedQueries = cacheBwd ? queries : null;
            _lastProjectedKeys = cacheBwd ? keys : null;
            _lastProjectedValues = cacheBwd ? values : null;

            // Expand K/V heads to match Q heads via repeat
            var expandedKeys = ExpandKVHeads(keys);
            var expandedValues = ExpandKVHeads(values);

            _lastExpandedKeys = cacheBwd ? expandedKeys : null;
            _lastExpandedValues = cacheBwd ? expandedValues : null;

            // Compute attention with weights caching: [batch, numHeads, seqQ, seqKV]
            // The attention-logit soft-cap flows only through the standard fused SDPA path; the ALiBi
            // FlashAttention path has no soft-cap parameter, so reject the (never-faithful) combination
            // rather than silently dropping the cap.
            if (_alibiLayer != null && _attnLogitSoftcap > 0.0)
            {
                throw new InvalidOperationException(
                    "attnLogitSoftcap is not supported together with ALiBi positional bias; " +
                    "the soft-cap applies only to the standard scaled dot-product attention path.");
            }
            if (_alibiLayer != null)
            {
                var (ctx, attentionWeights) = ComputeALiBiAttention(queries, expandedKeys, expandedValues, seqLen, batchSize);
                _lastAttentionWeights = cacheBwd ? attentionWeights : null;
                context = ctx;
            }
            else if (!cacheBwd && _attnLogitSoftcap <= 0.0 && _slidingWindowSize == 0
                && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
            {
                _lastAttentionWeights = null;
                context = Engine.FlashAttention(
                    queries,
                    expandedKeys,
                    expandedValues,
                    scale: AttentionScale,
                    isCausal: _useCausalMask,
                    out _,
                    attentionBias: null);
            }
            else
            {
                var (ctx, attentionWeights) = ComputeStandardAttentionWithWeights(queries, expandedKeys, expandedValues);
                _lastAttentionWeights = cacheBwd ? attentionWeights : null;
                context = ctx;
            }
        }

        // Reshape back: [batch, numHeads, seq, headDim] -> [batch, seq, embDim]
        var contextPermuted = Engine.TensorPermute(context, new[] { 0, 2, 1, 3 });
        var contextTransposed = Engine.Reshape(
            contextPermuted,
            new[] { batchSize * seqLen, _numHeads * _headDimension });

        if (_useSinkFreeGate)
        {
            contextTransposed = AttentionSinkFreeOutputGate.Apply(
                Engine, contextTransposed, input2D, _sinkFreeGateWeights);
        }

        // Output projection
        var output = _outputProjection is null
            ? Engine.TensorMatMul(contextTransposed, _outputWeights)
            : _outputProjection.Forward(contextTransposed);
        var output3D = Engine.Reshape(output, new[] { batchSize, seqLen, _embeddingDimension });

        // Add bias â€” reshape bias fresh each call so the tape has a live GradFn
        // chain from _outputBias on every training step (a cached reshape primed
        // during inference would dead-end backward at the cached handle).
        var outputWithBias = OwnsOutputBias
            ? Engine.TensorAdd(output3D, Engine.Reshape(_outputBias, new[] { 1, 1, _embeddingDimension }))
            : output3D;
        var result = ApplyActivation(outputWithBias);

        // Reshape back to original rank â€” via Engine for tape recording.
        if (rank == 2)
            return Engine.Reshape(result, new[] { seqLen, _embeddingDimension });

        var outputShape = new int[rank];
        for (int i = 0; i < rank - 2; i++)
            outputShape[i] = input.Shape[i];
        outputShape[rank - 2] = seqLen;
        outputShape[rank - 1] = _embeddingDimension;
        return Engine.Reshape(result, outputShape);
    }

    /// <summary>
    /// Expands K/V from [batch, numKVHeads, seq, headDim] to [batch, numHeads, seq, headDim]
    /// by repeating each KV head headsPerGroup times.
    /// </summary>
    private Tensor<T> ExpandKVHeads(Tensor<T> kv)
    {
        if (_numKVHeads == _numHeads)
            return kv; // No expansion needed (standard MHA)

        // Repeat through the engine so the operation is represented on the tape. The former
        // scalar-copy loop produced the correct forward values but created a detached tensor,
        // dropping every K/V contribution to the input and projection weights.
        return Engine.TensorRepeatInterleave(kv, _headsPerGroup, dim: 1);
    }

    private (Tensor<T> Context, Tensor<T> AttentionWeights) ComputeALiBiAttention(
        Tensor<T> queries, Tensor<T> keys, Tensor<T> values, int seqLen, int batchSize)
    {
        var aliBiBias = _alibiLayer?.ComputeBias(seqLen, seqLen);
        // The ALiBi bias masks only future keys; a sliding window must also hide keys older than the window,
        // otherwise a local-attention layer configured with ALiBi silently attends to the whole prefix.
        if (aliBiBias is not null && _slidingWindowSize > 0)
            aliBiBias = MaskKeysOutsideWindow(aliBiBias, seqLen, seqLen);
        var flashConfig = new FlashAttentionConfig { ReturnAttentionWeights = true };
        var (flashOutput, flashWeights) = FlashAttention<T>.Forward(queries, keys, values, flashConfig, attentionBias: aliBiBias);
        if (flashWeights is null)
        {
            throw new InvalidOperationException(
                "FlashAttention returned null attention weights despite ReturnAttentionWeights=true. " +
                "This would corrupt the backward pass. Ensure FlashAttention.Forward returns weights when requested.");
        }
        return (flashOutput, flashWeights);
    }

    // Sets bias entries to -infinity for keys at least `window` positions behind the query (by selection, so
    // allowed entries are never multiplied by an infinity). Bias shape: [heads, seqQ, seqKV].
    private Tensor<T> MaskKeysOutsideWindow(Tensor<T> bias, int seqQ, int seqKV)
    {
        int keyOffset = seqKV - seqQ;
        var queryPos = Engine.Reshape(
            Engine.TensorAddScalar(Engine.TensorArange<int>(0, seqQ), keyOffset), new[] { seqQ, 1 });
        var keyPos = Engine.Reshape(Engine.TensorArange<int>(0, seqKV), new[] { 1, seqKV });
        var age = Engine.TensorSubtract(
            Engine.TensorBroadcastTo(queryPos, new[] { seqQ, seqKV }),
            Engine.TensorBroadcastTo(keyPos, new[] { seqQ, seqKV }));
        var tooOld = Engine.TensorBroadcastTo(
            Engine.Reshape(Engine.TensorGreaterThan(age, _slidingWindowSize - 1).Cast<T>(), new[] { 1, seqQ, seqKV }),
            new[] { bias.Shape[0], seqQ, seqKV });
        var blocked = Engine.TensorFullLike(bias, NumOps.FromDouble(double.NegativeInfinity));
        return Engine.TensorWhere(tooOld, blocked, bias);
    }

    private (Tensor<T> Context, Tensor<T> AttentionWeights) ComputeStandardAttentionWithWeights(
        Tensor<T> queries, Tensor<T> keys, Tensor<T> values)
    {
        // Causal decoder without a soft-cap: use FlashAttention's causal mask (softcap-free path), the same
        // mechanism the stateless paged fallback uses. Soft-capped causal attention (Gemma-2) falls through
        // to the Engine SDPA path below, which applies an additive causal mask so the cap and mask compose.
        if (_useCausalMask
            && _attnLogitSoftcap <= 0.0
            && _slidingWindowSize == 0
            && AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is null
            && !AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsTrainingTrace)
        {
            var flashConfig = new FlashAttentionConfig { ReturnAttentionWeights = true, UseCausalMask = true };
            var (flashOutput, flashWeights) = FlashAttention<T>.Forward(
                queries.Contiguous(), keys.Contiguous(), values.Contiguous(), flashConfig);
            if (flashWeights is null)
            {
                throw new InvalidOperationException(
                    "FlashAttention returned null attention weights despite ReturnAttentionWeights=true.");
            }
            return (flashOutput, flashWeights);
        }

        var context = ComputeStandardAttention(queries, keys, values, out var attentionWeights);
        return (context, attentionWeights);
    }

    private Tensor<T> ComputeStandardAttention(Tensor<T> queries, Tensor<T> keys, Tensor<T> values, out Tensor<T> attentionWeightsOut)
    {
        // Standard scaled dot-product attention: softmax(QÂ·K^T / sqrt(d_k)) Â· V.
        // Manual implementation was 6 nested loops doing per-element NumOps
        // dispatches â€” O(batch Â· numHeads Â· seqLenQ Â· seqLenKV Â· headDim) virtual
        // calls per QÂ·K^T pass plus the same again for attnÂ·V. Replaced with
        // Engine.ScaledDotProductAttention which fuses QÂ·K^T, scale, softmax,
        // and attnÂ·V into one kernel call (and gives a SIMD/GPU dispatch when
        // available).
        int headDim = queries.Shape[3];
        // Causal decoders pass a boolean mask (true = a query may attend to that key, i.e. key <= query),
        // so future keys are excluded before the softmax. Non-causal (encoder) attention passes no mask.
        Tensor<bool>? mask = _useCausalMask
            ? GetCausalMask(queries.Shape[0], queries.Shape[1], queries.Shape[2], keys.Shape[2])
            : null;
        return Engine.ScaledDotProductAttention(
            queries, keys, values,
            mask,
            scale: _queryPreAttentionScalar > 0.0 ? AttentionScale : 1.0 / Math.Sqrt(headDim),
            out attentionWeightsOut,
            softcap: _attnLogitSoftcap);
    }

    // Materializes the [batch, heads, seqQ, seqKV] boolean causal mask the fused SDPA kernel consumes (it
    // does not broadcast the batch/head dims). The per-(seqQ,seqKV) row plane is computed ONCE with a flat
    // fill and cached; each forward only block-copies that plane across batch*heads (no scalar indexer, no
    // O(seq^2) recompute). The masked attention itself stays in the fused Engine kernel (SIMD/GPU).
    private Tensor<bool> GetCausalMask(int batch, int heads, int seqQ, int seqKV)
    {
        int window = _slidingWindowSize;
        var plane = _causalPatternCache.GetOrAdd((seqQ, seqKV), key =>
        {
            var (sq, skv) = key;
            var p = new bool[sq * skv];
            // A query at position i (over the last sq keys) attends to keys [0 .. keyOffset + i], or with a
            // sliding window only to the last `window` of them: [keyOffset + i - window + 1 .. keyOffset + i].
            int keyOffset = skv - sq;
            for (int i = 0; i < sq; i++)
            {
                int lastAllowed = Math.Min(keyOffset + i, skv - 1);
                int firstAllowed = window > 0 ? Math.Max(0, keyOffset + i - window + 1) : 0;
                int rowBase = i * skv;
                for (int j = firstAllowed; j <= lastAllowed; j++)
                {
                    p[rowBase + j] = true;
                }
            }
            return p;
        });

        int planeLen = seqQ * seqKV;
        var data = new bool[batch * heads * planeLen];
        for (int k = 0; k < batch * heads; k++)
        {
            Array.Copy(plane, 0, data, k * planeLen, planeLen);
        }
        return new Tensor<bool>(data, new[] { batch, heads, seqQ, seqKV });
    }

    /// <summary>
    /// Aggregates expanded K/V gradients from [batch, numHeads, seq, headDim]
    /// back to [batch, numKVHeads, seq, headDim] by summing across head groups.
    /// </summary>
    private Tensor<T> AggregateKVGradients(Tensor<T> expandedGrad, int batchSize, int seqLen)
    {
        if (_numKVHeads == _numHeads)
            return expandedGrad; // No aggregation needed (standard MHA)

        // Query head qh = kvh * headsPerGroup + g feeds KV head kvh: sum each group's heads.
        var grouped = Engine.Reshape(
            expandedGrad, new[] { batchSize, _numKVHeads, _headsPerGroup, seqLen, _headDimension });
        return Engine.ReduceSum(grouped, new[] { 2 }, false);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        EnsureWeightsMaterialized();
        if (_queryWeightsGradient == null || _keyWeightsGradient == null ||
            _valueWeightsGradient == null || _outputWeightsGradient == null ||
            (_useOutputBias && _outputBiasGradient == null))
        {
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");
        }

        T negLR = NumOps.Negate(learningRate);
        Engine.TensorAddInPlace(_queryWeights, Engine.TensorMultiplyScalar(_queryWeightsGradient, negLR));
        Engine.TensorAddInPlace(_keyWeights, Engine.TensorMultiplyScalar(_keyWeightsGradient, negLR));
        Engine.TensorAddInPlace(_valueWeights, Engine.TensorMultiplyScalar(_valueWeightsGradient, negLR));
        Engine.TensorAddInPlace(_outputWeights, Engine.TensorMultiplyScalar(_outputWeightsGradient, negLR));
        if (_useOutputBias && _outputBiasGradient is not null)
            Engine.TensorAddInPlace(_outputBias, Engine.TensorMultiplyScalar(_outputBiasGradient, negLR));
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _queryWeightsGradient = null;
        _keyWeightsGradient = null;
        _valueWeightsGradient = null;
        _outputWeightsGradient = null;
        _outputBiasGradient = null;
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _lastProjectedQueries = null;
        _lastProjectedKeys = null;
        _lastProjectedValues = null;
        _lastExpandedKeys = null;
        _lastExpandedValues = null;
        _lastAttentionWeights = null;
        _originalInputShape = null;
        _queryWeightsGradient = null;
        _keyWeightsGradient = null;
        _valueWeightsGradient = null;
        _outputWeightsGradient = null;
        _outputBiasGradient = null;
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        // Persist the constructor's full parameter set so DeserializationHelper
        // can reconstruct the layer without fabricating any dimension. Without
        // SequenceLength + EmbeddingDimension here, the deser path would fall
        // back to inputShape[0]/[1] (correct for rank-2 [seq, dim] payloads)
        // or to hardcoded 16/64 if the shape is degenerate â€” issue #1239.
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        metadata["SequenceLength"] = InputShape[0].ToString();
        metadata["EmbeddingDimension"] = _embeddingDimension.ToString();
        metadata["NumHeads"] = _numHeads.ToString();
        metadata["NumKVHeads"] = _numKVHeads.ToString();
        metadata["UseOutputBias"] = _useOutputBias.ToString();
        metadata["HeadsPerGroup"] = _headsPerGroup.ToString();
        metadata["Variant"] = Variant.ToString();
        metadata["PositionalEncoding"] = PositionalEncoding.ToString();
        // Persist the remaining shape/behaviour-affecting ctor arguments so a deserialized (cloned) layer is
        // functionally identical. Without these a clone silently lost its causal mask, custom head dimension
        // (Gemma), Q/K/V projection bias (Qwen2), attention logit soft-cap (Gemma-2), and RoPE â€” producing
        // wrong outputs on the cloned model (e.g. the paged incremental-serving clone of a GGUF decoder).
        metadata["HeadDimension"] = _headDimension.ToString(ci);
        metadata["UseCausalMask"] = _useCausalMask.ToString();
        metadata["SlidingWindowSize"] = _slidingWindowSize.ToString(ci);
        metadata["UseProjectionBias"] = _useProjectionBias.ToString();
        metadata["AttnLogitSoftcap"] = _attnLogitSoftcap.ToString(ci);
        metadata["QueryPreAttentionScalar"] = _queryPreAttentionScalar.ToString("R", ci);
        metadata["RoPETheta"] = RoPETheta.ToString("R", ci);
        metadata["PositionalMaxSequenceLength"] = _positionalMaxSequenceLength.ToString(ci);
        if (RotaryScaling is { } rotaryScaling) metadata[AiDotNet.NeuralNetworks.Layers.RotaryScaling.MetadataKey] = rotaryScaling.Serialize();
        if (_useSinkFreeGate) metadata[AttentionSinkFreeOutputGate.MetadataKey] = bool.TrueString;
        foreach (AttentionProjection projection in AllProjections)
        {
            if (Installed(projection) is { } layer)
                WriteNestedLayerMetadata(metadata, ProjectionMetadataPrefix(projection), layer);
        }
        return metadata;
    }

    /// <summary>
    /// Gets the query projection weights for external use (e.g., quantization).
    /// </summary>
    public Tensor<T> GetQueryWeights() => EffectiveWeights(AttentionProjection.Query);

    /// <summary>
    /// Gets the key projection weights for external use.
    /// </summary>
    public Tensor<T> GetKeyWeights() => EffectiveWeights(AttentionProjection.Key);

    /// <summary>
    /// Gets the value projection weights for external use.
    /// </summary>
    public Tensor<T> GetValueWeights() => EffectiveWeights(AttentionProjection.Value);

    /// <summary>
    /// Gets the output projection weights for external use.
    /// </summary>
    public Tensor<T> GetOutputWeights() => EffectiveWeights(AttentionProjection.Output);

    private static readonly AttentionProjection[] AllProjections =
        { AttentionProjection.Query, AttentionProjection.Key, AttentionProjection.Value, AttentionProjection.Output };

    internal static string ProjectionMetadataPrefix(AttentionProjection projection) => "Projection." + projection + ".";

    /// <summary>
    /// True when a layer stands in for at least one projection. Rewrites that copy this layer's weights (KV caches,
    /// tensor-parallel shards) do not apply to it; merge the adapters first
    /// (<see cref="AiDotNet.LoRA.LoRAAdapterMerger"/>).
    /// </summary>
    internal bool HasReplacedProjections =>
        _queryProjection is not null || _keyProjection is not null || _valueProjection is not null || _outputProjection is not null;

    private LayerBase<T>? Installed(AttentionProjection projection) => projection switch
    {
        AttentionProjection.Query => _queryProjection,
        AttentionProjection.Key => _keyProjection,
        AttentionProjection.Value => _valueProjection,
        AttentionProjection.Output => _outputProjection,
        _ => throw new ArgumentOutOfRangeException(nameof(projection), projection, "Unknown projection.")
    };

    internal (int In, int Out, bool Bias) ProjectionShape(AttentionProjection projection) => projection switch
    {
        AttentionProjection.Query => (_embeddingDimension, _numHeads * _headDimension, _useProjectionBias),
        AttentionProjection.Key or AttentionProjection.Value => (_embeddingDimension, _numKVHeads * _headDimension, _useProjectionBias),
        _ => (_numHeads * _headDimension, _embeddingDimension, _useOutputBias)
    };

    private ref Tensor<T> OwnWeights(AttentionProjection projection)
    {
        switch (projection)
        {
            case AttentionProjection.Query: return ref _queryWeights;
            case AttentionProjection.Key: return ref _keyWeights;
            case AttentionProjection.Value: return ref _valueWeights;
            default: return ref _outputWeights;
        }
    }

    private ref Tensor<T> OwnBias(AttentionProjection projection)
    {
        switch (projection)
        {
            case AttentionProjection.Query: return ref _queryBias;
            case AttentionProjection.Key: return ref _keyBias;
            case AttentionProjection.Value: return ref _valueBias;
            default: return ref _outputBias;
        }
    }

    /// <summary>
    /// The projection as a layer of its own: the one put there with <see cref="ReplaceProjection"/>, or a new linear
    /// <see cref="DenseLayer{T}"/> holding a copy of this layer's weights. The copy changes nothing here until it, or an
    /// adapter around it, is handed to <see cref="ReplaceProjection"/>.
    /// </summary>
    /// <param name="projection">Which projection.</param>
    public LayerBase<T> GetProjection(AttentionProjection projection)
    {
        if (Installed(projection) is { } installed) return installed;

        EnsureWeightsMaterialized();
        var (inputs, outputs, bias) = ProjectionShape(projection);
        var dense = NewLinear(inputs, outputs, bias);
        OwnWeights(projection).AsSpan().CopyTo(dense.GetWeights().AsWritableSpan());
        if (bias) OwnBias(projection).AsSpan().CopyTo(dense.GetBiases().AsWritableSpan());
        dense.SetTrainingMode(IsTrainingMode);
        return dense;
    }

    /// <summary>
    /// Runs <paramref name="replacement"/> in place of a projection, for example a LoRA adapter around the layer
    /// <see cref="GetProjection"/> returned. It takes a [batch, features] input. A plain linear
    /// <see cref="DenseLayer{T}"/> of the right shape (a merged adapter) is taken back into this layer's own weights, which
    /// restores the faster paths.
    /// </summary>
    /// <param name="projection">Which projection.</param>
    /// <param name="replacement">The layer to run.</param>
    public void ReplaceProjection(AttentionProjection projection, LayerBase<T> replacement)
    {
        if (replacement is null) throw new ArgumentNullException(nameof(replacement));
        EnsureWeightsMaterialized();
        var (inputs, outputs, bias) = ProjectionShape(projection);
        RequireWidths(replacement, inputs, outputs);

        if (Installed(projection) is { } previous) UnregisterSubLayer(previous);

        if (replacement is DenseLayer<T> { ScalarActivation: null or IdentityActivation<T>, VectorActivation: null } dense
            && dense.UseBias == bias && WeightsAlreadyAllocated(dense.GetWeights(), inputs, outputs))
        {
            Install(projection, null);
            OwnWeights(projection) = OwnedCopy(dense.GetWeights());
            OwnBias(projection) = bias ? OwnedCopy(dense.GetBiases()) : new Tensor<T>([0]);
        }
        else
        {
            Install(projection, replacement);
            OwnWeights(projection) = new Tensor<T>([0]);
            OwnBias(projection) = new Tensor<T>([0]);
        }

        RegisterProjectionsLast();
        InvalidateDerivedParameterCaches();
        BumpParameterEpoch();
    }

    // A saved layer's weights are matched to its children by position, so the order must not depend on which projection was
    // replaced first or on whether the positional encoding was configured before or after.
    private void RegisterProjectionsLast()
    {
        if (!HasReplacedProjections) return;
        foreach (var layer in ReplacedProjections)
        {
            if (layer is null) continue;
            UnregisterSubLayer(layer);
            RegisterSubLayer(layer);
        }
    }

    private void Install(AttentionProjection projection, LayerBase<T>? layer)
    {
        switch (projection)
        {
            case AttentionProjection.Query: _queryProjection = layer; break;
            case AttentionProjection.Key: _keyProjection = layer; break;
            case AttentionProjection.Value: _valueProjection = layer; break;
            default: _outputProjection = layer; break;
        }
    }

    private static DenseLayer<T> NewLinear(int inputs, int outputs, bool bias)
    {
        var dense = new DenseLayer<T>(outputs, activationFunction: new IdentityActivation<T>(), biasMode: bias ? BiasMode.Always : BiasMode.Never);
        dense.ResolveFromShape(new[] { inputs });
        return dense;
    }

    private static Tensor<T> OwnedCopy(Tensor<T> source)
    {
        var copy = new Tensor<T>(source.Shape.ToArray());
        source.AsSpan().CopyTo(copy.AsWritableSpan());
        return copy;
    }

    // What the layer computes with: its own weights, or those of the layer standing in for them with any adapter merged.
    private Tensor<T> EffectiveWeights(AttentionProjection projection)
    {
        EnsureWeightsMaterialized();
        return Installed(projection) switch
        {
            null => OwnWeights(projection),
            ILoRAAdapter<T> adapter when adapter.MergeToOriginalLayer() is LayerBase<T> merged => merged.GetWeights()
                ?? throw new InvalidOperationException($"The merged {projection} projection has no weight matrix."),
            var layer => layer.GetWeights() ?? throw new InvalidOperationException($"The {projection} projection has no weight matrix.")
        };
    }

    private LayerBase<T>?[] ReplacedProjections => new[] { _queryProjection, _keyProjection, _valueProjection, _outputProjection };

    /// <inheritdoc/>
    private protected override bool ExtraStateIncludes(object inner)
        => HasReplacedProjections && NestedSerializationExtras.Include(ReplacedProjections, inner);

    int ILayerSerializationExtras<T>.ExtraParameterCount => HasReplacedProjections ? NestedSerializationExtras.Count<T>(ReplacedProjections) : 0;

    Vector<T> ILayerSerializationExtras<T>.GetExtraParameters()
        => HasReplacedProjections ? NestedSerializationExtras.Get<T>(ReplacedProjections) : Vector<T>.Empty();

    void ILayerSerializationExtras<T>.SetExtraParameters(Vector<T> extraParameters)
        => NestedSerializationExtras.Set<T>(ReplacedProjections, extraParameters);
}
