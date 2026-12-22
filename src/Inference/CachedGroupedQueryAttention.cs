// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds when this import shadows them from a nearer scope.
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Inference;

/// <summary>
/// Grouped-Query Attention with KV-Cache support for efficient autoregressive inference.
/// </summary>
/// <remarks>
/// <para>
/// This layer extends GQA with KV-cache support. The cache stores only numKVHeads sets
/// of keys and values (not numHeads), reducing cache memory proportionally.
/// During generation, K/V heads are expanded to match Q heads only for the attention computation.
/// </para>
/// <para><b>For Beginners:</b> This is a fast version of GQA for text generation.
///
/// Memory savings compared to cached standard MHA:
/// - Llama 2 70B: numHeads=64, numKVHeads=8 → 8x less KV-cache memory
/// - The cache stores only 8 K/V sets instead of 64
/// - During attention, each K/V set is shared by 8 query heads
///
/// This is critical for serving large models with limited GPU memory.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for computations.</typeparam>
// Rank 3 ONLY, forced by the code: both ForwardStandard and ForwardWithCache read `input.Shape[0]` as
// batch and `input.Shape[1]` as sequence length, then reshape to [batch, seqLen, heads, headDimension].
//
// Shape-preserving at that rank. Sharing KV heads across query heads is a MEMORY optimisation, not a
// shape one - ExpandKVHeads widens the cached keys and values back to _numHeads before the attention,
// and both paths end `.Reshape(batchSize, seqLen, numHeads * headDimension)` followed by the output
// projection back to the embedding width - so neither the grouping nor the cache is visible in the output shape.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class CachedGroupedQueryAttention<T> : LayerBase<T>, IShapeContract, IRotaryScalingHost
{
    private readonly int _numHeads;
    private readonly int _numKVHeads;
    private readonly int _headDimension;
    private readonly int _embeddingDimension;
    private readonly int _headsPerGroup;
    private readonly bool _useFlashAttention;
    private readonly bool _useCausalMask;

    // Projection weights (initialized in constructor, never reassigned)
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _queryWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _keyWeights;  // Reduced: [embDim, numKVHeads * headDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _valueWeights; // Reduced: [embDim, numKVHeads * headDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outputWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(_useOutputBias))]
    private Tensor<T> _outputBias;
    // Optional Q/K/V projection biases (Qwen2 / StarCoder2), after the output bias as in GroupedQueryAttentionLayer, so
    // the two layers share one flat parameter layout. Zero-length and out of the parameter set when unused.
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(_useProjectionBias))]
    private Tensor<T> _queryBias;
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(_useProjectionBias))]
    private Tensor<T> _keyBias;
    [TrainableParameter(Role = PersistentTensorRole.Biases, Condition = nameof(_useProjectionBias))]
    private Tensor<T> _valueBias;
    private readonly bool _useProjectionBias;
    private readonly bool _useOutputBias;

    // How many keys a query sees, its own included (Mistral); 0 for all.
    private readonly int _slidingWindowSize;

    // Score scale (Gemma-2 query_pre_attn_scalar; otherwise 1/sqrt(headDim)) and attention-logit soft-cap (0 = none),
    // carried over from the GroupedQueryAttentionLayer this layer replaces.
    private readonly double _attentionScale;
    private readonly double _attnLogitSoftcap;

    // KV-Cache reference
    private KVCache<T>? _cache;
    private int _layerIndex;

    // Positional encoding
    private int _positionalMaxSequenceLength = 2048;
    private RotaryPositionalEncodingLayer<T>? _ropeLayer;
    private ALiBiPositionalBiasLayer<T>? _alibiLayer;

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    /// <summary>
    /// Gets or sets whether the layer is in inference mode (uses cache).
    /// </summary>
    public bool InferenceMode { get; set; } = false;

    /// <summary>
    /// Gets the number of query heads.
    /// </summary>
    public int HeadCount => _numHeads;

    /// <summary>
    /// Gets the number of KV heads (may be less than HeadCount).
    /// </summary>
    public int KVHeadCount => _numKVHeads;

    /// <summary>
    /// Gets the dimension of each attention head.
    /// </summary>
    public int HeadDimension => _headDimension;

    /// <summary>
    /// Gets the positional encoding type.
    /// </summary>
    public PositionalEncodingType PositionalEncoding { get; private set; } = PositionalEncodingType.None;

    /// <summary>
    /// Gets or sets the KV-Cache.
    /// </summary>
    public KVCache<T>? Cache
    {
        get => _cache;
        set => _cache = value;
    }

    /// <summary>
    /// Gets or sets the layer index for cache indexing.
    /// </summary>
    public int LayerIndex
    {
        get => _layerIndex;
        set => _layerIndex = value;
    }

    /// <summary>Construction state: the 'sequenceLength' the layer was built with.</summary>
    private readonly int _sequenceLength;

    /// <summary>
    /// Creates a new cached GQA layer.
    /// </summary>
    public CachedGroupedQueryAttention(
        int sequenceLength,
        int embeddingDimension,
        int numHeads,
        int numKVHeads,
        bool useFlashAttention = true,
        int layerIndex = 0,
        bool useCausalMask = true,
        IActivationFunction<T>? activationFunction = null)
        : this(sequenceLength, embeddingDimension, numHeads, numKVHeads, useFlashAttention, layerIndex, useCausalMask,
            activationFunction, DefaultHeadDimension(embeddingDimension, numHeads), useProjectionBias: false,
            attentionScale: 0.0, attnLogitSoftcap: 0.0)
    {
    }

    /// <summary>
    /// Creates a cached GQA layer with the full geometry of the <see cref="GroupedQueryAttentionLayer{T}"/> it replaces:
    /// an explicit head dimension (<c>numHeads * headDimension</c> may differ from <paramref name="embeddingDimension"/>,
    /// e.g. Mistral-Nemo or Gemma-7B), Q/K/V projection biases, the score scale and the attention-logit soft-cap.
    /// </summary>
    /// <param name="attentionScale">Multiplier on Q·Kᵀ; 0 for 1/√headDimension.</param>
    /// <param name="attnLogitSoftcap">Soft-cap magnitude on the scaled scores; 0 for none.</param>
    /// <param name="useOutputBias">Whether the output projection has a bias.</param>
    /// <param name="slidingWindowSize">How many keys a query sees, its own included; 0 for all.</param>
    internal CachedGroupedQueryAttention(
        int sequenceLength,
        int embeddingDimension,
        int numHeads,
        int numKVHeads,
        bool useFlashAttention,
        int layerIndex,
        bool useCausalMask,
        IActivationFunction<T>? activationFunction,
        int headDimension,
        bool useProjectionBias,
        double attentionScale,
        double attnLogitSoftcap,
        bool useOutputBias = true,
        int slidingWindowSize = 0)
        : base(
            [sequenceLength, embeddingDimension],
            [sequenceLength, embeddingDimension],
            activationFunction ?? new IdentityActivation<T>())
    {
        _sequenceLength = sequenceLength;
        if (headDimension <= 0)
            throw new ArgumentException($"headDimension ({headDimension}) must be positive.", nameof(headDimension));
        if (numKVHeads <= 0 || numHeads % numKVHeads != 0)
            throw new ArgumentException($"numHeads ({numHeads}) must be divisible by numKVHeads ({numKVHeads}).");
        if (attentionScale < 0.0)
            throw new ArgumentException($"attentionScale ({attentionScale}) must be non-negative (0 = 1/sqrt(headDim)).", nameof(attentionScale));
        if (attnLogitSoftcap < 0.0)
            throw new ArgumentException($"attnLogitSoftcap ({attnLogitSoftcap}) must be non-negative (0 disables the cap).", nameof(attnLogitSoftcap));

        if (slidingWindowSize < 0 || (slidingWindowSize > 0 && !useCausalMask))
            throw new ArgumentException($"slidingWindowSize ({slidingWindowSize}) must be 0, or positive with a causal mask.", nameof(slidingWindowSize));

        _useOutputBias = useOutputBias;
        _slidingWindowSize = slidingWindowSize;
        _numHeads = numHeads;
        _numKVHeads = numKVHeads;
        _headDimension = headDimension;
        _embeddingDimension = embeddingDimension;
        _headsPerGroup = numHeads / numKVHeads;
        _useFlashAttention = useFlashAttention;
        _layerIndex = layerIndex;
        _useCausalMask = useCausalMask;
        _useProjectionBias = useProjectionBias;
        _attentionScale = attentionScale > 0.0 ? attentionScale : 1.0 / Math.Sqrt(headDimension);
        _attnLogitSoftcap = attnLogitSoftcap;

        int qDim = numHeads * headDimension;
        int kvDim = numKVHeads * headDimension;

        _queryWeights = new Tensor<T>([embeddingDimension, qDim]);
        _keyWeights = new Tensor<T>([embeddingDimension, kvDim]);
        _valueWeights = new Tensor<T>([embeddingDimension, kvDim]);
        _outputWeights = new Tensor<T>([qDim, embeddingDimension]);
        _outputBias = new Tensor<T>([useOutputBias ? embeddingDimension : 0]);
        _queryBias = new Tensor<T>([useProjectionBias ? qDim : 0]);
        _keyBias = new Tensor<T>([useProjectionBias ? kvDim : 0]);
        _valueBias = new Tensor<T>([useProjectionBias ? kvDim : 0]);

        // Register the projections. Without this the layer reported ParameterCount 0 despite owning
        // five weight tensors, so GetParameters returned an empty vector and SetParameters was a
        // silent no-op -- the weights could be neither trained nor saved.
        //
        // InferenceOptimizer rewrites a GroupedQueryAttentionLayer into this class and transfers the
        // trained weights through exactly that round-trip. Because the transfer did nothing, the
        // rewritten layer kept its own fresh initialization and produced different outputs from the
        // model it was supposed to be an optimization of.
        RegisterTrainableParameter(_queryWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_keyWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_valueWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputWeights, PersistentTensorRole.Weights);
        if (useOutputBias) RegisterTrainableParameter(_outputBias, PersistentTensorRole.Biases);
        if (useProjectionBias)
        {
            RegisterTrainableParameter(_queryBias, PersistentTensorRole.Biases);
            RegisterTrainableParameter(_keyBias, PersistentTensorRole.Biases);
            RegisterTrainableParameter(_valueBias, PersistentTensorRole.Biases);
        }

        InitializeWeights();
    }

    // The public constructor's head dimension: the embedding split evenly over the heads.
    private static int DefaultHeadDimension(int embeddingDimension, int numHeads)
    {
        if (numHeads <= 0 || embeddingDimension % numHeads != 0)
            throw new ArgumentException($"Embedding dimension ({embeddingDimension}) must be divisible by numHeads ({numHeads}).");
        return embeddingDimension / numHeads;
    }

    /// <summary>Whether the Q/K/V projections carry biases.</summary>
    internal bool UsesProjectionBias => _useProjectionBias;

    /// <summary>Whether the output projection has a bias.</summary>
    internal bool UseOutputBias => _useOutputBias;

    /// <summary>How many keys a query sees, its own included; 0 for all.</summary>
    internal int SlidingWindowSize => _slidingWindowSize;

    /// <summary>The multiplier on Q·Kᵀ.</summary>
    internal double AttentionScale => _attentionScale;

    /// <summary>The attention-logit soft-cap (0 = none).</summary>
    internal double AttnLogitSoftcap => _attnLogitSoftcap;

    /// <summary>The Hugging Face <c>rope_scaling</c> rule on this layer's RoPE, or null.</summary>
    internal RotaryScaling? RotaryScaling => _ropeLayer?.Scaling;

    /// <summary>Rebuilds the configured RoPE with <paramref name="scaling"/> (null for plain RoPE), keeping its base
    /// frequency and table length.</summary>
    internal void ConfigureRotaryScaling(RotaryScaling? scaling)
    {
        var rope = _ropeLayer;
        if (PositionalEncoding != PositionalEncodingType.Rotary || rope is null)
            throw new InvalidOperationException("Rotary scaling requires rotary positional encoding to be configured first.");
        _ropeLayer = new RotaryPositionalEncodingLayer<T>(_positionalMaxSequenceLength, _headDimension, rope.Theta, scaling?.Serialize() ?? string.Empty);
    }

    RotaryScaling? IRotaryScalingHost.RotaryScaling => RotaryScaling;

    void IRotaryScalingHost.ConfigureRotaryScaling(RotaryScaling? scaling) => ConfigureRotaryScaling(scaling);

    /// <summary>
    /// Configures positional encoding.
    /// </summary>
    public void ConfigurePositionalEncoding(
        PositionalEncodingType encodingType,
        double ropeTheta = 10000.0,
        int maxSequenceLength = 2048)
    {
        PositionalEncoding = encodingType;
        _positionalMaxSequenceLength = maxSequenceLength;
        _ropeLayer = null;
        _alibiLayer = null;

        switch (encodingType)
        {
            case PositionalEncodingType.Rotary:
                _ropeLayer = new RotaryPositionalEncodingLayer<T>(
                    maxSequenceLength, _headDimension, ropeTheta);
                break;
            case PositionalEncodingType.ALiBi:
                _alibiLayer = new ALiBiPositionalBiasLayer<T>(_numHeads, maxSequenceLength);
                break;
            case PositionalEncodingType.None:
                break;
            default:
                throw new ArgumentException(
                    $"Unsupported positional encoding type for CachedGroupedQueryAttention: {encodingType}.",
                    nameof(encodingType));
        }
    }

    private void InitializeWeights()
    {
        T scale = NumOps.Sqrt(NumOps.FromDouble(2.0 / (_queryWeights.Shape[0] + _queryWeights.Shape[1])));
        InitializeMatrix(_queryWeights, scale);

        T kvScale = NumOps.Sqrt(NumOps.FromDouble(2.0 / (_keyWeights.Shape[0] + _keyWeights.Shape[1])));
        InitializeMatrix(_keyWeights, kvScale);
        InitializeMatrix(_valueWeights, kvScale);
        InitializeMatrix(_outputWeights, scale);

        _outputBias = new Tensor<T>([_outputBias.Length]);   // a fresh tensor is already zero-filled
    }

    private void InitializeMatrix(Tensor<T> matrix, T scale)
    {
        // Uniform(−0.5, 0.5)·scale, drawn row by row in the same order as before.
        int count = matrix.Shape[0] * matrix.Shape[1];
        var draws = new double[count];
        for (int i = 0; i < count; i++) draws[i] = Random.NextDouble() - 0.5;
        var scaled = Engine.Multiply(new Vector<T>(ConversionsHelper.FromDoubles<T>(draws)), scale);
        scaled.AsSpan().CopyTo(matrix.AsWritableSpan());
        Engine.InvalidatePersistentTensor(matrix);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (InferenceMode && _cache == null)
            throw new InvalidOperationException("InferenceMode is enabled but no KV cache has been set. Call SetCache() before running inference.");

        return InferenceMode
            ? ForwardWithCache(input)
            : ForwardStandard(input);
    }

    private Tensor<T> ProjectOutput(Tensor<T> context)
    {
        var output = context.Multiply(_outputWeights);
        return _useOutputBias ? output.Add(_outputBias) : output;
    }

    // Attention under the sliding window. The keys end at the last query; earlier ones may already be evicted.
    private Tensor<T> AttendWindow(Tensor<T> queries, Tensor<T> keys, Tensor<T> values)
    {
        int batch = queries.Shape[0], length = queries.Shape[2], total = keys.Shape[2];
        int needed = Math.Min(total, _slidingWindowSize + length - 1);
        if (needed < total)
        {
            keys = Engine.TensorNarrow(keys, 2, total - needed, needed);
            values = Engine.TensorNarrow(values, 2, total - needed, needed);
        }
        // One query sees every key that is left, and a short sequence never fills the window.
        if (length == 1 || needed <= _slidingWindowSize)
            return Engine.ScaledDotProductAttentionGqa(queries, keys, values, scale: _attentionScale,
                isCausal: true, softcap: _attnLogitSoftcap);

        var visible = new bool[batch * _numHeads * length * needed];
        for (int q = 0; q < length; q++)
        {
            int own = needed - length + q, first = Math.Max(0, own - _slidingWindowSize + 1);
            for (int plane = 0; plane < batch * _numHeads; plane++)
                visible.AsSpan((((plane * length) + q) * needed) + first, own - first + 1).Fill(true);
        }
        return Engine.ScaledDotProductAttention(queries,
            ExpandKVHeads(keys, batch, needed), ExpandKVHeads(values, batch, needed),
            new Tensor<bool>(visible, new[] { batch, _numHeads, length, needed }),
            scale: _attentionScale, out _, softcap: _attnLogitSoftcap);
    }

    private Tensor<T> ForwardWithCache(Tensor<T> input)
    {
        if (_cache is null)
        {
            throw new InvalidOperationException(
                $"{nameof(CachedGroupedQueryAttention<T>)}: KV cache not attached. Call AttachCache() before using cached inference.");
        }

        int batchSize = input.Shape[0];
        int seqLen = input.Shape[1];

        // Project Q, K, V
        var queries = input.Multiply(_queryWeights);
        var newKeys = input.Multiply(_keyWeights);
        var newValues = input.Multiply(_valueWeights);
        if (_useProjectionBias)
        {
            queries = queries.Add(_queryBias);
            newKeys = newKeys.Add(_keyBias);
            newValues = newValues.Add(_valueBias);
        }

        // Reshape Q: [batch, seq, numHeads, headDim] -> [batch, numHeads, seq, headDim]
        queries = queries.Reshape(batchSize, seqLen, _numHeads, _headDimension).Transpose([0, 2, 1, 3]);

        // Reshape K/V: [batch, seq, numKVHeads, headDim] -> [batch, numKVHeads, seq, headDim]
        newKeys = newKeys.Reshape(batchSize, seqLen, _numKVHeads, _headDimension).Transpose([0, 2, 1, 3]);
        newValues = newValues.Reshape(batchSize, seqLen, _numKVHeads, _headDimension).Transpose([0, 2, 1, 3]);

        var cache = _cache ?? throw new InvalidOperationException("KV cache has not been initialized.");

        // Apply RoPE with the fused, graph-recordable engine op (ApplyRoPEInterleaved) instead of the layer's
        // managed rotation, so the whole forward can be captured/fused on GPU; the CPU path is identical.
        if (_ropeLayer != null)
        {
            // The absolute position of the first new token: under a sliding window the stored length stops at
            // WindowSize after eviction, but positions keep advancing (Mistral-style sliding-window attention).
            int startPosition = _cache.GetLayerPosition(_layerIndex);
            var (cosCache, sinCache) = _ropeLayer.GetInterleavedCaches(startPosition + seqLen);
            queries = Engine.ApplyRoPEInterleaved(queries, cosCache, sinCache, startPosition);
            newKeys = Engine.ApplyRoPEInterleaved(newKeys, cosCache, sinCache, startPosition);
        }

        // Append to cache (cache stores numKVHeads, not numHeads).
        var (keys, values) = _cache.Append(_layerIndex, newKeys, newValues);
        int cachedSeqLen = keys.Shape[2];

        Tensor<T> attentionOutput;
        if (_slidingWindowSize > 0)
        {
            if (_alibiLayer != null) throw new NotSupportedException("A sliding window is not supported together with ALiBi.");
            attentionOutput = AttendWindow(queries, keys, values);
        }
        else if (_alibiLayer != null)
        {
            // ALiBi carries a positional bias the fused GQA op does not model, so keep the expand +
            // FlashAttention path for it. RoPE decoders (the common case) take the recordable GQA path below.
            var expandedKeys = ExpandKVHeads(keys, batchSize, cachedSeqLen);
            var expandedValues = ExpandKVHeads(values, batchSize, cachedSeqLen);
            attentionOutput = FlashAttention<T>.Forward(queries, expandedKeys, expandedValues,
                new FlashAttentionConfig { UseCausalMask = _useCausalMask },
                queryOffset: Math.Max(0, cachedSeqLen - seqLen),
                attentionBias: _alibiLayer.ComputeBias(seqLen, cachedSeqLen, _useCausalMask)).Output;
        }
        else
        {
            // Grouped-query attention with UNEXPANDED K/V as ONE device-agnostic, GPU-recordable op — the KV
            // heads broadcast inside the op (or the fused kernel), dropping the managed ExpandKVHeads hotspot.
            attentionOutput = Engine.ScaledDotProductAttentionGqa(
                queries, keys, values,
                scale: _attentionScale,
                isCausal: _useCausalMask,
                softcap: _attnLogitSoftcap);
        }

        // Reshape and project output
        attentionOutput = attentionOutput.Transpose([0, 2, 1, 3]).Reshape(batchSize, seqLen, _numHeads * _headDimension);
        var output = ProjectOutput(attentionOutput);
        return ApplyActivation(output);
    }

    private Tensor<T> ForwardStandard(Tensor<T> input)
    {
        int batchSize = input.Shape[0];
        int seqLen = input.Shape[1];

        var queries = input.Multiply(_queryWeights);
        var keys = input.Multiply(_keyWeights);
        var values = input.Multiply(_valueWeights);
        if (_useProjectionBias)
        {
            queries = queries.Add(_queryBias);
            keys = keys.Add(_keyBias);
            values = values.Add(_valueBias);
        }

        queries = queries.Reshape(batchSize, seqLen, _numHeads, _headDimension).Transpose([0, 2, 1, 3]);
        keys = keys.Reshape(batchSize, seqLen, _numKVHeads, _headDimension).Transpose([0, 2, 1, 3]);
        values = values.Reshape(batchSize, seqLen, _numKVHeads, _headDimension).Transpose([0, 2, 1, 3]);

        if (_ropeLayer != null)
        {
            (queries, keys) = _ropeLayer.ApplyRoPE(queries, keys, startPosition: 0);
        }

        if (_slidingWindowSize > 0)
        {
            if (_alibiLayer != null) throw new NotSupportedException("A sliding window is not supported together with ALiBi.");
            var windowed = AttendWindow(queries, keys, values);
            return ApplyActivation(ProjectOutput(
                windowed.Transpose([0, 2, 1, 3]).Reshape(batchSize, seqLen, _numHeads * _headDimension)));
        }

        // A non-default score scale or a soft-cap (Gemma-2) needs the GQA op, which takes both.
        bool defaultScoring = _attnLogitSoftcap <= 0.0 && Math.Abs(_attentionScale - 1.0 / Math.Sqrt(_headDimension)) <= 1e-15;
        if (_alibiLayer == null && !defaultScoring)
        {
            var scored = Engine.ScaledDotProductAttentionGqa(
                queries, keys, values,
                scale: _attentionScale,
                isCausal: _useCausalMask,
                softcap: _attnLogitSoftcap);
            scored = scored.Transpose([0, 2, 1, 3]).Reshape(batchSize, seqLen, _numHeads * _headDimension);
            return ApplyActivation(ProjectOutput(scored));
        }

        var expandedKeys = ExpandKVHeads(keys, batchSize, seqLen);
        var expandedValues = ExpandKVHeads(values, batchSize, seqLen);

        Tensor<T> attentionOutput = _useFlashAttention || _alibiLayer != null
            ? FlashAttention<T>.Forward(queries, expandedKeys, expandedValues,
                new FlashAttentionConfig { UseCausalMask = _useCausalMask },
                attentionBias: _alibiLayer?.ComputeBias(seqLen, seqLen, _useCausalMask)).Output
            : StandardAttention(queries, expandedKeys, expandedValues, _useCausalMask);

        attentionOutput = attentionOutput.Transpose([0, 2, 1, 3]).Reshape(batchSize, seqLen, _numHeads * _headDimension);
        var output = ProjectOutput(attentionOutput);
        return ApplyActivation(output);
    }

    private Tensor<T> ExpandKVHeads(Tensor<T> kv, int batchSize, int seqLen)
    {
        if (_numKVHeads == _numHeads)
            return kv;

        // Each KV head's [seqLen, headDim] block is repeated for the query heads of its group.
        var source = kv.ToArray();
        int block = seqLen * _headDimension;
        int kvStride = kv.Shape[2] * _headDimension;
        var expanded = new T[batchSize * _numHeads * block];
        for (int b = 0; b < batchSize; b++)
        {
            for (int kvh = 0; kvh < _numKVHeads; kvh++)
            {
                var kvBlock = source.AsSpan((b * _numKVHeads + kvh) * kvStride, block);
                for (int g = 0; g < _headsPerGroup; g++)
                {
                    int qh = kvh * _headsPerGroup + g;
                    kvBlock.CopyTo(expanded.AsSpan((b * _numHeads + qh) * block, block));
                }
            }
        }
        return new Tensor<T>(expanded, new[] { batchSize, _numHeads, seqLen, _headDimension });
    }

    private Tensor<T> StandardAttention(Tensor<T> query, Tensor<T> key, Tensor<T> value, bool useCausalMask)
        => StandardAttentionMath.Compute(query, key, value, useCausalMask);

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, string> GetDiagnostics()
    {
        var diagnostics = base.GetDiagnostics();
        diagnostics["NumHeads"] = _numHeads.ToString();
        diagnostics["NumKVHeads"] = _numKVHeads.ToString();
        diagnostics["HeadsPerGroup"] = _headsPerGroup.ToString();
        diagnostics["HeadDimension"] = _headDimension.ToString();
        diagnostics["EmbeddingDimension"] = _embeddingDimension.ToString();
        diagnostics["InferenceMode"] = InferenceMode.ToString();
        diagnostics["PositionalEncoding"] = PositionalEncoding.ToString();
        diagnostics["CacheAttached"] = (_cache != null).ToString();
        return diagnostics;
    }
}
