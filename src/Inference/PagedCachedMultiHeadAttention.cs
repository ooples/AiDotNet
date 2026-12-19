using System.Buffers;
// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds when this import shadows them from a nearer scope.
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Inference.PagedAttention;
using AiDotNet.Inference.Quantization;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Inference;

/// <summary>
/// Multi-head attention layer backed by PagedKVCache for efficient multi-sequence inference.
/// </summary>
/// <remarks>
/// This layer is intended for inference-time usage. When <see cref="InferenceMode"/> is enabled
/// and a <see cref="Kernel"/> is attached, it uses PagedKVCache to avoid reallocations and
/// allow many independent sequences to grow efficiently.
/// <para>
/// <b>Limitation:</b> This layer currently supports <c>batchSize == 1</c> per sequence to avoid cache mixing.
/// For concurrent serving, create one sequence per request (distinct <see cref="SequenceId"/> values).
/// </para>
/// </remarks>
// Rank 3 EXACTLY, which is stricter than the eager MultiHeadAttentionLayer and deliberately so - every
// path in this file indexes all three axes by position. The batched kernel opens with
// `batchSize = input.Shape[0]; seqLen = input.Shape[1]; embDim = input.Shape[2]`, ForwardStateless
// reads `input.Shape[1]` for the ALiBi bias, and SplitHeads reshapes [B, S, headCount*D]. A rank-2
// input would silently read the embedding width out of the sequence axis, so BatchOptional is NOT set:
// the paged KV cache indexes rows by batch position, and there is no unbatched form to be optional about.
//
// SHAPE-PRESERVING, and both forward paths agree. The constructor declares it -
// `base([sequenceLength, embeddingDimension], [sequenceLength, embeddingDimension], ...)` - and
// ForwardStateless materializes exactly that: `new Tensor<T>([batch, seqLen, _embeddingDimension])`.
// The trailing axis comes back at _embeddingDimension because _outputWeights is square
// [embeddingDimension, embeddingDimension]; the input's own width is already pinned to the same number
// by the Q/K/V projections, so the two coincide and this is the matched-layout case - OutputAxesFor is
// generated as Same on every axis rather than hand-written.
//
// GROUPED-QUERY ATTENTION does not reach the contract. K and V project to kvHeadCount * headDimension,
// which is narrower under GQA, but RepeatKV widens each KV head back across its query-head group before
// FlashAttention, and the output projection is over the full query width either way. _kvHeadCount is a
// parameter-count and cache-footprint decision, not a shape one.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "One sequence per batch row; rows are isolated by sequence id in the paged KV cache.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class PagedCachedMultiHeadAttention<T> : LayerBase<T>, IContextAwareInferenceLayer<T>, IShapeContract, IRotaryScalingHost
{
    private readonly int _headCount;
    private readonly int _kvHeadCount;
    private readonly int _headDimension;
    private readonly int _embeddingDimension;
    private readonly bool _useCausalMask;

    // Positional encoding
    private RotaryPositionalEncodingLayer<T>? _ropeLayer;
    private ALiBiPositionalBiasLayer<T>? _alibiLayer;
    private int _positionalMaxSequenceLength = 2048;

    // The per-pair inverse frequencies and cos/sin factor the single-token span rotation uses, taken from _ropeLayer
    // (so a Hugging Face rope_scaling rule applies there too). Null without RoPE.
    private double[]? _spanRopeFrequencies;
    private double _spanRopeScale = 1.0;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _queryWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _keyWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _valueWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outputWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outputBias;

    private int _currentPosition;

    private readonly FlashAttentionConfig _flashConfig;

    private readonly object _kernelWeightsLock = new();
    private float[]? _cachedWQ;
    private float[]? _cachedWK;
    private float[]? _cachedWV;
    private float[]? _cachedWO;
    private Int8WeightOnlyQuantization.QuantizedWeights? _cachedWQInt8;
    private Int8WeightOnlyQuantization.QuantizedWeights? _cachedWKInt8;
    private Int8WeightOnlyQuantization.QuantizedWeights? _cachedWVInt8;
    private Int8WeightOnlyQuantization.QuantizedWeights? _cachedWOInt8;

    // Weight matrices as [inDim, outDim] tensors for the batched-GEMM projection path (Engine.TensorMatMul,
    // which routes to the optimized BLAS/GPU kernels). Built lazily from the Matrix weights and invalidated
    // alongside the float kernel-weight caches when the weights change.
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _wqTensor;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _wkTensor;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _wvTensor;
    [AiDotNet.Attributes.Scratch]
    private Tensor<T>? _woTensor;

    internal bool EnableWeightOnlyQuantization { get; set; }

    /// <summary>
    /// Gets whether this layer supports training.
    /// </summary>
    public override bool SupportsTraining => false;

    /// <summary>
    /// Gets the number of query attention heads.
    /// </summary>
    public int HeadCount => _headCount;

    /// <summary>
    /// Gets the number of key/value attention heads. Equals <see cref="HeadCount"/> for standard multi-head
    /// attention; under grouped-query attention it is smaller (each KV head is shared by
    /// <c>HeadCount / KVHeadCount</c> query heads).
    /// </summary>
    public int KVHeadCount => _kvHeadCount;

    /// <summary>
    /// Gets the dimension of each attention head.
    /// </summary>
    public int HeadDimension => _headDimension;

    /// <summary>
    /// Gets or sets the layer index for KV-cache addressing.
    /// </summary>
    public int LayerIndex { get; set; }

    /// <summary>
    /// Gets or sets whether the layer is in inference mode (uses paged cache).
    /// </summary>
    public bool InferenceMode { get; set; }

    /// <summary>
    /// Gets or sets the PagedAttention kernel (owns the paged cache).
    /// </summary>
    public PagedAttentionKernel<T>? Kernel { get; set; }

    /// <summary>
    /// Gets or sets the sequence ID used for this layer's cache operations.
    /// </summary>
    public long SequenceId { get; set; }

    /// <summary>
    /// Gets the positional encoding type used by this attention layer.
    /// </summary>
    public PositionalEncodingType PositionalEncoding { get; private set; } = PositionalEncodingType.None;

    /// <summary>
    /// Gets the RoPE base frequency (theta) if RoPE is configured.
    /// </summary>
    public double RoPETheta => _ropeLayer?.Theta ?? 10000.0;

    /// <summary>Construction state: the 'sequenceLength' the layer was built with.</summary>
    private readonly int _sequenceLength;

    /// <param name="kvHeadCount">
    /// Number of key/value heads for grouped-query attention. 0 (the default) means "same as
    /// <paramref name="headCount"/>" — standard multi-head attention. When smaller, K/V project to
    /// <c>kvHeadCount * headDim</c> and each KV head is shared by <c>headCount / kvHeadCount</c> query heads.
    /// </param>
    public PagedCachedMultiHeadAttention(
        int sequenceLength,
        int embeddingDimension,
        int headCount,
        bool useCausalMask,
        IActivationFunction<T>? activationFunction = null,
        int kvHeadCount = 0)
        : base(
            [sequenceLength, embeddingDimension],
            [sequenceLength, embeddingDimension],
            activationFunction ?? new IdentityActivation<T>())
    {
        _sequenceLength = sequenceLength;
        if (embeddingDimension % headCount != 0)
        {
            throw new ArgumentException(
                $"Embedding dimension ({embeddingDimension}) must be divisible by head count ({headCount}).",
                nameof(headCount));
        }

        int resolvedKvHeadCount = kvHeadCount > 0 ? kvHeadCount : headCount;
        if (headCount % resolvedKvHeadCount != 0)
        {
            throw new ArgumentException(
                $"Query head count ({headCount}) must be divisible by KV head count ({resolvedKvHeadCount}) for grouped-query attention.",
                nameof(kvHeadCount));
        }

        _embeddingDimension = embeddingDimension;
        _headCount = headCount;
        _kvHeadCount = resolvedKvHeadCount;
        _headDimension = embeddingDimension / headCount;
        _useCausalMask = useCausalMask;

        // K/V project to the (possibly fewer) KV heads; Q/O span the full query heads. Weights are [inDim, outDim].
        int kvProjDim = _kvHeadCount * _headDimension;
        _queryWeights = new Tensor<T>([embeddingDimension, embeddingDimension]);
        _keyWeights = new Tensor<T>([embeddingDimension, kvProjDim]);
        _valueWeights = new Tensor<T>([embeddingDimension, kvProjDim]);
        _outputWeights = new Tensor<T>([embeddingDimension, embeddingDimension]);
        _outputBias = new Tensor<T>([embeddingDimension]);

        // Register the projections. Without this the layer reported ParameterCount 0 despite owning
        // five weight tensors, which made GetParameters return an empty vector and SetParameters a
        // silent no-op -- so the weights could not be read, written, trained, or SAVED. A caller
        // installing its own weights got the constructor's instead, and every different input
        // produced nearly the same output because the projections were never the ones asked for.
        RegisterTrainableParameter(_queryWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_keyWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_valueWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputBias, PersistentTensorRole.Biases);

        _flashConfig = FlashAttentionConfig.Default;
        _flashConfig.UseCausalMask = useCausalMask;
    }

    /// <inheritdoc />
    protected override void OnParameterValuesChanged()
    {
        base.OnParameterValuesChanged();

        // Evaluation uses two derived representations of the projections: the engine's persistent
        // GEMM tensors and the paged kernel's transposed/quantized float copies. LayerBase invalidates
        // the persistent tensors after an in-place restore; clear the kernel copies here as well so
        // batched and single-token decode always observe the same generation of the weights.
        InvalidateKernelWeightCache();
    }

    /// <summary>
    /// Configures positional encoding for this paged cached attention layer.
    /// </summary>
    /// <param name="encodingType">The type of positional encoding to use.</param>
    /// <param name="ropeTheta">Base frequency for RoPE (default: 10000.0).</param>
    /// <param name="maxSequenceLength">Maximum sequence length for pre-computation.</param>
    public void ConfigurePositionalEncoding(
        PositionalEncodingType encodingType,
        double ropeTheta = 10000.0,
        int maxSequenceLength = 2048)
    {
        PositionalEncoding = encodingType;
        _positionalMaxSequenceLength = maxSequenceLength;
        _ropeLayer = null;
        _alibiLayer = null;
        _spanRopeFrequencies = null;
        _spanRopeScale = 1.0;

        switch (encodingType)
        {
            case PositionalEncodingType.Rotary:
                _ropeLayer = new RotaryPositionalEncodingLayer<T>(
                    maxSequenceLength, _headDimension, ropeTheta);
                RefreshSpanRope();
                break;
            case PositionalEncodingType.ALiBi:
                _alibiLayer = new ALiBiPositionalBiasLayer<T>(_headCount, maxSequenceLength);
                break;
            case PositionalEncodingType.None:
                break;
            default:
                throw new ArgumentException(
                    $"Unsupported positional encoding type for PagedCachedMultiHeadAttention: {encodingType}.",
                    nameof(encodingType));
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (!InferenceMode || Kernel == null)
        {
            return ForwardStateless(input);
        }

        // Single-sequence legacy path: use the instance's SequenceId/position and advance it.
        var legacyOutput = ComputePagedAttention(input, new[] { SequenceId }, new[] { _currentPosition }, rowLengths: null);
        _currentPosition += input.Shape[1];
        return legacyOutput;
    }

    /// <inheritdoc/>
    public Tensor<T> ForwardWithContext(Tensor<T> input, InferenceForwardContext ctx)
    {
        if (!InferenceMode || Kernel == null)
        {
            throw new InvalidOperationException(
                $"{nameof(PagedCachedMultiHeadAttention<T>)}.ForwardWithContext requires inference mode with a paged KV kernel.");
        }

        // Concurrency-safe: sequence id + start position come from the per-call context; no shared
        // instance fields are mutated (no _currentPosition writes), so many
        // sequences can drive one shared layer + KV cache at once, isolated by sequence id.
        // Batched context: batch row b belongs to SequenceIds[b] at Positions[b] (one batched decode step
        // across many sequences); otherwise a single sequence occupies the whole (batch=1) input.
        if (ctx.SequenceIds is { } batchSeqIds && ctx.Positions is { } batchPositions)
        {
            return ComputePagedAttention(input, batchSeqIds, batchPositions, ctx.RowLengths);
        }
        return ComputePagedAttention(input, new[] { ctx.SequenceId }, new[] { ctx.Position }, rowLengths: null);
    }

    private Tensor<T> ComputePagedAttention(Tensor<T> input, long[] seqIds, int[] basePositions, int[]? rowLengths)
    {
        // Inference mode: update cache and compute attention token-by-token. Supports both prefill
        // (seqLen>1 for one sequence) and BATCHED decode: batch row b belongs to seqIds[b] starting at
        // basePositions[b], so ONE forward serves many independent sequences over the shared paged cache
        // (the continuous-batching throughput win). Each row is isolated by its own sequence id.
        if (input.Shape.Length < 3)
        {
            throw new ArgumentException("Expected input shape [batch, seqLen, embeddingDim].", nameof(input));
        }

        int batchSize = input.Shape[0];
        int seqLen = input.Shape[1];
        int embDim = input.Shape[2];

        if (embDim != _embeddingDimension)
        {
            throw new ArgumentException($"Expected embeddingDim={_embeddingDimension}, got {embDim}.", nameof(input));
        }

        if (seqIds.Length != batchSize || basePositions.Length != batchSize)
        {
            throw new ArgumentException(
                $"seqIds/basePositions length must equal batch size {batchSize} (got {seqIds.Length}/{basePositions.Length}).");
        }
        if (rowLengths is not null && rowLengths.Length != batchSize)
        {
            throw new ArgumentException(
                $"rowLengths length must equal batch size {batchSize} (got {rowLengths.Length}).");
        }

        var output = new Tensor<T>([batchSize, seqLen, embDim]);
        var outputValues = output.AsWritableSpan();
        var inputValues = input.ToArray();

        // Callers (Forward / ForwardWithContext) only invoke this in inference mode with a kernel,
        // but capture a non-null local so the per-token kernel calls are flow-checked.
        var kernel = Kernel
            ?? throw new InvalidOperationException(
                $"{nameof(PagedCachedMultiHeadAttention<T>)}: paged KV kernel is not initialized.");

        var activation = ScalarActivation
            ?? throw new InvalidOperationException(
                $"{nameof(PagedCachedMultiHeadAttention<T>)}: ScalarActivation not initialized.");

        // Non-quantized models take the batched-GEMM projection path: Q/K/V/O for the whole
        // [batch, seqLen] block are projected in ONE matmul each (routed to the optimized GEMM kernels)
        // instead of a per-token matrix x vector. This is the continuous-batching compute win — a batched
        // decode of N sequences becomes one [N, embDim] x [embDim, projDim] GEMM rather than N mat-vecs.
        // Int8 weight-only quantized models keep the per-token fused kernel path below (its dequant-on-read
        // mat-vec has no batched-GEMM equivalent here yet).
        EnsureKernelWeightCache();
        bool useQuantizedPath = EnableWeightOnlyQuantization && typeof(T) == typeof(float)
            && _cachedWQInt8.HasValue && _cachedWKInt8.HasValue && _cachedWVInt8.HasValue && _cachedWOInt8.HasValue;
        // Batched-GEMM projection pays off only with more than one row (batched decode of several sequences,
        // or a multi-token prefill). A single-token single-sequence decode has one row, where the GEMM
        // dispatch/reshape overhead exceeds a direct mat-vec, so that case keeps the per-token path below.
        if (!useQuantizedPath && batchSize * seqLen > 1)
        {
            return ComputePagedAttentionBatched(input, seqIds, basePositions, rowLengths, kernel, activation);
        }

        // Materialize weights to float spans for the paged kernel.
        // Note: This is intentionally conservative and prioritizes correctness.
        // PagedAttentionKernel's MatVecMul expects matrices stored as [outDim, inDim] row-major.
        // Our weights are stored as [inDim, outDim], so we pass a transposed layout.
        EnsureKernelWeightCache();
        if (_cachedWQ is null || _cachedWK is null || _cachedWV is null || _cachedWO is null)
        {
            throw new InvalidOperationException(
                $"{nameof(PagedCachedMultiHeadAttention<T>)}: Kernel weight cache initialization failed.");
        }

        var wQ = _cachedWQ;
        var wK = _cachedWK;
        var wV = _cachedWV;
        var wO = _cachedWO;

        // Process each token sequentially to ensure causal behavior during prefill.
        var pool = ArrayPool<float>.Shared;
        var hiddenBuffer = pool.Rent(embDim);
        var tokenOutBuffer = pool.Rent(embDim);

        try
        {
            var hidden = hiddenBuffer.AsSpan(0, embDim);
            var tokenOut = tokenOutBuffer.AsSpan(0, embDim);

            var wQInt8 = _cachedWQInt8;
            var wKInt8 = _cachedWKInt8;
            var wVInt8 = _cachedWVInt8;
            var wOInt8 = _cachedWOInt8;

            bool useQuantized = EnableWeightOnlyQuantization &&
                                typeof(T) == typeof(float) &&
                                wQInt8.HasValue &&
                                wKInt8.HasValue &&
                                wVInt8.HasValue &&
                                wOInt8.HasValue;

            // Extract quantized weights once (guaranteed non-null when useQuantized is true)
            var qWeightsQ = useQuantized ? wQInt8.GetValueOrDefault() : default;
            var qWeightsK = useQuantized ? wKInt8.GetValueOrDefault() : default;
            var qWeightsV = useQuantized ? wVInt8.GetValueOrDefault() : default;
            var qWeightsO = useQuantized ? wOInt8.GetValueOrDefault() : default;

            // Pre-compute ALiBi slopes per head for the paged attention path.
            float[]? alibiSlopes = null;
            if (_alibiLayer != null)
            {
                alibiSlopes = AlibiSlopeHelper.ComputeSlopesSingle(_headCount);
            }

            int projDim = _headCount * _headDimension;       // query/output projection width
            int kvProjDim = _kvHeadCount * _headDimension;    // key/value projection width (fewer heads under GQA)
            var queryBuf = pool.Rent(projDim);
            var keyBuf = pool.Rent(kvProjDim);
            var valueBuf = pool.Rent(kvProjDim);
            var attnBuf = pool.Rent(projDim);

            try
            {
                var querySpan = queryBuf.AsSpan(0, projDim);
                var keySpan = keyBuf.AsSpan(0, kvProjDim);
                var valueSpan = valueBuf.AsSpan(0, kvProjDim);
                var attnOutput = attnBuf.AsSpan(0, projDim);

                // Each batch row is an INDEPENDENT sequence (seqIds[b]) at its own start position
                // (basePositions[b]); position advances locally per row, and the instance _currentPosition
                // is NOT touched here, so concurrent sequences do not collide on position state.
                for (int b = 0; b < batchSize; b++)
                {
                long sequenceId = seqIds[b];
                int position = basePositions[b];
                // Right-padded batched prefill: process only this row's valid tokens; the padded tail
                // (t >= rowLen) is skipped — no KV written, output stays zero, and its logits are unread.
                int rowLen = rowLengths is not null ? rowLengths[b] : seqLen;
                for (int t = 0; t < rowLen; t++)
                {
                    for (int d = 0; d < embDim; d++)
                    {
                        hidden[d] = Convert.ToSingle(inputValues[(b * seqLen + t) * embDim + d]);
                    }

                    if (_ropeLayer != null || _alibiLayer != null)
                    {
                        // Decompose the kernel call to inject RoPE/ALiBi.
                        // Step 1: Project Q, K, V
                        if (useQuantized)
                        {
                            MatVecMulInt8(hidden, qWeightsQ, querySpan);
                            MatVecMulInt8(hidden, qWeightsK, keySpan);
                            MatVecMulInt8(hidden, qWeightsV, valueSpan);
                        }
                        else
                        {
                            MatVecMul(hidden, wQ, querySpan, embDim, projDim);
                            MatVecMul(hidden, wK, keySpan, embDim, kvProjDim);
                            MatVecMul(hidden, wV, valueSpan, embDim, kvProjDim);
                        }

                        // Step 2: Apply RoPE to Q (query heads) and K (KV heads)
                        if (_ropeLayer != null)
                        {
                            ApplyRoPEToSpan(querySpan, position, _headCount);
                            ApplyRoPEToSpan(keySpan, position, _kvHeadCount);
                        }

                        // Step 3: Update cache and compute attention via kernel
                        kernel.UpdateCache(keySpan, valueSpan, sequenceId, position, LayerIndex);
                        kernel.ComputeTiledPagedAttention(querySpan, sequenceId, LayerIndex, attnOutput,
                            1.0f / MathF.Sqrt(_headDimension),
                            alibiSlopes: alibiSlopes,
                            queryPosition: position);

                        // Step 4: Output projection
                        if (useQuantized)
                        {
                            MatVecMulInt8(attnOutput, qWeightsO, tokenOut);
                        }
                        else
                        {
                            MatVecMul(attnOutput, wO, tokenOut, projDim, embDim);
                        }
                    }
                    else if (useQuantized)
                    {
                        kernel.ForwardQuantized(
                            hiddenStates: hidden,
                            wQ: qWeightsQ,
                            wK: qWeightsK,
                            wV: qWeightsV,
                            wO: qWeightsO,
                            sequenceId: sequenceId,
                            position: position,
                            layer: LayerIndex,
                            output: tokenOut);
                    }
                    else
                    {
                        kernel.Forward(
                            hiddenStates: hidden,
                            wQ: wQ,
                            wK: wK,
                            wV: wV,
                            wO: wO,
                            sequenceId: sequenceId,
                            position: position,
                            layer: LayerIndex,
                            output: tokenOut);
                    }

                    // Add bias and activation.
                    var tokenValues = new T[embDim];
                    FloatsToT(tokenOut, tokenValues);
                    BiasActivate(tokenValues, 1, activation).CopyTo(outputValues.Slice((b * seqLen + t) * embDim, embDim));

                    // Advance the LOCAL position (the per-call context owns position now). The legacy
                    // Forward path advances the instance _currentPosition itself after this returns.
                    position++;
                }
                }
            }
            finally
            {
                pool.Return(queryBuf);
                pool.Return(keyBuf);
                pool.Return(valueBuf);
                pool.Return(attnBuf);
            }
        }
        finally
        {
            pool.Return(hiddenBuffer);
            pool.Return(tokenOutBuffer);
        }

        return output;
    }

    /// <summary>
    /// Batched-GEMM paged attention for non-quantized models: projects Q/K/V for the whole
    /// [batch, seqLen] block in one matmul each, then walks each row's valid tokens in causal order to
    /// update the paged KV cache and read paged attention, and finally projects the output in one matmul.
    /// Numerically equivalent to the per-token path (same weights) but replaces batchSize x seqLen
    /// per-token mat-vecs with four batched GEMMs — the continuous-batching throughput win.
    /// </summary>
    private Tensor<T> ComputePagedAttentionBatched(
        Tensor<T> input, long[] seqIds, int[] basePositions, int[]? rowLengths,
        PagedAttentionKernel<T> kernel, IActivationFunction<T> activation)
    {
        int batchSize = input.Shape[0];
        int seqLen = input.Shape[1];
        int embDim = input.Shape[2];
        int projDim = _headCount * _headDimension;       // query/output width
        int kvProjDim = _kvHeadCount * _headDimension;    // key/value width (fewer heads under GQA)
        int rows = batchSize * seqLen;
        float scale = 1.0f / MathF.Sqrt(_headDimension);

        // Batched projections: ONE Engine GEMM each over the flattened [rows, embDim] block, routed to the
        // optimized BLAS/GPU kernels (NOT the generic-T Tensor.Multiply, which is a per-element NumOps loop).
        EnsureProjectionWeightTensors();
        var input2D = Engine.Reshape(input, new[] { rows, embDim });
        var q2D = Engine.TensorMatMul(input2D, (_wqTensor ?? throw new InvalidOperationException("_wqTensor is null where it is required."))); // [rows, projDim]
        var k2D = Engine.TensorMatMul(input2D, (_wkTensor ?? throw new InvalidOperationException("_wkTensor is null where it is required."))); // [rows, kvProjDim]
        var v2D = Engine.TensorMatMul(input2D, (_wvTensor ?? throw new InvalidOperationException("_wvTensor is null where it is required."))); // [rows, kvProjDim]
        // Materialize the projected Q/K/V to flat row-major spans once so the causal per-token loop reads
        // them without per-element Tensor indexing (which would round-trip a GPU-resident GEMM result).
        var qFlat = q2D.AsSpan();
        var kFlat = k2D.AsSpan();
        var vFlat = v2D.AsSpan();

        // Pre-compute ALiBi slopes per head (unchanged from the per-token path).
        float[]? alibiSlopes = null;
        if (_alibiLayer != null)
        {
            alibiSlopes = AlibiSlopeHelper.ComputeSlopesSingle(_headCount);
        }

        // Attention output accumulates into a flat [rows, projDim] buffer fed to the batched output GEMM.
        var attnData = new T[rows * projDim];
        var pool = ArrayPool<float>.Shared;
        var qBuf = pool.Rent(projDim);
        var kBuf = pool.Rent(kvProjDim);
        var vBuf = pool.Rent(kvProjDim);
        var aBuf = pool.Rent(projDim);
        try
        {
            var q = qBuf.AsSpan(0, projDim);
            var k = kBuf.AsSpan(0, kvProjDim);
            var v = vBuf.AsSpan(0, kvProjDim);
            var a = aBuf.AsSpan(0, projDim);

            // Each batch row is an INDEPENDENT sequence (seqIds[b]) starting at basePositions[b]. Tokens are
            // walked in causal order so the KV cache grows before each token's attention read; the padded
            // tail (t >= rowLen) is skipped (no KV written, its attn output stays zero).
            for (int b = 0; b < batchSize; b++)
            {
                long sequenceId = seqIds[b];
                int position = basePositions[b];
                int rowLen = rowLengths is not null ? rowLengths[b] : seqLen;

                // Fast prefill: a fresh multi-token sequence (starts at position 0) with no sliding window
                // computes causal attention directly over the contiguous projected Q/K/V — no per-token
                // round-trip through the paged cache. Sliding-window models and continuation prefills
                // (position > 0: chunked prefill or a prefix-cache hit that leaves prior KV in the cache)
                // keep the per-token paged path below, which reads prior cached KV and evicts window blocks.
                if (rowLen > 1 && position == 0 && kernel.Config.WindowSize == 0)
                {
                    PrefillRowContiguous(b, sequenceId, seqLen, rowLen, projDim, kvProjDim, scale,
                        qFlat, kFlat, vFlat, attnData, alibiSlopes, kernel);
                    continue;
                }

                for (int t = 0; t < rowLen; t++)
                {
                    int qRowBase = (b * seqLen + t) * projDim;    // Q/output row (query heads)
                    int kvRowBase = (b * seqLen + t) * kvProjDim; // K/V row (KV heads)
                    for (int d = 0; d < projDim; d++)
                    {
                        q[d] = Convert.ToSingle(qFlat[qRowBase + d]);
                    }
                    for (int d = 0; d < kvProjDim; d++)
                    {
                        k[d] = Convert.ToSingle(kFlat[kvRowBase + d]);
                        v[d] = Convert.ToSingle(vFlat[kvRowBase + d]);
                    }

                    if (_ropeLayer != null)
                    {
                        ApplyRoPEToSpan(q, position, _headCount);
                        ApplyRoPEToSpan(k, position, _kvHeadCount);
                    }

                    kernel.UpdateCache(k, v, sequenceId, position, LayerIndex);
                    kernel.ComputeTiledPagedAttention(q, sequenceId, LayerIndex, a, scale,
                        alibiSlopes: alibiSlopes, queryPosition: position);

                    FloatsToT(a, attnData.AsSpan(qRowBase, projDim));

                    position++;
                }
            }
        }
        finally
        {
            pool.Return(qBuf);
            pool.Return(kBuf);
            pool.Return(vBuf);
            pool.Return(aBuf);
        }

        // Batched output projection (one Engine GEMM) + bias + activation.
        var attn2D = new Tensor<T>(attnData, new[] { rows, projDim });
        var o2D = Engine.TensorMatMul(attn2D, (_woTensor ?? throw new InvalidOperationException("_woTensor is null where it is required."))); // [rows, embDim]
        var projected = o2D.AsSpan();
        var output = new Tensor<T>([batchSize, seqLen, embDim]);
        var outputValues = output.AsWritableSpan();
        for (int b = 0; b < batchSize; b++)
        {
            // Only the row's valid tokens are activated and written, in token order: a stateful activation (one
            // that draws random numbers per call, for example) must not see the padded tail. That tail stays zero.
            int rowLen = rowLengths is not null ? rowLengths[b] : seqLen;
            if (rowLen <= 0) continue;
            int rowBase = b * seqLen * embDim;
            BiasActivate(projected.Slice(rowBase, rowLen * embDim), rowLen, activation)
                .CopyTo(outputValues.Slice(rowBase, rowLen * embDim));
        }

        return output;
    }

    /// <summary>
    /// Fast prefill for one fresh sequence: copies the row's already-projected Q/K/V out of the flattened
    /// GEMM result into contiguous per-position buffers, applies RoPE, persists K/V to the paged cache for
    /// the decode continuation, then computes causal attention over the contiguous buffers in one pass
    /// (<see cref="PagedAttentionKernel{T}.ComputeContiguousCausalPrefill"/>) instead of round-tripping every
    /// query through the paged cache. Numerically equivalent to the per-token paged path (same weights, same
    /// RoPE, same online-softmax order) but avoids O(seqLen^2) paged block-table reads plus per-token allocs.
    /// </summary>
    private void PrefillRowContiguous(
        int b, long sequenceId, int seqLen, int rowLen, int projDim, int kvProjDim, float scale,
        ReadOnlySpan<T> qFlat, ReadOnlySpan<T> kFlat, ReadOnlySpan<T> vFlat,
        T[] attnData, float[]? alibiSlopes, PagedAttentionKernel<T> kernel)
    {
        int qRowStart = b * seqLen * projDim;     // Q/output rows (query heads)
        int kvRowStart = b * seqLen * kvProjDim;  // K/V rows (KV heads)
        int qn = rowLen * projDim;
        int kvn = rowLen * kvProjDim;
        var pool = ArrayPool<float>.Shared;
        var qRoped = pool.Rent(qn);
        var kRoped = pool.Rent(kvn);
        var vLocal = pool.Rent(kvn);
        var attnLocal = pool.Rent(qn);
        try
        {
            for (int t = 0; t < rowLen; t++)
            {
                int qSrc = qRowStart + t * projDim;
                int kvSrc = kvRowStart + t * kvProjDim;
                var qSpan = qRoped.AsSpan(t * projDim, projDim);
                var kSpan = kRoped.AsSpan(t * kvProjDim, kvProjDim);
                var vSpan = vLocal.AsSpan(t * kvProjDim, kvProjDim);
                for (int d = 0; d < projDim; d++)
                {
                    qSpan[d] = Convert.ToSingle(qFlat[qSrc + d]);
                }
                for (int d = 0; d < kvProjDim; d++)
                {
                    kSpan[d] = Convert.ToSingle(kFlat[kvSrc + d]);
                    vSpan[d] = Convert.ToSingle(vFlat[kvSrc + d]);
                }

                if (_ropeLayer != null)
                {
                    ApplyRoPEToSpan(qSpan, t, _headCount);
                    ApplyRoPEToSpan(kSpan, t, _kvHeadCount);
                }

                // Persist RoPE-applied K/V so the decode continuation reads keys consistent with this prefill.
                kernel.UpdateCache(kSpan, vSpan, sequenceId, t, LayerIndex);
            }

            kernel.ComputeContiguousCausalPrefill(
                qRoped.AsSpan(0, qn), kRoped.AsSpan(0, kvn), vLocal.AsSpan(0, kvn),
                rowLen, attnLocal.AsSpan(0, qn), scale, alibiSlopes);

            for (int t = 0; t < rowLen; t++)
            {
                int dst = (b * seqLen + t) * projDim;
                int lo = t * projDim;
                FloatsToT(attnLocal.AsSpan(lo, projDim), attnData.AsSpan(dst, projDim));
            }
        }
        finally
        {
            pool.Return(qRoped);
            pool.Return(kRoped);
            pool.Return(vLocal);
            pool.Return(attnLocal);
        }
    }

    // Builds the [inDim, outDim] weight tensors used by the batched-GEMM projection path, once, from the
    // Matrix weights. Invalidated with the float kernel-weight caches when the weights change.
    private void EnsureProjectionWeightTensors()
    {
        if (_wqTensor is not null && _wkTensor is not null && _wvTensor is not null && _woTensor is not null)
        {
            return;
        }
        lock (_kernelWeightsLock)
        {
            _wqTensor ??= _queryWeights;
            _wkTensor ??= _keyWeights;
            _wvTensor ??= _valueWeights;
            _woTensor ??= _outputWeights;
        }
    }

    private static Tensor<T> MatrixToTensor(Matrix<T> m)
    {
        return new Tensor<T>(m.AsSpan().ToArray(), new[] { m.Rows, m.Columns });
    }

    // Converts float values to T through double; float → double is exact, so each value is the one
    // NumOps.FromDouble would have received.
    private static void FloatsToT(ReadOnlySpan<float> source, Span<T> destination)
    {
        var values = new double[source.Length];
        for (int i = 0; i < values.Length; i++) values[i] = source[i];
        ConversionsHelper.FromDoubles<T>(values, destination);
    }

    // activation(values + bias) for `rows` row-major rows of the embedding width, with the bias add as one engine op.
    private T[] BiasActivate(ReadOnlySpan<T> values, int rows, IActivationFunction<T> activation)
    {
        int width = _outputBias.Length;
        var bias = _outputBias.AsSpan();
        var tiledBias = new T[rows * width];
        for (int r = 0; r < rows; r++) bias.CopyTo(tiledBias.AsSpan(r * width, width));

        var sum = Engine.Add(new Vector<T>(values.Slice(0, rows * width).ToArray()), new Vector<T>(tiledBias)).AsSpan();
        var result = new T[sum.Length];
        for (int i = 0; i < result.Length; i++) result[i] = activation.Activate(sum[i]);
        return result;
    }

    private Tensor<T> ForwardStateless(Tensor<T> input)
    {
        var activation = ScalarActivation
            ?? throw new InvalidOperationException(
                $"{nameof(PagedCachedMultiHeadAttention<T>)}: ScalarActivation not initialized.");

        // Stateless fallback using FlashAttention.
        // Compute Q,K,V projections.
        var (q, k, v) = ComputeQkv(input);

        // FlashAttention expects [B, H, S, D]. Under GQA, K/V carry fewer heads: split them over the KV heads,
        // then repeat each KV head across its query-head group (HF repeat_kv) so all three have headCount heads.
        var qh = SplitHeads(q, _headCount);
        var kh = RepeatKV(SplitHeads(k, _kvHeadCount));
        var vh = RepeatKV(SplitHeads(v, _kvHeadCount));

        // Apply RoPE to Q and K if configured (position starts at 0 for standard forward)
        if (_ropeLayer != null)
        {
            (qh, kh) = _ropeLayer.ApplyRoPE(qh, kh, startPosition: 0);
        }

        // Compute ALiBi bias if configured
        int seqLen = input.Shape[1];
        Tensor<T>? aliBiBias = _alibiLayer?.ComputeBias(seqLen, seqLen, _useCausalMask);

        var (attn, _) = FlashAttention<T>.Forward(qh, kh, vh, _flashConfig, attentionBias: aliBiBias);

        // Merge heads back to [B, S, E]
        var merged = MergeHeads(attn);

        // Output projection + bias + activation.
        // Use the tensor/matrix multiply path to leverage optimized kernels.
        var projected = merged.Multiply(_outputWeights);

        int batch = projected.Shape[0];
        var activated = BiasActivate(projected.ToArray(), batch * seqLen, activation);
        return new Tensor<T>(activated, new[] { batch, seqLen, _embeddingDimension });
    }

    private (Tensor<T> Q, Tensor<T> K, Tensor<T> V) ComputeQkv(Tensor<T> input)
    {
        // Use the tensor/matrix multiply path to leverage optimized kernels.
        var q = input.Multiply(_queryWeights);
        var k = input.Multiply(_keyWeights);
        var v = input.Multiply(_valueWeights);
        return (q, k, v);
    }

    private Tensor<T> SplitHeads(Tensor<T> x, int headCount)
    {
        int batchSize = x.Shape[0];
        int seqLen = x.Shape[1];
        // [B, S, headCount*D] -> [B, S, headCount, D] -> [B, headCount, S, D] via vectorized reshape+transpose.
        return x.Reshape(batchSize, seqLen, headCount, _headDimension).Transpose([0, 2, 1, 3]);
    }

    /// <summary>
    /// Repeats each KV head across its query-head group so a [B, kvHeadCount, S, D] tensor becomes
    /// [B, headCount, S, D] (HF <c>repeat_kv</c>). Identity for standard multi-head attention. Uses a
    /// vectorized gather on the head axis (index h -&gt; h / group) rather than a scalar copy loop.
    /// </summary>
    private Tensor<T> RepeatKV(Tensor<T> kv)
    {
        if (_kvHeadCount == _headCount)
        {
            return kv;
        }

        int group = _headCount / _kvHeadCount;
        // Tiny 1-D index vector (length = headCount): head h reads KV head h / group.
        var idx = new int[_headCount];
        for (int h = 0; h < _headCount; h++)
        {
            idx[h] = h / group;
        }

        var indices = new Tensor<int>(idx, new[] { _headCount });
        return Engine.TensorGather(kv, indices, axis: 1); // [B, kvHeadCount, S, D] -> [B, headCount, S, D]
    }

    private Tensor<T> MergeHeads(Tensor<T> x)
    {
        int batchSize = x.Shape[0];
        int seqLen = x.Shape[2];
        // [B, headCount, S, D] -> [B, S, headCount, D] -> [B, S, E] via vectorized transpose+reshape.
        return x.Transpose([0, 2, 1, 3]).Reshape(batchSize, seqLen, _embeddingDimension);
    }

    /// <summary>
    /// Applies RoPE rotation to a projected Q or K span in-place.
    /// The span contains [headCount * headDim] floats, laid out as [head0_d0..head0_dH, head1_d0..head1_dH, ...].
    /// <paramref name="headCount"/> is the number of heads in this span — the query head count for Q, the
    /// (possibly smaller) KV head count for K under grouped-query attention.
    /// </summary>
    private void ApplyRoPEToSpan(Span<float> projected, int position, int headCount)
    {
        var frequencies = _spanRopeFrequencies;
        if (_ropeLayer == null || frequencies is null) return;

        double scale = _spanRopeScale;

        for (int h = 0; h < headCount; h++)
        {
            int offset = h * _headDimension;
            for (int d = 0; d < _headDimension / 2; d++)
            {
                double angle = position * frequencies[d];
                float cos = (float)(scale * Math.Cos(angle));
                float sin = (float)(scale * Math.Sin(angle));

                float x0 = projected[offset + 2 * d];
                float x1 = projected[offset + 2 * d + 1];
                projected[offset + 2 * d] = x0 * cos - x1 * sin;
                projected[offset + 2 * d + 1] = x0 * sin + x1 * cos;
            }
        }
    }

    // Decode projection: output[outDim] = mat[outDim, inDim] · vec[inDim]. This runs 7× per layer per token
    // (q/k/v/o + FFN) on the critical decode path, so the inner dot is vectorized with AVX2 FMA (8 lanes)
    // instead of a scalar loop — the scalar version was the dominant decode cost. net471 uses the scalar tail.
#if NET5_0_OR_GREATER
    private static void MatVecMul(ReadOnlySpan<float> vec, ReadOnlySpan<float> mat, Span<float> output, int inDim, int outDim)
    {
        int w = System.Numerics.Vector<float>.Count;
        if (inDim < w)
        {
            MatVecMulScalar(vec, mat, output, inDim, outDim);
            return;
        }
        for (int i = 0; i < outDim; i++)
        {
            var row = mat.Slice(i * inDim, inDim);
            var acc = System.Numerics.Vector<float>.Zero;
            int j = 0;
            for (; j <= inDim - w; j += w)
            {
                acc += new System.Numerics.Vector<float>(vec.Slice(j, w))
                     * new System.Numerics.Vector<float>(row.Slice(j, w));
            }
            float sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
            for (; j < inDim; j++) sum += vec[j] * row[j];
            output[i] = sum;
        }
    }
#else
    private static void MatVecMul(ReadOnlySpan<float> vec, ReadOnlySpan<float> mat, Span<float> output, int inDim, int outDim)
        => MatVecMulScalar(vec, mat, output, inDim, outDim);
#endif

    private static void MatVecMulScalar(ReadOnlySpan<float> vec, ReadOnlySpan<float> mat, Span<float> output, int inDim, int outDim)
    {
        for (int i = 0; i < outDim; i++)
        {
            float sum = 0;
            int rowOffset = i * inDim;
            for (int j = 0; j < inDim; j++)
            {
                sum += vec[j] * mat[rowOffset + j];
            }
            output[i] = sum;
        }
    }

    private static void MatVecMulInt8(ReadOnlySpan<float> vec, in Int8WeightOnlyQuantization.QuantizedWeights mat, Span<float> output)
    {
        int rows = mat.Rows;
        int cols = mat.Cols;
        var weights = mat.Weights;
        var scales = mat.Scales;

        for (int r = 0; r < rows; r++)
        {
            int baseIdx = r * cols;
            float sum = 0f;
            for (int c = 0; c < cols; c++)
            {
                sum += weights[baseIdx + c] * vec[c];
            }
            output[r] = sum * scales[r];
        }
    }

    private static float[] MatrixToFloatForKernel(Matrix<T> matrix)
    {
        int inDim = matrix.Rows;
        int outDim = matrix.Columns;
        var data = new float[outDim * inDim];
        var values = ConversionsHelper.ToDoubles<T>(matrix.AsSpan());

        // Transpose [inDim, outDim] into the kernel's [outDim, inDim] layout.
        for (int o = 0; o < outDim; o++)
        {
            int rowOffset = o * inDim;
            for (int i = 0; i < inDim; i++)
            {
                data[rowOffset + i] = (float)values[i * outDim + o];
            }
        }

        return data;
    }

    private void EnsureKernelWeightCache()
    {
        bool enableQuantization = EnableWeightOnlyQuantization && typeof(T) == typeof(float);

        bool hasDenseWeights = _cachedWQ != null && _cachedWK != null && _cachedWV != null && _cachedWO != null;
        bool hasQuantizedWeights = _cachedWQInt8.HasValue && _cachedWKInt8.HasValue && _cachedWVInt8.HasValue && _cachedWOInt8.HasValue;

        if (hasDenseWeights && (!enableQuantization || hasQuantizedWeights))
        {
            return;
        }

        float[]? localWQ = null;
        float[]? localWK = null;
        float[]? localWV = null;
        float[]? localWO = null;

        Int8WeightOnlyQuantization.QuantizedWeights? localWQInt8 = null;
        Int8WeightOnlyQuantization.QuantizedWeights? localWKInt8 = null;
        Int8WeightOnlyQuantization.QuantizedWeights? localWVInt8 = null;
        Int8WeightOnlyQuantization.QuantizedWeights? localWOInt8 = null;

        // First, determine what's missing and take a quick snapshot inside the lock.
        lock (_kernelWeightsLock)
        {
            hasDenseWeights = _cachedWQ != null && _cachedWK != null && _cachedWV != null && _cachedWO != null;
            hasQuantizedWeights = _cachedWQInt8.HasValue && _cachedWKInt8.HasValue && _cachedWVInt8.HasValue && _cachedWOInt8.HasValue;

            if (hasDenseWeights && (!enableQuantization || hasQuantizedWeights))
            {
                return;
            }

            if (_cachedWQ == null) localWQ = MatrixToFloatForKernel(_queryWeights.ToMatrix());
            if (_cachedWK == null) localWK = MatrixToFloatForKernel(_keyWeights.ToMatrix());
            if (_cachedWV == null) localWV = MatrixToFloatForKernel(_valueWeights.ToMatrix());
            if (_cachedWO == null) localWO = MatrixToFloatForKernel(_outputWeights.ToMatrix());

            if (!enableQuantization)
            {
                _cachedWQInt8 = null;
                _cachedWKInt8 = null;
                _cachedWVInt8 = null;
                _cachedWOInt8 = null;
            }
        }

        // Compute expensive quantization outside the lock to minimize contention.
        if (enableQuantization)
        {
            int projDim = _headCount * _headDimension;
            int kvProjDim = _kvHeadCount * _headDimension; // K/V project to fewer heads under GQA
            int hiddenDim = _embeddingDimension;

            var wq = _cachedWQ ?? localWQ;
            var wk = _cachedWK ?? localWK;
            var wv = _cachedWV ?? localWV;
            var wo = _cachedWO ?? localWO;

            if (wq != null && wk != null && wv != null && wo != null)
            {
                localWQInt8 = Int8WeightOnlyQuantization.QuantizePerRow(wq, projDim, hiddenDim);
                localWKInt8 = Int8WeightOnlyQuantization.QuantizePerRow(wk, kvProjDim, hiddenDim);
                localWVInt8 = Int8WeightOnlyQuantization.QuantizePerRow(wv, kvProjDim, hiddenDim);
                localWOInt8 = Int8WeightOnlyQuantization.QuantizePerRow(wo, hiddenDim, projDim);
            }
        }

        // Publish results under lock (double-checked to avoid overwriting).
        lock (_kernelWeightsLock)
        {
            _cachedWQ ??= localWQ;
            _cachedWK ??= localWK;
            _cachedWV ??= localWV;
            _cachedWO ??= localWO;

            if (enableQuantization)
            {
                _cachedWQInt8 ??= localWQInt8;
                _cachedWKInt8 ??= localWKInt8;
                _cachedWVInt8 ??= localWVInt8;
                _cachedWOInt8 ??= localWOInt8;
            }
        }
    }

    private void InvalidateKernelWeightCache()
    {
        lock (_kernelWeightsLock)
        {
            _cachedWQ = null;
            _cachedWK = null;
            _cachedWV = null;
            _cachedWO = null;
            _cachedWQInt8 = null;
            _cachedWKInt8 = null;
            _cachedWVInt8 = null;
            _cachedWOInt8 = null;
            _wqTensor = null;
            _wkTensor = null;
            _wvTensor = null;
            _woTensor = null;
        }
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _currentPosition = 0;
        _ropeLayer?.ResetState();
        _alibiLayer?.ResetState();
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        throw new NotSupportedException($"{nameof(PagedCachedMultiHeadAttention<T>)} is intended for inference-time usage only.");
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = new Dictionary<string, string>
        {
            ["HeadCount"] = _headCount.ToString(),
            ["UseCausalMask"] = _useCausalMask.ToString(),
            ["EnableWeightOnlyQuantization"] = EnableWeightOnlyQuantization.ToString(),
            ["PositionalEncoding"] = PositionalEncoding.ToString()
        };
        if (_ropeLayer is not null)
        {
            var ci = System.Globalization.CultureInfo.InvariantCulture;
            metadata["RoPETheta"] = _ropeLayer.Theta.ToString("R", ci);
            metadata["PositionalMaxSequenceLength"] = _positionalMaxSequenceLength.ToString(ci);
            if (_ropeLayer.Scaling is { } scaling) metadata[AiDotNet.NeuralNetworks.Layers.RotaryScaling.MetadataKey] = scaling.Serialize();
        }
        return metadata;
    }

    /// <summary>The Hugging Face <c>rope_scaling</c> rule on this layer's RoPE, or null.</summary>
    internal RotaryScaling? RotaryScaling => _ropeLayer?.Scaling;

    /// <summary>
    /// Rebuilds the configured RoPE with <paramref name="scaling"/> (null for plain RoPE), keeping its base frequency and
    /// table length. The paged decode rotates one position at a time with fixed frequencies, so a rule whose frequencies
    /// depend on the sequence length (LongRoPE, dynamic NTK) is not supported here.
    /// </summary>
    internal void ConfigureRotaryScaling(RotaryScaling? scaling)
    {
        var rope = _ropeLayer;
        if (PositionalEncoding != PositionalEncodingType.Rotary || rope is null)
            throw new InvalidOperationException("Rotary scaling requires rotary positional encoding to be configured first.");
        if (scaling is { IsLengthDependent: true })
            throw new NotSupportedException(
                $"{nameof(PagedCachedMultiHeadAttention<T>)} cannot apply the length-dependent '{scaling.RopeType}' rope scaling.");
        _ropeLayer = new RotaryPositionalEncodingLayer<T>(_positionalMaxSequenceLength, _headDimension, rope.Theta, scaling?.Serialize() ?? string.Empty);
        RefreshSpanRope();
    }

    RotaryScaling? IRotaryScalingHost.RotaryScaling => RotaryScaling;

    void IRotaryScalingHost.ConfigureRotaryScaling(RotaryScaling? scaling) => ConfigureRotaryScaling(scaling);

    private void RefreshSpanRope()
    {
        _spanRopeFrequencies = _ropeLayer?.InverseFrequencies(1);
        _spanRopeScale = _ropeLayer?.AttentionScaling ?? 1.0;
    }
}
