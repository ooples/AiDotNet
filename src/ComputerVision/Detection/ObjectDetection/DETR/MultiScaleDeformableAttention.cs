using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>
/// Multi-scale deformable attention (Zhu et al., "Deformable DETR", ICLR 2021, Sec. 4.1), the attention
/// DINO's encoder and decoder cross-attention are built on.
/// </summary>
/// <remarks>
/// <para>
/// Each query attends to only <c>numLevels x numPoints</c> sampled locations per head instead of every
/// token: a linear layer on the query predicts a 2-D offset per sampled point, and those offsets are added
/// to the query's reference point. A second linear layer predicts one weight per sampled point, and the
/// weights are softmax-normalized over all levels and points of a head. The output is the weighted sum of
/// the bilinearly sampled values.
/// </para>
/// <para>
/// This mirrors the reference <c>MSDeformAttn</c> module and its pure-PyTorch core
/// <c>ms_deform_attn_core_pytorch</c>: sampling locations are normalized to [0, 1], mapped to
/// <c>2 * loc - 1</c>, and sampled with bilinear, zero-padded, <c>align_corners = false</c> GridSample,
/// one call per level over <c>[batch * heads, headDim, H, W]</c>. Every step is an engine op, so the
/// gradient reaches the offsets, the attention weights, the value projection and the reference points.
/// </para>
/// <para>
/// Initialization follows <c>MSDeformAttn._reset_parameters</c>: the offset weights are zero and their
/// bias places head <c>m</c>'s points on the ray at angle <c>2 pi m / heads</c>, point <c>p</c> at
/// distance <c>p + 1</c>. The attention-weight projection is zero, so the initial weights are uniform. The
/// value and output projections are Xavier-uniform with zero bias.
/// </para>
/// </remarks>
internal sealed class MultiScaleDeformableAttention<T> : CvParameterModule<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly int _dModel;
    private readonly int _numLevels;
    private readonly int _numHeads;
    private readonly int _numPoints;
    private readonly int _headDim;

    private readonly Tensor<T> _offsetWeight;
    private readonly Tensor<T> _offsetBias;
    private readonly Tensor<T> _attentionWeight;
    private readonly Tensor<T> _attentionBias;
    private readonly Tensor<T> _valueWeight;
    private readonly Tensor<T> _valueBias;
    private readonly Tensor<T> _outputWeight;
    private readonly Tensor<T> _outputBias;

    /// <summary>Creates the attention with the reference defaults (d_model 256, 4 levels, 8 heads, 4 points).</summary>
    public MultiScaleDeformableAttention(int dModel = 256, int numLevels = 4, int numHeads = 8, int numPoints = 4)
    {
        if (dModel <= 0) throw new ArgumentOutOfRangeException(nameof(dModel), "dModel must be positive.");
        if (numLevels <= 0) throw new ArgumentOutOfRangeException(nameof(numLevels), "numLevels must be positive.");
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads), "numHeads must be positive.");
        if (numPoints <= 0) throw new ArgumentOutOfRangeException(nameof(numPoints), "numPoints must be positive.");
        if (dModel % numHeads != 0)
            throw new ArgumentException($"dModel ({dModel}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));

        _numOps = MathHelper.GetNumericOperations<T>();
        _dModel = dModel;
        _numLevels = numLevels;
        _numHeads = numHeads;
        _numPoints = numPoints;
        _headDim = dModel / numHeads;

        int offsets = numHeads * numLevels * numPoints * 2;
        int weights = numHeads * numLevels * numPoints;
        _offsetWeight = new Tensor<T>(new[] { dModel, offsets });
        _offsetBias = new Tensor<T>(new[] { offsets });
        _attentionWeight = new Tensor<T>(new[] { dModel, weights });
        _attentionBias = new Tensor<T>(new[] { weights });
        _valueWeight = new Tensor<T>(new[] { dModel, dModel });
        _valueBias = new Tensor<T>(new[] { dModel });
        _outputWeight = new Tensor<T>(new[] { dModel, dModel });
        _outputBias = new Tensor<T>(new[] { dModel });

        var offsetBiasValues = new double[_offsetBias.Length];
        for (int m = 0; m < numHeads; m++)
        {
            double theta = m * (2.0 * Math.PI / numHeads);
            double cx = Math.Cos(theta), cy = Math.Sin(theta);
            double scale = Math.Max(Math.Abs(cx), Math.Abs(cy));
            for (int l = 0; l < numLevels; l++)
            {
                for (int p = 0; p < numPoints; p++)
                {
                    int index = (((m * numLevels) + l) * numPoints + p) * 2;
                    offsetBiasValues[index] = cx / scale * (p + 1);
                    offsetBiasValues[index + 1] = cy / scale * (p + 1);
                }
            }
        }
        CvTensorOps<T>.FromDoubles(offsetBiasValues, _offsetBias.Shape.ToArray())
            .AsSpan()
            .CopyTo(_offsetBias.AsWritableSpan());

        var random = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        XavierUniform(_valueWeight, random);
        XavierUniform(_outputWeight, random);
    }

    /// <summary>Model width.</summary>
    public int DModel => _dModel;

    /// <summary>Number of feature levels sampled.</summary>
    public int NumLevels => _numLevels;

    // Test access for controlled-weight fixtures ([in, out] storage).
    internal Tensor<T> ValueWeight => _valueWeight;
    /// <summary>The sampling-offset projection's weight (<c>sampling_offsets.weight</c>).</summary>
    internal Tensor<T> OffsetWeight => _offsetWeight;
    /// <summary>The sampling-offset projection's bias (<c>sampling_offsets.bias</c>).</summary>
    internal Tensor<T> OffsetBias => _offsetBias;
    internal Tensor<T> AttentionWeight => _attentionWeight;
    internal Tensor<T> AttentionBias => _attentionBias;
    internal Tensor<T> OutputWeight => _outputWeight;
    internal Tensor<T> OutputBias => _outputBias;

    /// <summary>
    /// Runs the attention.
    /// </summary>
    /// <param name="query">Queries, <c>[batch, queries, dModel]</c>, with their positional embedding already added.</param>
    /// <param name="referencePoints">
    /// Reference points per query and level, normalized to [0, 1]: <c>[batch, queries, levels, 2]</c> as
    /// (x, y), or <c>[batch, queries, levels, 4]</c> as boxes (cx, cy, w, h). For boxes, offsets are scaled
    /// by half the box size divided by the number of points.
    /// </param>
    /// <param name="value">Flattened multi-scale features, <c>[batch, tokens, dModel]</c>.</param>
    /// <param name="spatialShapes">(height, width) of each level, in the order the tokens are flattened.</param>
    /// <param name="levelStarts">First token index of each level.</param>
    /// <returns><c>[batch, queries, dModel]</c>.</returns>
    public Tensor<T> Forward(Tensor<T> query, Tensor<T> referencePoints, Tensor<T> value, int[][] spatialShapes, int[] levelStarts)
    {
        if (query is null) throw new ArgumentNullException(nameof(query));
        if (referencePoints is null) throw new ArgumentNullException(nameof(referencePoints));
        if (value is null) throw new ArgumentNullException(nameof(value));
        if (spatialShapes is null) throw new ArgumentNullException(nameof(spatialShapes));
        if (levelStarts is null) throw new ArgumentNullException(nameof(levelStarts));
        if (query.Rank != 3 || query.Shape[2] != _dModel)
            throw new ArgumentException($"query must be [batch, queries, {_dModel}].", nameof(query));
        if (value.Rank != 3 || value.Shape[2] != _dModel || value.Shape[0] != query.Shape[0])
            throw new ArgumentException($"value must be [batch, tokens, {_dModel}] with the query's batch.", nameof(value));
        if (spatialShapes.Length != _numLevels || levelStarts.Length != _numLevels)
            throw new ArgumentException($"Expected {_numLevels} levels of spatial shapes and starts.", nameof(spatialShapes));
        int batch = query.Shape[0], numQueries = query.Shape[1], tokens = value.Shape[1];
        int refDim = referencePoints.Rank == 4 ? referencePoints.Shape[3] : -1;
        if (referencePoints.Rank != 4 || referencePoints.Shape[0] != batch || referencePoints.Shape[1] != numQueries
            || referencePoints.Shape[2] != _numLevels || (refDim != 2 && refDim != 4))
            throw new ArgumentException($"referencePoints must be [batch, queries, {_numLevels}, 2 or 4].", nameof(referencePoints));
        int expectedTokens = 0;
        for (int l = 0; l < _numLevels; l++)
        {
            if (levelStarts[l] != expectedTokens)
                throw new ArgumentException($"Level {l} starts at {levelStarts[l]}; the flattened layout puts it at {expectedTokens}.", nameof(levelStarts));
            expectedTokens += spatialShapes[l][0] * spatialShapes[l][1];
        }
        if (expectedTokens != tokens)
            throw new ArgumentException($"The spatial shapes cover {expectedTokens} tokens; value has {tokens}.", nameof(value));

        var engine = AiDotNetEngine.Current;
        int heads = _numHeads, levels = _numLevels, points = _numPoints, headDim = _headDim;

        // value: [N, S, D] -> [N, S, M, Dh]
        var projectedValue = engine.Reshape(Linear(value, _valueWeight, _valueBias), new[] { batch, tokens, heads, headDim });

        // offsets: [N, Lq, M, L, P, 2]; logits: [N, Lq, M, L*P]
        var offsets = engine.Reshape(Linear(query, _offsetWeight, _offsetBias), new[] { batch, numQueries, heads, levels, points, 2 });
        var logits = engine.Reshape(Linear(query, _attentionWeight, _attentionBias), new[] { batch, numQueries, heads, levels * points });

        if (CanUseDirectCpu(engine, projectedValue, offsets, logits, referencePoints))
        {
#if NET5_0_OR_GREATER
            var directOut = SampleAndAggregateDirectCpu(
                projectedValue, offsets, logits, referencePoints,
                batch, numQueries, tokens, heads, levels, points, headDim, refDim,
                spatialShapes, levelStarts);
            return Linear(directOut, _outputWeight, _outputBias);
#endif
        }

        var attention = engine.Reshape(engine.Softmax(logits, 3), new[] { batch, numQueries, heads, levels, points });

        var locationShape = new[] { batch, numQueries, heads, levels, points, 2 };
        Tensor<T> locations;
        if (refDim == 2)
        {
            // offset / (W, H) of its level
            var normValues = new double[levels * 2];
            for (int l = 0; l < levels; l++)
            {
                normValues[(l * 2) + 0] = 1.0 / spatialShapes[l][1];
                normValues[(l * 2) + 1] = 1.0 / spatialShapes[l][0];
            }
            var normalizer = CvTensorOps<T>.FromDoubles(normValues, new[] { 1, 1, 1, levels, 1, 2 });

            var reference = engine.TensorBroadcastTo(
                engine.Reshape(referencePoints, new[] { batch, numQueries, 1, levels, 1, 2 }), locationShape);
            locations = engine.TensorAdd(reference, engine.TensorMultiply(offsets, engine.TensorBroadcastTo(normalizer, locationShape)));
        }
        else
        {
            // reference_xy + offset / P * reference_wh * 0.5
            var centers = engine.TensorSlice(referencePoints, new[] { 0, 0, 0, 0 }, new[] { batch, numQueries, levels, 2 });
            var sizes = engine.TensorSlice(referencePoints, new[] { 0, 0, 0, 2 }, new[] { batch, numQueries, levels, 2 });
            var center = engine.TensorBroadcastTo(engine.Reshape(centers, new[] { batch, numQueries, 1, levels, 1, 2 }), locationShape);
            var size = engine.TensorBroadcastTo(engine.Reshape(sizes, new[] { batch, numQueries, 1, levels, 1, 2 }), locationShape);
            locations = engine.TensorAdd(center,
                engine.TensorMultiply(offsets, engine.TensorMultiplyScalar(size, _numOps.FromDouble(0.5 / points))));
        }

        // [0, 1] -> GridSample's [-1, 1] (align_corners = false)
        var grids = engine.TensorAddScalar(engine.TensorMultiplyScalar(locations, _numOps.FromDouble(2.0)), _numOps.FromDouble(-1.0));

        var sampledLevels = new Tensor<T>[levels];
        for (int l = 0; l < levels; l++)
        {
            int h = spatialShapes[l][0], w = spatialShapes[l][1];
            // [N, H*W, M, Dh] -> [N, M, Dh, H*W] -> [N*M, Dh, H, W]
            var levelValue = engine.TensorSlice(projectedValue, new[] { 0, levelStarts[l], 0, 0 }, new[] { batch, h * w, heads, headDim });
            levelValue = engine.Reshape(engine.TensorPermute(levelValue, new[] { 0, 2, 3, 1 }), new[] { batch * heads, headDim, h, w });

            // [N, Lq, M, 1, P, 2] -> [N, M, Lq, P, 2] -> [N*M, Lq, P, 2]
            var levelGrid = engine.TensorSlice(grids, new[] { 0, 0, 0, l, 0, 0 }, new[] { batch, numQueries, heads, 1, points, 2 });
            levelGrid = engine.Reshape(
                engine.TensorPermute(engine.Reshape(levelGrid, new[] { batch, numQueries, heads, points, 2 }), new[] { 0, 2, 1, 3, 4 }),
                new[] { batch * heads, numQueries, points, 2 });

            sampledLevels[l] = engine.GridSample(levelValue, levelGrid); // [N*M, Dh, Lq, P]
        }

        // [N*M, Dh, Lq, L, P] -> [N*M, Dh, Lq, L*P]
        var sampled = engine.Reshape(engine.TensorStack(sampledLevels, 3), new[] { batch * heads, headDim, numQueries, levels * points });
        // weights: [N, Lq, M, L, P] -> [N, M, Lq, L, P] -> [N*M, 1, Lq, L*P]
        var weights = engine.Reshape(engine.TensorPermute(attention, new[] { 0, 2, 1, 3, 4 }), new[] { batch * heads, 1, numQueries, levels * points });
        var weighted = engine.TensorMultiply(sampled, engine.TensorBroadcastTo(weights, sampled._shape));
        var summed = engine.ReduceSum(weighted, new[] { 3 }, keepDims: false); // [N*M, Dh, Lq]

        // [N, M*Dh, Lq] -> [N, Lq, M*Dh]
        var output = engine.TensorPermute(engine.Reshape(summed, new[] { batch, heads * headDim, numQueries }), new[] { 0, 2, 1 });
        return Linear(output, _outputWeight, _outputBias);
    }

    /// <summary>Writes the configuration and parameters.</summary>
    public void WriteParameters(BinaryWriter writer)
    {
        if (writer is null) throw new ArgumentNullException(nameof(writer));
        writer.Write(_dModel);
        writer.Write(_numLevels);
        writer.Write(_numHeads);
        writer.Write(_numPoints);
        foreach (var tensor in OwnParameterTensors())
            CvTensorOps<T>.WriteTensorDoubles(writer, tensor);
    }

    /// <summary>Reads parameters written by <see cref="WriteParameters"/>, rejecting another configuration.</summary>
    public void ReadParameters(BinaryReader reader)
    {
        if (reader is null) throw new ArgumentNullException(nameof(reader));
        int dModel = reader.ReadInt32(), levels = reader.ReadInt32(), heads = reader.ReadInt32(), points = reader.ReadInt32();
        if (dModel != _dModel || levels != _numLevels || heads != _numHeads || points != _numPoints)
            throw new InvalidOperationException(
                $"MultiScaleDeformableAttention configuration mismatch: expected d={_dModel}, levels={_numLevels}, heads={_numHeads}, " +
                $"points={_numPoints}; read d={dModel}, levels={levels}, heads={heads}, points={points}.");
        foreach (var tensor in OwnParameterTensors())
            CvTensorOps<T>.ReadTensorDoubles(reader, tensor);
    }

    /// <inheritdoc/>
    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => Array.Empty<IParameterSource<T>?>();

    /// <inheritdoc/>
    protected override IEnumerable<Tensor<T>> OwnParameterTensors()
    {
        yield return _offsetWeight;
        yield return _offsetBias;
        yield return _attentionWeight;
        yield return _attentionBias;
        yield return _valueWeight;
        yield return _valueBias;
        yield return _outputWeight;
        yield return _outputBias;
    }

    private static Tensor<T> Linear(Tensor<T> input, Tensor<T> weight, Tensor<T> bias)
    {
        var engine = AiDotNetEngine.Current;
        int inFeatures = weight.Shape[0], outFeatures = weight.Shape[1];
        int rows = input.Length / inFeatures;
        var outShape = (int[])input._shape.Clone();
        outShape[outShape.Length - 1] = outFeatures;
        var product = engine.TensorMatMul(engine.Reshape(input, new[] { rows, inFeatures }), weight);
#if NET5_0_OR_GREATER
        if (CanUseDirectCpu(engine, product, bias))
        {
            AddBiasInPlaceDirectCpu(product.AsWritableSpan(), bias.AsSpan(), rows, outFeatures);
            return engine.Reshape(product, outShape);
        }
#endif
        var biased = engine.TensorAdd(product, engine.TensorBroadcastTo(engine.Reshape(bias, new[] { 1, outFeatures }), new[] { rows, outFeatures }));
        return engine.Reshape(biased, outShape);
    }

    private static bool CanUseDirectCpu(IEngine engine, Tensor<T> a, Tensor<T> b)
#if NET5_0_OR_GREATER
        => engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            && a is not SparseTensor<T> && a.IsContiguous && !a.HasPendingGpuData
            && b is not SparseTensor<T> && b.IsContiguous && !b.HasPendingGpuData;
#else
        => false;
#endif

    private static bool CanUseDirectCpu(IEngine engine, Tensor<T> a, Tensor<T> b, Tensor<T> c, Tensor<T> d)
        => CanUseDirectCpu(engine, a, b) && CanUseDirectCpu(engine, c, d);

#if NET5_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ReadOnlySpan<float> AsFloatReadOnlySpan(ReadOnlySpan<T> span)
        => MemoryMarshal.CreateReadOnlySpan(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span)), span.Length);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Span<float> AsFloatSpan(Span<T> span)
        => MemoryMarshal.CreateSpan(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span)), span.Length);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ReadOnlySpan<double> AsDoubleReadOnlySpan(ReadOnlySpan<T> span)
        => MemoryMarshal.CreateReadOnlySpan(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span)), span.Length);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Span<double> AsDoubleSpan(Span<T> span)
        => MemoryMarshal.CreateSpan(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span)), span.Length);

    [AiDotNet.Attributes.ScalarKernel("Fused direct-CPU SIMD bias-add kernel over contiguous spans")]
    internal static void AddBiasInPlaceDirectCpu(Span<T> dst, ReadOnlySpan<T> bias, int rows, int cols)
    {
        if (rows == 0 || cols == 0) return;
        if (typeof(T) == typeof(float))
        {
            var dstF = AsFloatSpan(dst);
            var biasF = AsFloatReadOnlySpan(bias);
            int vecLen = System.Numerics.Vector<float>.Count;
            for (int r = 0; r < rows; r++)
            {
                var row = dstF.Slice(r * cols, cols);
                int c = 0;
                for (; c <= cols - vecLen; c += vecLen)
                {
                    (new System.Numerics.Vector<float>(row.Slice(c)) + new System.Numerics.Vector<float>(biasF.Slice(c))).CopyTo(row.Slice(c));
                }
                for (; c < cols; c++) row[c] += biasF[c];
            }
        }
        else
        {
            var dstD = AsDoubleSpan(dst);
            var biasD = AsDoubleReadOnlySpan(bias);
            int vecLen = System.Numerics.Vector<double>.Count;
            for (int r = 0; r < rows; r++)
            {
                var row = dstD.Slice(r * cols, cols);
                int c = 0;
                for (; c <= cols - vecLen; c += vecLen)
                {
                    (new System.Numerics.Vector<double>(row.Slice(c)) + new System.Numerics.Vector<double>(biasD.Slice(c))).CopyTo(row.Slice(c));
                }
                for (; c < cols; c++) row[c] += biasD[c];
            }
        }
    }

    private static Tensor<T> SampleAndAggregateDirectCpu(
        Tensor<T> projectedValue,
        Tensor<T> offsets,
        Tensor<T> logits,
        Tensor<T> referencePoints,
        int batch,
        int numQueries,
        int tokens,
        int heads,
        int levels,
        int points,
        int headDim,
        int refDim,
        int[][] spatialShapes,
        int[] levelStarts)
    {
        int dModel = heads * headDim;
        var output = new Tensor<T>(new[] { batch, numQueries, dModel });
        if (batch == 0 || numQueries == 0 || dModel == 0) return output;

        var levelH = new int[levels];
        var levelW = new int[levels];
        for (int l = 0; l < levels; l++)
        {
            levelH[l] = spatialShapes[l][0];
            levelW[l] = spatialShapes[l][1];
        }

        if (typeof(T) == typeof(float))
        {
            SampleAndAggregateFloat(
                projectedValue, offsets, logits, referencePoints, output,
                batch, numQueries, tokens, heads, levels, points, headDim, refDim,
                levelH, levelW, levelStarts);
        }
        else
        {
            SampleAndAggregateDouble(
                projectedValue, offsets, logits, referencePoints, output,
                batch, numQueries, tokens, heads, levels, points, headDim, refDim,
                levelH, levelW, levelStarts);
        }

        return output;
    }

    [AiDotNet.Attributes.ScalarKernel("Fused direct-CPU SIMD deformable attention sampling and aggregation over contiguous spans")]
    private static void SampleAndAggregateFloat(
        Tensor<T> projectedValue,
        Tensor<T> offsets,
        Tensor<T> logits,
        Tensor<T> referencePoints,
        Tensor<T> output,
        int batch,
        int numQueries,
        int tokens,
        int heads,
        int levels,
        int points,
        int headDim,
        int refDim,
        int[] levelH,
        int[] levelW,
        int[] levelStarts)
    {
        int dModel = heads * headDim;
        int lp = levels * points;
        int totalQueries = batch * numQueries;
        float boxScale = 0.5f / points;

        var invH = new float[levels];
        var invW = new float[levels];
        for (int l = 0; l < levels; l++)
        {
            invH[l] = 1.0f / levelH[l];
            invW[l] = 1.0f / levelW[l];
        }

        void ProcessQuery(int nq)
        {
            var valSpan = AsFloatReadOnlySpan(projectedValue.AsSpan());
            var offSpan = AsFloatReadOnlySpan(offsets.AsSpan());
            var logSpan = AsFloatReadOnlySpan(logits.AsSpan());
            var refSpan = AsFloatReadOnlySpan(referencePoints.AsSpan());
            var outSpan = AsFloatSpan(output.AsWritableSpan());

            int n = nq / numQueries;
            int valBatchBase = n * tokens * dModel;
            int refBase = nq * levels * refDim;
            int outQueryBase = nq * dModel;
            int logQueryBase = nq * heads * lp;
            int offQueryBase = logQueryBase * 2;

            Span<float> attn = lp <= StackAttentionLimit ? stackalloc float[lp] : new float[lp];
            int vecLen = System.Numerics.Vector<float>.Count;

            for (int m = 0; m < heads; m++)
            {
                int logBase = logQueryBase + m * lp;
                float maxVal = float.NegativeInfinity;
                for (int i = 0; i < lp; i++)
                {
                    float v = logSpan[logBase + i];
                    if (v > maxVal) maxVal = v;
                }
                float sumExp = 0f;
                for (int i = 0; i < lp; i++)
                {
                    float e = (float)Math.Exp(logSpan[logBase + i] - maxVal);
                    attn[i] = e;
                    sumExp += e;
                }
                float invSum = 1.0f / sumExp;
                for (int i = 0; i < lp; i++) attn[i] *= invSum;

                int headOffset = m * headDim;
                var outHead = outSpan.Slice(outQueryBase + headOffset, headDim);
                int offHeadBase = offQueryBase + m * lp * 2;

                for (int l = 0; l < levels; l++)
                {
                    int h = levelH[l];
                    int w = levelW[l];
                    int lStart = levelStarts[l];
                    int refIdx = refBase + l * refDim;
                    float rx = refSpan[refIdx];
                    float ry = refSpan[refIdx + 1];
                    float scaleX = refDim == 2 ? invW[l] : refSpan[refIdx + 2] * boxScale;
                    float scaleY = refDim == 2 ? invH[l] : refSpan[refIdx + 3] * boxScale;
                    int lpBase = l * points;

                    for (int p = 0; p < points; p++)
                    {
                        float wAttn = attn[lpBase + p];
                        if (wAttn == 0f) continue;

                        int offIdx = offHeadBase + (lpBase + p) * 2;
                        float locX = rx + offSpan[offIdx] * scaleX;
                        float locY = ry + offSpan[offIdx + 1] * scaleY;

                        float ix = locX * w - 0.5f;
                        float iy = locY * h - 0.5f;
                        int ix0 = (int)Math.Floor(ix);
                        int iy0 = (int)Math.Floor(iy);
                        int ix1 = ix0 + 1;
                        int iy1 = iy0 + 1;

                        float dx = ix - ix0;
                        float dy = iy - iy0;
                        float omx = 1.0f - dx;
                        float omy = 1.0f - dy;

                        bool y0Ok = (uint)iy0 < (uint)h;
                        bool y1Ok = (uint)iy1 < (uint)h;
                        bool x0Ok = (uint)ix0 < (uint)w;
                        bool x1Ok = (uint)ix1 < (uint)w;

                        if (y0Ok && y1Ok && x0Ok && x1Ok)
                        {
                            float c00 = wAttn * omx * omy;
                            float c01 = wAttn * dx * omy;
                            float c10 = wAttn * omx * dy;
                            float c11 = wAttn * dx * dy;

                            int row0 = valBatchBase + (lStart + iy0 * w + ix0) * dModel + headOffset;
                            int row1 = valBatchBase + (lStart + iy1 * w + ix0) * dModel + headOffset;
                            var v00 = valSpan.Slice(row0, headDim);
                            var v01 = valSpan.Slice(row0 + dModel, headDim);
                            var v10 = valSpan.Slice(row1, headDim);
                            var v11 = valSpan.Slice(row1 + dModel, headDim);

                            int d = 0;
                            if (headDim >= vecLen)
                            {
                                var vc00 = new System.Numerics.Vector<float>(c00);
                                var vc01 = new System.Numerics.Vector<float>(c01);
                                var vc10 = new System.Numerics.Vector<float>(c10);
                                var vc11 = new System.Numerics.Vector<float>(c11);
                                for (; d <= headDim - vecLen; d += vecLen)
                                {
                                    var acc = new System.Numerics.Vector<float>(outHead.Slice(d))
                                        + vc00 * new System.Numerics.Vector<float>(v00.Slice(d))
                                        + vc01 * new System.Numerics.Vector<float>(v01.Slice(d))
                                        + vc10 * new System.Numerics.Vector<float>(v10.Slice(d))
                                        + vc11 * new System.Numerics.Vector<float>(v11.Slice(d));
                                    acc.CopyTo(outHead.Slice(d));
                                }
                            }
                            for (; d < headDim; d++)
                                outHead[d] += c00 * v00[d] + c01 * v01[d] + c10 * v10[d] + c11 * v11[d];
                        }
                        else
                        {
                            if (y0Ok)
                            {
                                int yBase = lStart + iy0 * w;
                                if (x0Ok) AccumulateScaledFloat(outHead, valSpan.Slice(valBatchBase + (yBase + ix0) * dModel + headOffset, headDim), wAttn * omx * omy);
                                if (x1Ok) AccumulateScaledFloat(outHead, valSpan.Slice(valBatchBase + (yBase + ix1) * dModel + headOffset, headDim), wAttn * dx * omy);
                            }
                            if (y1Ok)
                            {
                                int yBase = lStart + iy1 * w;
                                if (x0Ok) AccumulateScaledFloat(outHead, valSpan.Slice(valBatchBase + (yBase + ix0) * dModel + headOffset, headDim), wAttn * omx * dy);
                                if (x1Ok) AccumulateScaledFloat(outHead, valSpan.Slice(valBatchBase + (yBase + ix1) * dModel + headOffset, headDim), wAttn * dx * dy);
                            }
                        }
                    }
                }
            }
        }

        if (totalQueries >= ParallelQueryThreshold)
            Parallel.For(0, totalQueries, ProcessQuery);
        else
            for (int nq = 0; nq < totalQueries; nq++) ProcessQuery(nq);
    }

    private const int StackAttentionLimit = 64;
    private const int ParallelQueryThreshold = 64;

    [AiDotNet.Attributes.ScalarKernel("Fused direct-CPU SIMD scaled accumulation over contiguous spans")]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateScaledFloat(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int d = 0;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (dst.Length >= vecLen)
        {
            var vs = new System.Numerics.Vector<float>(scale);
            for (; d <= dst.Length - vecLen; d += vecLen)
                (new System.Numerics.Vector<float>(dst.Slice(d)) + vs * new System.Numerics.Vector<float>(src.Slice(d))).CopyTo(dst.Slice(d));
        }
        for (; d < dst.Length; d++) dst[d] += scale * src[d];
    }

    [AiDotNet.Attributes.ScalarKernel("Fused direct-CPU SIMD deformable attention sampling and aggregation over contiguous spans")]
    private static void SampleAndAggregateDouble(
        Tensor<T> projectedValue,
        Tensor<T> offsets,
        Tensor<T> logits,
        Tensor<T> referencePoints,
        Tensor<T> output,
        int batch,
        int numQueries,
        int tokens,
        int heads,
        int levels,
        int points,
        int headDim,
        int refDim,
        int[] levelH,
        int[] levelW,
        int[] levelStarts)
    {
        int dModel = heads * headDim;
        int lp = levels * points;
        int totalQueries = batch * numQueries;
        double boxScale = 0.5 / points;

        var invH = new double[levels];
        var invW = new double[levels];
        for (int l = 0; l < levels; l++)
        {
            invH[l] = 1.0 / levelH[l];
            invW[l] = 1.0 / levelW[l];
        }

        void ProcessQuery(int nq)
        {
            var valSpan = AsDoubleReadOnlySpan(projectedValue.AsSpan());
            var offSpan = AsDoubleReadOnlySpan(offsets.AsSpan());
            var logSpan = AsDoubleReadOnlySpan(logits.AsSpan());
            var refSpan = AsDoubleReadOnlySpan(referencePoints.AsSpan());
            var outSpan = AsDoubleSpan(output.AsWritableSpan());

            int n = nq / numQueries;
            int valBatchBase = n * tokens * dModel;
            int refBase = nq * levels * refDim;
            int outQueryBase = nq * dModel;
            int logQueryBase = nq * heads * lp;
            int offQueryBase = logQueryBase * 2;

            Span<double> attn = lp <= StackAttentionLimit ? stackalloc double[lp] : new double[lp];
            int vecLen = System.Numerics.Vector<double>.Count;

            for (int m = 0; m < heads; m++)
            {
                int logBase = logQueryBase + m * lp;
                double maxVal = double.NegativeInfinity;
                for (int i = 0; i < lp; i++)
                {
                    double v = logSpan[logBase + i];
                    if (v > maxVal) maxVal = v;
                }
                double sumExp = 0.0;
                for (int i = 0; i < lp; i++)
                {
                    double e = Math.Exp(logSpan[logBase + i] - maxVal);
                    attn[i] = e;
                    sumExp += e;
                }
                double invSum = 1.0 / sumExp;
                for (int i = 0; i < lp; i++) attn[i] *= invSum;

                int headOffset = m * headDim;
                var outHead = outSpan.Slice(outQueryBase + headOffset, headDim);
                int offHeadBase = offQueryBase + m * lp * 2;

                for (int l = 0; l < levels; l++)
                {
                    int h = levelH[l];
                    int w = levelW[l];
                    int lStart = levelStarts[l];
                    int refIdx = refBase + l * refDim;
                    double rx = refSpan[refIdx];
                    double ry = refSpan[refIdx + 1];
                    double scaleX = refDim == 2 ? invW[l] : refSpan[refIdx + 2] * boxScale;
                    double scaleY = refDim == 2 ? invH[l] : refSpan[refIdx + 3] * boxScale;
                    int lpBase = l * points;

                    for (int p = 0; p < points; p++)
                    {
                        double wAttn = attn[lpBase + p];
                        if (wAttn == 0.0) continue;

                        int offIdx = offHeadBase + (lpBase + p) * 2;
                        double locX = rx + offSpan[offIdx] * scaleX;
                        double locY = ry + offSpan[offIdx + 1] * scaleY;

                        double ix = locX * w - 0.5;
                        double iy = locY * h - 0.5;
                        int ix0 = (int)Math.Floor(ix);
                        int iy0 = (int)Math.Floor(iy);
                        int ix1 = ix0 + 1;
                        int iy1 = iy0 + 1;

                        double dx = ix - ix0;
                        double dy = iy - iy0;
                        double omx = 1.0 - dx;
                        double omy = 1.0 - dy;

                        bool y0Ok = (uint)iy0 < (uint)h;
                        bool y1Ok = (uint)iy1 < (uint)h;
                        bool x0Ok = (uint)ix0 < (uint)w;
                        bool x1Ok = (uint)ix1 < (uint)w;

                        if (y0Ok && y1Ok && x0Ok && x1Ok)
                        {
                            double c00 = wAttn * omx * omy;
                            double c01 = wAttn * dx * omy;
                            double c10 = wAttn * omx * dy;
                            double c11 = wAttn * dx * dy;

                            int row0 = valBatchBase + (lStart + iy0 * w + ix0) * dModel + headOffset;
                            int row1 = valBatchBase + (lStart + iy1 * w + ix0) * dModel + headOffset;
                            var v00 = valSpan.Slice(row0, headDim);
                            var v01 = valSpan.Slice(row0 + dModel, headDim);
                            var v10 = valSpan.Slice(row1, headDim);
                            var v11 = valSpan.Slice(row1 + dModel, headDim);

                            int d = 0;
                            if (headDim >= vecLen)
                            {
                                var vc00 = new System.Numerics.Vector<double>(c00);
                                var vc01 = new System.Numerics.Vector<double>(c01);
                                var vc10 = new System.Numerics.Vector<double>(c10);
                                var vc11 = new System.Numerics.Vector<double>(c11);
                                for (; d <= headDim - vecLen; d += vecLen)
                                {
                                    var acc = new System.Numerics.Vector<double>(outHead.Slice(d))
                                        + vc00 * new System.Numerics.Vector<double>(v00.Slice(d))
                                        + vc01 * new System.Numerics.Vector<double>(v01.Slice(d))
                                        + vc10 * new System.Numerics.Vector<double>(v10.Slice(d))
                                        + vc11 * new System.Numerics.Vector<double>(v11.Slice(d));
                                    acc.CopyTo(outHead.Slice(d));
                                }
                            }
                            for (; d < headDim; d++)
                                outHead[d] += c00 * v00[d] + c01 * v01[d] + c10 * v10[d] + c11 * v11[d];
                        }
                        else
                        {
                            if (y0Ok)
                            {
                                int yBase = lStart + iy0 * w;
                                if (x0Ok) AccumulateScaledDouble(outHead, valSpan.Slice(valBatchBase + (yBase + ix0) * dModel + headOffset, headDim), wAttn * omx * omy);
                                if (x1Ok) AccumulateScaledDouble(outHead, valSpan.Slice(valBatchBase + (yBase + ix1) * dModel + headOffset, headDim), wAttn * dx * omy);
                            }
                            if (y1Ok)
                            {
                                int yBase = lStart + iy1 * w;
                                if (x0Ok) AccumulateScaledDouble(outHead, valSpan.Slice(valBatchBase + (yBase + ix0) * dModel + headOffset, headDim), wAttn * omx * dy);
                                if (x1Ok) AccumulateScaledDouble(outHead, valSpan.Slice(valBatchBase + (yBase + ix1) * dModel + headOffset, headDim), wAttn * dx * dy);
                            }
                        }
                    }
                }
            }
        }

        if (totalQueries >= ParallelQueryThreshold)
            Parallel.For(0, totalQueries, ProcessQuery);
        else
            for (int nq = 0; nq < totalQueries; nq++) ProcessQuery(nq);
    }

    [AiDotNet.Attributes.ScalarKernel("Fused direct-CPU SIMD scaled accumulation over contiguous spans")]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateScaledDouble(Span<double> dst, ReadOnlySpan<double> src, double scale)
    {
        int d = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (dst.Length >= vecLen)
        {
            var vs = new System.Numerics.Vector<double>(scale);
            for (; d <= dst.Length - vecLen; d += vecLen)
                (new System.Numerics.Vector<double>(dst.Slice(d)) + vs * new System.Numerics.Vector<double>(src.Slice(d))).CopyTo(dst.Slice(d));
        }
        for (; d < dst.Length; d++) dst[d] += scale * src[d];
    }
#endif

    private void XavierUniform(Tensor<T> weight, Random random)
    {
        double bound = Math.Sqrt(6.0 / (weight.Shape[0] + weight.Shape[1]));
        CvTensorOps<T>.FillUniform(weight, random, bound);
    }
}
