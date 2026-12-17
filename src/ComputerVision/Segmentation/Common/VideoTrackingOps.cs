using AiDotNet.Helpers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Mask resampling and per-object statistics shared by the memory-based video segmentation models (DEVA, UniVS, XMem),
/// built from whole-tensor engine operations.
/// </summary>
internal static class VideoTrackingOps
{
    /// <summary>Minimum foreground pixels for an object to count as visible.</summary>
    internal const int MinVisibleArea = 4;

    /// <summary>Resamples per-object maps <c>[O, H, W]</c> to <c>[O, height, width]</c>.</summary>
    internal static Tensor<T> Resize<T>(Tensor<T> maps, int height, int width, InterpolateMode mode)
    {
        if (maps.Shape[1] == height && maps.Shape[2] == width) return maps;
        var engine = AiDotNetEngine.Current;
        int o = maps.Shape[0];
        var resized = engine.Interpolate(engine.Reshape(maps, new[] { 1, o, maps.Shape[1], maps.Shape[2] }),
            new[] { height, width }, mode, false);
        return engine.Reshape(resized, new[] { o, height, width });
    }

    /// <summary>
    /// Normalizes object masks to <c>[O, H, W]</c>: a single <c>[H, W]</c> mask becomes one object.
    /// </summary>
    internal static Tensor<T> AsObjectMasks<T>(Tensor<T> masks, string paramName)
    {
        if (masks is null) throw new ArgumentNullException(paramName);
        if (masks.Rank == 2) return AiDotNetEngine.Current.Reshape(masks, new[] { 1, masks.Shape[0], masks.Shape[1] });
        if (masks.Rank != 3) throw new ArgumentException("Object masks must be [O, H, W] or [H, W].", paramName);
        return masks;
    }

    /// <summary>
    /// Per-object confidence (mean probability over the pixels at or above 0.5, 0 when there are none) and
    /// visibility (at least <see cref="MinVisibleArea"/> such pixels) of probabilities <c>[O, H, W]</c>.
    /// </summary>
    internal static (double[] Confidences, bool[] Visible) Statistics<T>(Tensor<T> probabilities)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int o = probabilities.Shape[0];
        if (o == 0) return (Array.Empty<double>(), Array.Empty<bool>());
        int hw = probabilities.Length / o;
        var flat = engine.Reshape(probabilities, new[] { o, hw });
        var foreground = engine.TensorGreaterEqual(flat, Tensor<T>.CreateDefault(new[] { o, hw }, ops.FromDouble(0.5)));
        // Areas in int (a 0/1 sum in Half stops at 2048); the mean divides before it sums, so it cannot overflow.
        var area = engine.ReduceSum(foreground.Cast<int>(), new[] { 1 }, false);
        var confidence = MaskClassificationOps.MeanOverMask(flat, foreground, area);
        int[] areas = area.ToArray();
        var visible = new bool[o];
        for (int i = 0; i < o; i++) visible[i] = areas[i] >= MinVisibleArea;
        return (confidence.Cast<double>().ToArray(), visible);
    }

    /// <summary>
    /// XMem memory reading: the affinity of memory pixel <c>i</c> to query pixel <c>j</c> is the negative squared
    /// L2 distance of their keys, <c>(2 k_i . q_j - |k_i|^2) / sqrt(Ck)</c> (the <c>|q_j|^2</c> term cancels in the
    /// softmax); each query pixel reads a softmax over its <paramref name="topK"/> highest affinities,
    /// exactly that many even when affinities tie.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Everything stays in <typeparamref name="T"/> on the tape, so training reaches the query key through the memory
    /// affinities (a type cast copies into a new tensor with no gradient edge). Keys and query are scaled by
    /// <c>Ck^(-1/4)</c> before the products - the same affinity, <c>(2 k'.q' - |k'|^2)</c> with <c>k' = k Ck^(-1/4)</c> -
    /// which keeps the intermediate products of a low-precision <typeparamref name="T"/> such as Half
    /// <c>sqrt(Ck)</c> times smaller.
    /// </para>
    /// <para>
    /// Query pixels are read in blocks of at most <see cref="AffinityBlockElements"/> / M columns. Each query pixel's
    /// top-k and softmax depend only on its own affinity column, so the result is identical to one full
    /// <c>[M, HW]</c> affinity matrix, which at 480x854 with a 100-frame bank would have been 262 million entries
    /// (and past the tensor length limit at 1080p).
    /// </para>
    /// </remarks>
    /// <param name="memoryKeys">Memory keys <c>[Ck, M]</c>: one column per memory pixel, over every stored frame.</param>
    /// <param name="memoryValues">Memory values <c>[Cv, M]</c>, aligned with the key columns.</param>
    /// <param name="queryKey">Query key <c>[Ck, HW]</c>: one column per query pixel.</param>
    /// <param name="topK">How many memory pixels each query pixel reads (clamped to M).</param>
    /// <returns>The readout <c>[Cv, HW]</c>.</returns>
    internal static Tensor<T> ReadMemory<T>(Tensor<T> memoryKeys, Tensor<T> memoryValues, Tensor<T> queryKey, int topK)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int ck = memoryKeys.Shape[0], m = memoryKeys.Shape[1], hw = queryKey.Shape[1], o = memoryValues.Shape[0];
        var scale = ops.FromDouble(Math.Pow(ck, -0.25));
        var keys = engine.TensorMultiplyScalar(memoryKeys, scale);                                          // [Ck, M]
        var keysByPixel = engine.TensorTranspose(keys);                                                     // [M, Ck]
        var keyNorm = engine.Reshape(engine.ReduceSum(engine.TensorSquare(keys), new[] { 0 }, false), new[] { m, 1 });
        var valuesByPixel = engine.TensorTranspose(memoryValues);                                           // [M, O]
        var two = ops.FromDouble(2.0);
        // Exactly the k selected memory pixels: thresholding at the kth value would keep every pixel tied with it.
        int k = Math.Min(topK, m);

        int block = (int)Math.Max(1, Math.Min(hw, AffinityBlockElements / Math.Max(1, m)));
        var reads = new List<Tensor<T>>((hw + block - 1) / block);
        for (int start = 0; start < hw; start += block)
        {
            int width = Math.Min(block, hw - start);
            var query = engine.TensorMultiplyScalar(
                engine.TensorSlice(queryKey, new[] { 0, start }, new[] { ck, width }), scale);              // [Ck, B]
            var affinity = engine.TensorSubtract(
                engine.TensorMultiplyScalar(engine.TensorMatMul(keysByPixel, query), two),
                engine.TensorBroadcastTo(keyNorm, new[] { m, width }));                                      // [M, B]
            var top = engine.TensorTopK(affinity, k, 0, out Tensor<int> selected);                           // [k, B]
            var weights = engine.TensorSoftmax(top, 0);                                                      // [k, B]
            var gathered = engine.Reshape(
                engine.TensorIndexSelect(valuesByPixel, engine.Reshape(selected, new[] { k * width }), 0),
                new[] { k, width, o });
            reads.Add(engine.ReduceSum(
                engine.TensorMultiply(gathered,
                    engine.TensorBroadcastTo(engine.Reshape(weights, new[] { k, width, 1 }), new[] { k, width, o })),
                new[] { 0 }, false));                                                                        // [B, O]
        }

        var read = reads.Count == 1 ? reads[0] : engine.TensorConcatenate(reads.ToArray(), 0);              // [HW, O]
        return engine.TensorTranspose(read);                                                                 // [O, HW]
    }

    /// <summary>
    /// The most query-by-memory affinity entries <see cref="ReadMemory{T}"/> materializes at once (4M: 32 MB in
    /// double).
    /// </summary>
    internal const long AffinityBlockElements = 4L * 1024 * 1024;
}
