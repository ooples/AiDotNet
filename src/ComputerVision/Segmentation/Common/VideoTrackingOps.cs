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
    /// exactly that many even when affinities tie. Affinities and weights are computed in double.
    /// </summary>
    /// <param name="memoryKeys">Memory keys <c>[Ck, M]</c>: one column per memory pixel, over every stored frame.</param>
    /// <param name="memoryValues">Memory values <c>[Cv, M]</c>, aligned with the key columns.</param>
    /// <param name="queryKey">Query key <c>[Ck, HW]</c>: one column per query pixel.</param>
    /// <param name="topK">How many memory pixels each query pixel reads (clamped to M).</param>
    /// <returns>The readout <c>[Cv, HW]</c>.</returns>
    internal static Tensor<T> ReadMemory<T>(Tensor<T> memoryKeys, Tensor<T> memoryValues, Tensor<T> queryKey, int topK)
    {
        var engine = AiDotNetEngine.Current;
        int ck = memoryKeys.Shape[0], m = memoryKeys.Shape[1], hw = queryKey.Shape[1], o = memoryValues.Shape[0];
        // In double: for Half, a 64-channel key of 32s has a dot product and squared norm of 65536, past Half's range
        // before the 1/sqrt(Ck) scale applies, so the affinities (and their softmax) would be infinite or NaN.
        var keys = memoryKeys.Cast<double>();
        var query = queryKey.Cast<double>();
        var dot = engine.TensorMatMul(engine.TensorTranspose(keys), query);                                // [M, HW]
        var keyNorm = engine.Reshape(engine.ReduceSum(engine.TensorSquare(keys), new[] { 0 }, false), new[] { m, 1 });
        var affinity = engine.TensorMultiplyScalar(
            engine.TensorSubtract(engine.TensorMultiplyScalar(dot, 2.0), engine.TensorBroadcastTo(keyNorm, new[] { m, hw })),
            1.0 / Math.Sqrt(ck));
        // Exactly the k selected memory pixels: thresholding at the kth value would keep every pixel tied with it.
        int k = Math.Min(topK, m);
        var top = engine.TensorTopK(affinity, k, 0, out Tensor<int> selected);                               // [k, HW]
        var weights = engine.TensorSoftmax(top, 0);                                                          // [k, HW]
        var valuesByPixel = engine.TensorTranspose(memoryValues.Cast<double>());                             // [M, O]
        var gathered = engine.Reshape(
            engine.TensorIndexSelect(valuesByPixel, engine.Reshape(selected, new[] { k * hw }), 0), new[] { k, hw, o });
        var read = engine.ReduceSum(
            engine.TensorMultiply(gathered, engine.TensorBroadcastTo(engine.Reshape(weights, new[] { k, hw, 1 }), new[] { k, hw, o })),
            new[] { 0 }, false);                                                                             // [HW, O]
        return engine.TensorTranspose(read).Cast<T>();                                                       // [O, HW]
    }
}
