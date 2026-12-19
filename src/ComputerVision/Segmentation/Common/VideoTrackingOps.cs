using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Mask resampling and per-object statistics shared by the memory-based video segmentation models (DEVA, UniVS, XMem),
/// built from whole-tensor engine operations.
/// </summary>
internal static class VideoTrackingOps
{
    /// <summary>Minimum foreground pixels for an object to count as visible.</summary>
    internal const int MinVisibleArea = 4;

    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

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
        int o = probabilities.Shape[0];
        if (o == 0) return (Array.Empty<double>(), Array.Empty<bool>());

        if (CanUseDirectCpuReal<T>() && IsDense(probabilities))
        {
            int hw = probabilities.Length / o;
            var confidences = new double[o];
            var visible = new bool[o];
            if (hw == 0) return (confidences, visible);

            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(probabilities.AsSpan()));
                for (int i = 0; i < o; i++)
                {
                    int off = i * hw;
                    int count = 0;
                    double sum = 0.0;
                    for (int p = 0; p < hw; p++)
                    {
                        double v = Unsafe.Add(ref sRef, off + p);
                        if (v >= 0.5)
                        {
                            count++;
                            sum += v;
                        }
                    }

                    confidences[i] = count > 0 ? sum / count : 0.0;
                    visible[i] = count >= MinVisibleArea;
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(probabilities.AsSpan()));
                for (int i = 0; i < o; i++)
                {
                    int off = i * hw;
                    int count = 0;
                    double sum = 0.0;
                    for (int p = 0; p < hw; p++)
                    {
                        float v = Unsafe.Add(ref sRef, off + p);
                        if (v >= 0.5f)
                        {
                            count++;
                            sum += v;
                        }
                    }

                    confidences[i] = count > 0 ? sum / count : 0.0;
                    visible[i] = count >= MinVisibleArea;
                }
            }

            return (confidences, visible);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int hwFallback = probabilities.Length / o;
        var flat = engine.Reshape(probabilities, new[] { o, hwFallback });
        var foreground = engine.TensorGreaterEqual(flat, Tensor<T>.CreateDefault(new[] { o, hwFallback }, ops.FromDouble(0.5)));
        // Areas in int (a 0/1 sum in Half stops at 2048); the mean divides before it sums, so it cannot overflow.
        var area = engine.ReduceSum(foreground.Cast<int>(), new[] { 1 }, false);
        var confidence = MaskClassificationOps.MeanOverMask(flat, foreground, area);
        int[] areas = area.ToArray();
        var visibleFallback = new bool[o];
        for (int i = 0; i < o; i++) visibleFallback[i] = areas[i] >= MinVisibleArea;
        return (confidence.Cast<double>().ToArray(), visibleFallback);
    }

    // Min-heap of size k where the root is the WORST kept candidate:
    // smaller affinity is worse; on equal affinity, larger index is worse (keeps lowest index).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetter(double valA, int idxA, double valB, int idxB)
        => valA > valB || (valA == valB && idxA < idxB);

    private static void SiftUp(double[] vals, int[] idxs, int pos)
    {
        double v = vals[pos];
        int id = idxs[pos];
        while (pos > 0)
        {
            int parent = (pos - 1) >> 1;
            if (IsBetter(vals[parent], idxs[parent], v, id))
            {
                vals[pos] = vals[parent];
                idxs[pos] = idxs[parent];
                pos = parent;
            }
            else
            {
                break;
            }
        }

        vals[pos] = v;
        idxs[pos] = id;
    }

    private static void SiftDown(double[] vals, int[] idxs, int size, int pos)
    {
        double v = vals[pos];
        int id = idxs[pos];
        int half = size >> 1;
        while (pos < half)
        {
            int left = (pos << 1) + 1;
            int worst = left;
            int right = left + 1;
            if (right < size && IsBetter(vals[left], idxs[left], vals[right], idxs[right]))
            {
                worst = right;
            }

            if (IsBetter(v, id, vals[worst], idxs[worst]))
            {
                vals[pos] = vals[worst];
                idxs[pos] = idxs[worst];
                pos = worst;
            }
            else
            {
                break;
            }
        }

        vals[pos] = v;
        idxs[pos] = id;
    }

    /// <summary>
    /// XMem memory reading: the affinity of memory pixel <c>i</c> to query pixel <c>j</c> is the negative squared
    /// L2 distance of their keys, <c>(2 k_i . q_j - |k_i|^2) / sqrt(Ck)</c> (the <c>|q_j|^2</c> term cancels in the
    /// softmax); each query pixel reads a softmax over its <paramref name="topK"/> highest affinities,
    /// exactly that many even when affinities tie.
    /// </summary>
    internal static Tensor<T> ReadMemory<T>(Tensor<T> memoryKeys, Tensor<T> memoryValues, Tensor<T> queryKey, int topK)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(memoryKeys) && IsDense(memoryValues) && IsDense(queryKey)
            && memoryKeys.Shape.Length == 2 && memoryValues.Shape.Length == 2 && queryKey.Shape.Length == 2
            && memoryKeys.Shape[0] > 0 && memoryKeys.Shape[1] > 0 && queryKey.Shape[1] > 0 && memoryValues.Shape[0] > 0
            && memoryKeys.Shape[0] == queryKey.Shape[0] && memoryKeys.Shape[1] == memoryValues.Shape[1]
            && topK > 0)
        {
            var directEngine = AiDotNetEngine.Current;
            int ck = memoryKeys.Shape[0];
            int m = memoryKeys.Shape[1];
            int hw = queryKey.Shape[1];
            int o = memoryValues.Shape[0];
            int k = Math.Min(topK, m);
            double scaleD = Math.Pow(ck, -0.25);
            double scale2D = 2.0 * scaleD * scaleD;
            var result = new Tensor<T>(new[] { o, hw });
            int blockSize = (int)Math.Max(1, Math.Min(hw, AffinityBlockElements / Math.Max(1, m)));
            bool singleBlock = blockSize >= hw;

            double[] kNorm = ArrayPool<double>.Shared.Rent(m);
            double[] topVals = ArrayPool<double>.Shared.Rent(k);
            int[] topIdx = ArrayPool<int>.Shared.Rent(k);
            try
            {
                Array.Clear(kNorm, 0, m);
                if (typeof(T) == typeof(double))
                {
                    var keysTransScaled = new Tensor<T>(new[] { m, ck });
                    ref double mkRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(memoryKeys.AsSpan()));
                    ref double ktRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(keysTransScaled.AsWritableSpan()));
                    for (int c = 0; c < ck; c++)
                    {
                        int cOff = c * m;
                        for (int i = 0; i < m; i++)
                        {
                            double raw = Unsafe.Add(ref mkRef, cOff + i);
                            double kv = raw * scaleD;
                            Unsafe.Add(ref ktRef, i * ck + c) = raw * scale2D;
                            kNorm[i] += kv * kv;
                        }
                    }

                    ref double mvRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(memoryValues.AsSpan()));
                    ref double qkRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(queryKey.AsSpan()));
                    ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                    for (int start = 0; start < hw; start += blockSize)
                    {
                        int width = Math.Min(blockSize, hw - start);
                        Tensor<T> qBlock;
                        if (singleBlock)
                        {
                            qBlock = queryKey;
                        }
                        else
                        {
                            qBlock = new Tensor<T>(new[] { ck, width });
                            ref double qbRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(qBlock.AsWritableSpan()));
                            for (int c = 0; c < ck; c++)
                            {
                                int srcOff = c * hw + start;
                                int dstOff = c * width;
                                for (int j = 0; j < width; j++) Unsafe.Add(ref qbRef, dstOff + j) = Unsafe.Add(ref qkRef, srcOff + j);
                            }
                        }

                        var dotMat = directEngine.TensorMatMul(keysTransScaled, qBlock); // [m, width]
                        ref double dotRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dotMat.AsSpan()));
                        for (int j = 0; j < width; j++)
                        {
                            for (int i = 0; i < m; i++)
                            {
                                double aff = Unsafe.Add(ref dotRef, i * width + j) - kNorm[i];
                                if (i < k)
                                {
                                    topVals[i] = aff;
                                    topIdx[i] = i;
                                    SiftUp(topVals, topIdx, i);
                                }
                                else if (IsBetter(aff, i, topVals[0], topIdx[0]))
                                {
                                    topVals[0] = aff;
                                    topIdx[0] = i;
                                    SiftDown(topVals, topIdx, k, 0);
                                }
                            }

                            double maxAff = topVals[0];
                            for (int t = 1; t < k; t++) if (topVals[t] > maxAff) maxAff = topVals[t];
                            double sumExp = 0.0;
                            for (int t = 0; t < k; t++) { double e = Math.Exp(topVals[t] - maxAff); topVals[t] = e; sumExp += e; }
                            double invSum = 1.0 / sumExp;
                            for (int t = 0; t < k; t++) topVals[t] *= invSum;

                            int outCol = start + j;
                            for (int c = 0; c < o; c++)
                            {
                                int mvOff = c * m;
                                double acc = 0.0;
                                for (int t = 0; t < k; t++) acc += topVals[t] * Unsafe.Add(ref mvRef, mvOff + topIdx[t]);
                                Unsafe.Add(ref outRef, c * hw + outCol) = acc;
                            }
                        }
                    }
                }
                else
                {
                    // Float inputs: the dot products are formed in double, like the squared key norms. A float
                    // matmul rounds 2*k.q while the double norm does not, so an exact query/key match can lose
                    // its rank to a near-tied key (keys [1 + 2^-23, 1], query 1 + 2^-23 ranks key 1 first).
                    var keysTransScaled = new Tensor<double>(new[] { m, ck });
                    ref float mkRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(memoryKeys.AsSpan()));
                    ref double ktRef = ref MemoryMarshal.GetReference(keysTransScaled.AsWritableSpan());
                    for (int c = 0; c < ck; c++)
                    {
                        int cOff = c * m;
                        for (int i = 0; i < m; i++)
                        {
                            double raw = Unsafe.Add(ref mkRef, cOff + i);
                            double kv = raw * scaleD;
                            Unsafe.Add(ref ktRef, i * ck + c) = raw * scale2D;
                            kNorm[i] += kv * kv;
                        }
                    }

                    ref float mvRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(memoryValues.AsSpan()));
                    ref float qkRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(queryKey.AsSpan()));
                    ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                    for (int start = 0; start < hw; start += blockSize)
                    {
                        int width = Math.Min(blockSize, hw - start);
                        var qBlock = new Tensor<double>(new[] { ck, width });
                        ref double qbRef = ref MemoryMarshal.GetReference(qBlock.AsWritableSpan());
                        for (int c = 0; c < ck; c++)
                        {
                            int srcOff = c * hw + start;
                            int dstOff = c * width;
                            for (int j = 0; j < width; j++) Unsafe.Add(ref qbRef, dstOff + j) = Unsafe.Add(ref qkRef, srcOff + j);
                        }

                        var dotMat = directEngine.TensorMatMul(keysTransScaled, qBlock); // [m, width]
                        ref double dotRef = ref MemoryMarshal.GetReference(dotMat.AsSpan());
                        for (int j = 0; j < width; j++)
                        {
                            for (int i = 0; i < m; i++)
                            {
                                double aff = Unsafe.Add(ref dotRef, i * width + j) - kNorm[i];
                                if (i < k)
                                {
                                    topVals[i] = aff;
                                    topIdx[i] = i;
                                    SiftUp(topVals, topIdx, i);
                                }
                                else if (IsBetter(aff, i, topVals[0], topIdx[0]))
                                {
                                    topVals[0] = aff;
                                    topIdx[0] = i;
                                    SiftDown(topVals, topIdx, k, 0);
                                }
                            }

                            double maxAff = topVals[0];
                            for (int t = 1; t < k; t++) if (topVals[t] > maxAff) maxAff = topVals[t];
                            double sumExp = 0.0;
                            for (int t = 0; t < k; t++) { double e = Math.Exp(topVals[t] - maxAff); topVals[t] = e; sumExp += e; }
                            double invSum = 1.0 / sumExp;
                            for (int t = 0; t < k; t++) topVals[t] *= invSum;

                            int outCol = start + j;
                            for (int c = 0; c < o; c++)
                            {
                                int mvOff = c * m;
                                double acc = 0.0;
                                for (int t = 0; t < k; t++) acc += topVals[t] * Unsafe.Add(ref mvRef, mvOff + topIdx[t]);
                                Unsafe.Add(ref outRef, c * hw + outCol) = (float)acc;
                            }
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(kNorm);
                ArrayPool<double>.Shared.Return(topVals);
                ArrayPool<int>.Shared.Return(topIdx);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int ckF = memoryKeys.Shape[0], mF = memoryKeys.Shape[1], hwF = queryKey.Shape[1], oF = memoryValues.Shape[0];
        var scale = ops.FromDouble(Math.Pow(ckF, -0.25));
        var keys = engine.TensorMultiplyScalar(memoryKeys, scale);                                          // [Ck, M]
        var keysByPixel = engine.TensorTranspose(keys);                                                     // [M, Ck]
        var keyNorm = engine.Reshape(engine.ReduceSum(engine.TensorSquare(keys), new[] { 0 }, false), new[] { mF, 1 });
        var valuesByPixel = engine.TensorTranspose(memoryValues);                                           // [M, O]
        var two = ops.FromDouble(2.0);
        // Exactly the k selected memory pixels: thresholding at the kth value would keep every pixel tied with it.
        int kF = Math.Min(topK, mF);

        int block = (int)Math.Max(1, Math.Min(hwF, AffinityBlockElements / Math.Max(1, mF)));
        var reads = new List<Tensor<T>>((hwF + block - 1) / block);
        for (int start = 0; start < hwF; start += block)
        {
            int width = Math.Min(block, hwF - start);
            var query = engine.TensorMultiplyScalar(
                engine.TensorSlice(queryKey, new[] { 0, start }, new[] { ckF, width }), scale);             // [Ck, B]
            var affinity = engine.TensorSubtract(
                engine.TensorMultiplyScalar(engine.TensorMatMul(keysByPixel, query), two),
                engine.TensorBroadcastTo(keyNorm, new[] { mF, width }));                                    // [M, B]
            var top = engine.TensorTopK(affinity, kF, 0, out Tensor<int> selected);                         // [k, B]
            var weights = engine.TensorSoftmax(top, 0);                                                     // [k, B]
            var gathered = engine.Reshape(
                engine.TensorIndexSelect(valuesByPixel, engine.Reshape(selected, new[] { kF * width }), 0),
                new[] { kF, width, oF });
            reads.Add(engine.ReduceSum(
                engine.TensorMultiply(gathered,
                    engine.TensorBroadcastTo(engine.Reshape(weights, new[] { kF, width, 1 }), new[] { kF, width, oF })),
                new[] { 0 }, false));                                                                       // [B, O]
        }

        var read = reads.Count == 1 ? reads[0] : engine.TensorConcatenate(reads.ToArray(), 0);              // [HW, O]
        return engine.TensorTranspose(read);                                                                // [O, HW]
    }

    /// <summary>
    /// The most query-by-memory affinity entries <see cref="ReadMemory{T}"/> materializes at once (4M: 32 MB in
    /// double).
    /// </summary>
    internal const long AffinityBlockElements = 4L * 1024 * 1024;
}
