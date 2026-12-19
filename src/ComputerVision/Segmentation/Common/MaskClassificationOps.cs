using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Mask-classification heads and panoptic merges shared by the query-based panoptic models
/// (kMaX-DeepLab, ODISE) and the semantic-plus-instance merge used by CUPS, built from whole-tensor
/// engine operations.
/// </summary>
/// <remarks>
/// <para>
/// A mask-classification model predicts <c>N</c> masks and one class distribution per mask instead of a
/// class per pixel (MaskFormer, Cheng et al. 2021). The query decoders that produce them (kMaX-DeepLab's k-means
/// decoder and Mask2Former's masked-attention decoder, which ODISE uses) are in <see cref="KMaXTransformerDecoder"/>
/// and <see cref="Mask2FormerTransformerDecoder"/>.
/// </para>
/// </remarks>
internal static class MaskClassificationOps
{
    /// <summary>Added before taking the logarithm of a probability, as MaskFormer-family code does.</summary>
    internal const double LogEpsilon = 1e-8;

    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// MaskFormer's semantic inference: <c>semseg[k, p] = sum_n classProb[n, k] * maskProb[n, p]</c>, returned
    /// as <c>log(semseg + 1e-8)</c> so it can be trained with a logits loss and argmaxed like class logits.
    /// </summary>
    /// <param name="classProbabilities">Per-mask class probabilities <c>[B, N, K]</c> (void excluded).</param>
    /// <param name="maskProbabilities">Mask probabilities <c>[B, N, HW]</c>.</param>
    /// <param name="height">Output height.</param>
    /// <param name="width">Output width.</param>
    /// <returns>Log semantic scores <c>[B, K, H, W]</c>.</returns>
    internal static Tensor<T> SemanticLogScores<T>(Tensor<T> classProbabilities, Tensor<T> maskProbabilities, int height, int width)
    {
        var engine = AiDotNetEngine.Current;
        int b = classProbabilities.Shape[0], k = classProbabilities.Shape[2];
        var semantic = engine.TensorMatMul(engine.TensorPermute(classProbabilities, new[] { 0, 2, 1 }), maskProbabilities);
        if (CanUseDirectCpuReal<T>() && IsDense(semantic))
        {
            int len = semantic.Length;
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(semantic.AsWritableSpan()));
                for (int i = 0; i < len; i++)
                {
                    Unsafe.Add(ref sRef, i) = Math.Log(Unsafe.Add(ref sRef, i) + LogEpsilon);
                }
            }
            else
            {
                float epsF = (float)LogEpsilon;
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(semantic.AsWritableSpan()));
                for (int i = 0; i < len; i++)
                {
                    Unsafe.Add(ref sRef, i) = (float)Math.Log(Unsafe.Add(ref sRef, i) + epsF);
                }
            }

            return engine.Reshape(semantic, new[] { b, k, height, width });
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var logScores = engine.TensorLog(engine.TensorAddScalar(semantic, ops.FromDouble(LogEpsilon)));
        return engine.Reshape(logScores, new[] { b, k, height, width });
    }

    /// <summary>
    /// L2-normalizes <paramref name="x"/> along <paramref name="axis"/>: <c>x / sqrt(sum(x^2) + eps)</c>.
    /// </summary>
    /// <remarks>
    /// Each slice is first divided by its largest magnitude (the direction is unchanged), so the squares stay in
    /// <c>[0, 1]</c>: squaring the raw values overflows Half (65504) once a component exceeds 256, which turned
    /// (300, 400) into (0, 0). <c>eps</c> is 1e-24 or, where <typeparamref name="T"/> flushes that to zero, the
    /// smallest power-of-two multiple of it that <typeparamref name="T"/> holds, so an all-zero slice still divides
    /// by a positive number.
    /// </remarks>
    internal static Tensor<T> NormalizeAxis<T>(Tensor<T> x, int axis)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && axis >= 0 && axis < x.Shape.Length && x.Length > 0)
        {
            return NormalizeAxisDirect(x, axis);
        }

        var engine = AiDotNetEngine.Current;
        var shape = x.Shape.ToArray();
        var epsilon = PositiveTolerance<T>(1e-24);
        var scale = engine.TensorClampMin(engine.ReduceMax(engine.TensorAbs(x), new[] { axis }, true), epsilon);
        var scaled = engine.TensorDivide(x, engine.TensorBroadcastTo(scale, shape));
        var sumSquares = engine.ReduceSum(engine.TensorSquare(scaled), new[] { axis }, true);
        var norm = engine.TensorSqrt(engine.TensorAddScalar(sumSquares, epsilon));
        return engine.TensorDivide(scaled, engine.TensorBroadcastTo(norm, shape));
    }

    private static Tensor<T> NormalizeAxisDirect<T>(Tensor<T> x, int axis)
    {
        var shape = x.Shape.ToArray();
        int outer = 1;
        for (int i = 0; i < axis; i++) outer *= shape[i];
        int axisLen = shape[axis];
        int inner = 1;
        for (int i = axis + 1; i < shape.Length; i++) inner *= shape[i];

        var result = new Tensor<T>(shape);
        if (typeof(T) == typeof(double))
        {
            const double eps = 1e-24;
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            if (inner == 1)
            {
                for (int o = 0; o < outer; o++)
                {
                    int off = o * axisLen;
                    double maxAbs = eps;
                    for (int a = 0; a < axisLen; a++)
                    {
                        double av = Math.Abs(Unsafe.Add(ref sRef, off + a));
                        if (av > maxAbs) maxAbs = av;
                    }

                    double invScale = 1.0 / maxAbs;
                    double sumSq = 0.0;
                    for (int a = 0; a < axisLen; a++)
                    {
                        double sc = Unsafe.Add(ref sRef, off + a) * invScale;
                        sumSq += sc * sc;
                    }

                    double invTotal = invScale / Math.Sqrt(sumSq + eps);
                    for (int a = 0; a < axisLen; a++)
                    {
                        Unsafe.Add(ref dRef, off + a) = Unsafe.Add(ref sRef, off + a) * invTotal;
                    }
                }
            }
            else
            {
                double[] maxBuf = ArrayPool<double>.Shared.Rent(inner);
                double[] sumBuf = ArrayPool<double>.Shared.Rent(inner);
                try
                {
                    for (int o = 0; o < outer; o++)
                    {
                        for (int i = 0; i < inner; i++) { maxBuf[i] = eps; sumBuf[i] = 0.0; }
                        int oOff = o * axisLen * inner;
                        for (int a = 0; a < axisLen; a++)
                        {
                            int off = oOff + a * inner;
                            for (int i = 0; i < inner; i++)
                            {
                                double av = Math.Abs(Unsafe.Add(ref sRef, off + i));
                                if (av > maxBuf[i]) maxBuf[i] = av;
                            }
                        }

                        for (int i = 0; i < inner; i++) maxBuf[i] = 1.0 / maxBuf[i];
                        for (int a = 0; a < axisLen; a++)
                        {
                            int off = oOff + a * inner;
                            for (int i = 0; i < inner; i++)
                            {
                                double sc = Unsafe.Add(ref sRef, off + i) * maxBuf[i];
                                sumBuf[i] += sc * sc;
                            }
                        }

                        for (int i = 0; i < inner; i++) sumBuf[i] = maxBuf[i] / Math.Sqrt(sumBuf[i] + eps);
                        for (int a = 0; a < axisLen; a++)
                        {
                            int off = oOff + a * inner;
                            for (int i = 0; i < inner; i++)
                            {
                                Unsafe.Add(ref dRef, off + i) = Unsafe.Add(ref sRef, off + i) * sumBuf[i];
                            }
                        }
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(maxBuf);
                    ArrayPool<double>.Shared.Return(sumBuf);
                }
            }
        }
        else
        {
            const float eps = 1e-24f;
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            if (inner == 1)
            {
                for (int o = 0; o < outer; o++)
                {
                    int off = o * axisLen;
                    float maxAbs = eps;
                    for (int a = 0; a < axisLen; a++)
                    {
                        float av = Math.Abs(Unsafe.Add(ref sRef, off + a));
                        if (av > maxAbs) maxAbs = av;
                    }

                    float invScale = 1.0f / maxAbs;
                    float sumSq = 0.0f;
                    for (int a = 0; a < axisLen; a++)
                    {
                        float sc = Unsafe.Add(ref sRef, off + a) * invScale;
                        sumSq += sc * sc;
                    }

                    float invTotal = invScale / (float)Math.Sqrt(sumSq + eps);
                    for (int a = 0; a < axisLen; a++)
                    {
                        Unsafe.Add(ref dRef, off + a) = Unsafe.Add(ref sRef, off + a) * invTotal;
                    }
                }
            }
            else
            {
                float[] maxBuf = ArrayPool<float>.Shared.Rent(inner);
                float[] sumBuf = ArrayPool<float>.Shared.Rent(inner);
                try
                {
                    for (int o = 0; o < outer; o++)
                    {
                        for (int i = 0; i < inner; i++) { maxBuf[i] = eps; sumBuf[i] = 0.0f; }
                        int oOff = o * axisLen * inner;
                        for (int a = 0; a < axisLen; a++)
                        {
                            int off = oOff + a * inner;
                            for (int i = 0; i < inner; i++)
                            {
                                float av = Math.Abs(Unsafe.Add(ref sRef, off + i));
                                if (av > maxBuf[i]) maxBuf[i] = av;
                            }
                        }

                        for (int i = 0; i < inner; i++) maxBuf[i] = 1.0f / maxBuf[i];
                        for (int a = 0; a < axisLen; a++)
                        {
                            int off = oOff + a * inner;
                            for (int i = 0; i < inner; i++)
                            {
                                float sc = Unsafe.Add(ref sRef, off + i) * maxBuf[i];
                                sumBuf[i] += sc * sc;
                            }
                        }

                        for (int i = 0; i < inner; i++) sumBuf[i] = maxBuf[i] / (float)Math.Sqrt(sumBuf[i] + eps);
                        for (int a = 0; a < axisLen; a++)
                        {
                            int off = oOff + a * inner;
                            for (int i = 0; i < inner; i++)
                            {
                                Unsafe.Add(ref dRef, off + i) = Unsafe.Add(ref sRef, off + i) * sumBuf[i];
                            }
                        }
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(maxBuf);
                    ArrayPool<float>.Shared.Return(sumBuf);
                }
            }
        }

        return result;
    }

    /// <summary>Half's smallest normal value, 2^-14.</summary>
    private const double HalfSmallestNormal = 6.103515625e-05;

    /// <summary>Half's largest value below one, 1 - 2^-11.</summary>
    private const double HalfLargestBelowOne = 0.99951171875;

    /// <summary>
    /// <paramref name="value"/> in <typeparamref name="T"/>, or Half's smallest normal value (2^-14) when
    /// <typeparamref name="T"/> rounds <paramref name="value"/> to zero (Half flushes 1e-8 and smaller to 0).
    /// </summary>
    internal static T PositiveTolerance<T>(double value)
    {
        if (!(value > 0)) throw new ArgumentOutOfRangeException(nameof(value), "A tolerance must be positive.");
        var ops = MathHelper.GetNumericOperations<T>();
        var rounded = ops.FromDouble(value);
        return ops.ToDouble(rounded) > 0 ? rounded : ops.FromDouble(Math.Max(value, HalfSmallestNormal));
    }

    /// <summary>
    /// <c>1 - value</c> in <typeparamref name="T"/>, or Half's largest value below one (1 - 2^-11) when
    /// <typeparamref name="T"/> rounds <c>1 - value</c> to one (Half rounds 1 - 1e-7 to 1).
    /// </summary>
    internal static T BelowOne<T>(double value)
    {
        if (!(value > 0 && value < 1)) throw new ArgumentOutOfRangeException(nameof(value), "The gap below one must lie in (0, 1).");
        var ops = MathHelper.GetNumericOperations<T>();
        var rounded = ops.FromDouble(1.0 - value);
        return ops.ToDouble(rounded) < 1.0 ? rounded : ops.FromDouble(Math.Min(1.0 - value, HalfLargestBelowOne));
    }

    /// <summary>
    /// The mean of each row of <paramref name="values"/> <c>[R, P]</c> over the entries where <paramref name="mask"/>
    /// is 1 (0 for an empty row), given the per-row counts <paramref name="counts"/> <c>[R]</c>, reduced in double
    /// and rounded to T once.
    /// </summary>
    /// <remarks>
    /// A row sum in Half accumulates in Half: it overflows past 65504 and, long before that, stops growing once its
    /// spacing exceeds twice the addend (3000 probabilities of 0.75 sum to about 2048, not 2250). The engine has no
    /// Half reduction with a wider accumulator, so the sum is taken in double. These means are post-processing
    /// statistics and carry no gradient.
    /// </remarks>
    internal static Tensor<T> MeanOverMask<T>(Tensor<T> values, Tensor<T> mask, Tensor<int> counts)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(values) && IsDense(mask) && IsDense(counts)
            && values.Shape.Length == 2 && mask.Shape.Length == 2
            && values.Shape[0] == mask.Shape[0] && values.Shape[1] == mask.Shape[1]
            && counts.Length == values.Shape[0])
        {
            int rows = values.Shape[0];
            int cols = values.Shape[1];
            var result = new Tensor<T>(new[] { rows });
            ref int cRef = ref MemoryMarshal.GetReference(counts.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    double sum = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        sum += Unsafe.Add(ref vRef, off + c) * Unsafe.Add(ref mRef, off + c);
                    }

                    int denom = Math.Max(Unsafe.Add(ref cRef, r), 1);
                    Unsafe.Add(ref oRef, r) = sum / denom;
                }
            }
            else
            {
                ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    double sum = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        sum += (double)Unsafe.Add(ref vRef, off + c) * Unsafe.Add(ref mRef, off + c);
                    }

                    int denom = Math.Max(Unsafe.Add(ref cRef, r), 1);
                    Unsafe.Add(ref oRef, r) = (float)(sum / denom);
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var sums = engine.ReduceSum(engine.TensorMultiply(values.Cast<double>(), mask.Cast<double>()), new[] { 1 }, false);
        return engine.TensorDivide(sums, engine.TensorClampMin(counts, 1).Cast<double>()).Cast<T>();
    }

    /// <summary>
    /// Returns the indices of <paramref name="scores"/> in descending order, ties broken by the lower index
    /// (a composite (score, index) key, so the order does not depend on a sort's stability).
    /// </summary>
    /// <exception cref="ArgumentException">A score is NaN.</exception>
    internal static int[] DescendingOrder<T>(Tensor<T> scores)
    {
        int n = scores.Length;
        if (n == 0) return Array.Empty<int>();
        if (CanUseDirectCpuReal<T>() && IsDense(scores))
        {
            var ord = new int[n];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (double.IsNaN(Unsafe.Add(ref sRef, i)))
                        throw new ArgumentException("Scores must not be NaN.", nameof(scores));
                    ord[i] = i;
                }

                if (n > 1) HeapSortDescendingStable(ref sRef, ord, n);
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (float.IsNaN(Unsafe.Add(ref sRef, i)))
                        throw new ArgumentException("Scores must not be NaN.", nameof(scores));
                    ord[i] = i;
                }

                if (n > 1) HeapSortDescendingStable(ref sRef, ord, n);
            }

            return ord;
        }

        var engine = AiDotNetEngine.Current;
        var column = engine.TensorBroadcastTo(engine.Reshape(scores, new[] { n, 1 }), new[] { n, n }); // [i, j] = s_i
        var row = engine.TensorBroadcastTo(engine.Reshape(scores, new[] { 1, n }), new[] { n, n });    // [i, j] = s_j
        // Indices and counts stay in int: Half holds integers exactly only up to 2048, so indices compared in T
        // tie above it and a rank summed in T stops counting there.
        var index = engine.TensorArange<int>(0, n, 1);
        var indexColumn = engine.TensorBroadcastTo(engine.Reshape(index, new[] { n, 1 }), new[] { n, n });
        var indexRow = engine.TensorBroadcastTo(engine.Reshape(index, new[] { 1, n }), new[] { n, n });
        // rank_i = #{j : s_j > s_i} + #{j < i : s_j == s_i}
        var ahead = engine.TensorAdd(
            engine.TensorGreaterThan(row, column).Cast<int>(),
            engine.TensorMultiply(engine.TensorEquals(row, column).Cast<int>(), engine.TensorLessThan(indexRow, indexColumn)));
        int[] rank = engine.ReduceSum(ahead, new[] { 1 }, false).ToArray();

        var order = new int[n];
        var filled = new bool[n];
        for (int i = 0; i < n; i++)
        {
            int r = rank[i];
            if (r < 0 || r >= n || filled[r])
                throw new ArgumentException("Scores must not be NaN.", nameof(scores));
            filled[r] = true;
            order[r] = i;
        }

        return order;
    }

    private static void HeapSortDescendingStable(ref double scores, int[] order, int count)
    {
        for (int i = (count >> 1) - 1; i >= 0; i--) SiftDownDescDouble(ref scores, order, i, count);
        for (int end = count - 1; end > 0; end--)
        {
            int tmp = order[0];
            order[0] = order[end];
            order[end] = tmp;
            SiftDownDescDouble(ref scores, order, 0, end);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SiftDownDescDouble(ref double scores, int[] order, int root, int count)
    {
        int half = count >> 1;
        while (root < half)
        {
            int child = (root << 1) + 1;
            int right = child + 1;
            if (right < count && ComesAfterDescDouble(ref scores, order[right], order[child])) child = right;
            if (!ComesAfterDescDouble(ref scores, order[child], order[root])) break;
            int tmp = order[root];
            order[root] = order[child];
            order[child] = tmp;
            root = child;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ComesAfterDescDouble(ref double scores, int a, int b)
    {
        double sa = Unsafe.Add(ref scores, a);
        double sb = Unsafe.Add(ref scores, b);
        return sa < sb || (sa == sb && a > b);
    }

    private static void HeapSortDescendingStable(ref float scores, int[] order, int count)
    {
        for (int i = (count >> 1) - 1; i >= 0; i--) SiftDownDescFloat(ref scores, order, i, count);
        for (int end = count - 1; end > 0; end--)
        {
            int tmp = order[0];
            order[0] = order[end];
            order[end] = tmp;
            SiftDownDescFloat(ref scores, order, 0, end);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SiftDownDescFloat(ref float scores, int[] order, int root, int count)
    {
        int half = count >> 1;
        while (root < half)
        {
            int child = (root << 1) + 1;
            int right = child + 1;
            if (right < count && ComesAfterDescFloat(ref scores, order[right], order[child])) child = right;
            if (!ComesAfterDescFloat(ref scores, order[child], order[root])) break;
            int tmp = order[root];
            order[root] = order[child];
            order[child] = tmp;
            root = child;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ComesAfterDescFloat(ref float scores, int a, int b)
    {
        float sa = Unsafe.Add(ref scores, a);
        float sb = Unsafe.Add(ref scores, b);
        return sa < sb || (sa == sb && a > b);
    }

    /// <summary>
    /// kMaX-DeepLab's panoptic post-processing (bytedance/kmax-deeplab <c>panoptic_inference</c>): masks are
    /// the pixels whose softmax-over-clusters probability exceeds the object-mask threshold; clusters are
    /// visited by <c>classScore^a * maskScore^b</c> (descending); a cluster becomes a segment when its class
    /// score clears the thing/stuff threshold and more than <c>overlap</c> of its mask is still unclaimed;
    /// stuff clusters of the same class merge into one segment.
    /// </summary>
    /// <param name="classProbabilities">Class probabilities <c>[N, K + 1]</c> (softmax, void last).</param>
    /// <param name="maskProbabilities">Mask probabilities <c>[N, H, W]</c> (softmax over the N clusters).</param>
    /// <param name="isThingClass">Whether each of the K classes is a thing class.</param>
    /// <param name="settings">Thresholds.</param>
    internal static PanopticSegmentationResult<T> MergeKMaX<T>(
        Tensor<T> classProbabilities, Tensor<T> maskProbabilities, bool[] isThingClass, KMaXPanopticSettings settings)
    {
        int n = maskProbabilities.Shape[0], h = maskProbabilities.Shape[1], w = maskProbabilities.Shape[2], hw = h * w;
        int k = classProbabilities.Shape[1] - 1;
        if (isThingClass.Length != k)
            throw new ArgumentException($"Expected {k} thing/stuff flags, got {isThingClass.Length}.", nameof(isThingClass));

        if (CanUseDirectCpuReal<T>() && IsDense(classProbabilities) && IsDense(maskProbabilities) && k > 0)
        {
            return MergeKMaXDirect(classProbabilities, maskProbabilities, isThingClass, settings, n, k, h, w, hw);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var classOnly = engine.TensorSlice(classProbabilities, new[] { 0, 0 }, new[] { n, k });
        var classScores = engine.ReduceMax(classOnly, new[] { 1 }, false);             // [N]
        var classLabels = engine.TensorArgMax(classOnly, 1);                           // [N] int
        var masks = engine.Reshape(maskProbabilities, new[] { n, hw });
        var binary = engine.TensorGreaterThan(masks, ops.FromDouble(settings.ObjectMaskThreshold));
        // Pixel counts in int: a 0/1 sum in Half stops at 2048.
        var pixelCount = engine.ReduceSum(binary.Cast<int>(), new[] { 1 }, false);
        var maskScores = MeanOverMask(masks, binary, pixelCount);
        var reorder = engine.TensorMultiply(
            engine.TensorPower(classScores, ops.FromDouble(settings.ReorderClassWeight)),
            engine.TensorPower(maskScores, ops.FromDouble(settings.ReorderMaskWeight)));
        int[] order = DescendingOrder(reorder);

        var thingTable = BoolTable<T>(isThingClass);
        var queryIsThing = engine.TensorIndexSelect(thingTable, classLabels, 0);
        var threshold = engine.TensorAdd(
            engine.TensorMultiplyScalar(queryIsThing, ops.FromDouble(settings.ClassThresholdThing)),
            engine.TensorMultiplyScalar(engine.ScalarMinusTensor(ops.One, queryIsThing), ops.FromDouble(settings.ClassThresholdStuff)));
        int[] confident = engine.TensorGreaterThan(classScores, threshold).Cast<int>().ToArray();
        int[] labels = classLabels.ToArray();
        int[] originalCount = pixelCount.ToArray();
        double[] confidence = classScores.Cast<double>().ToArray();
        var binaryInt = binary.Cast<int>();

        var segmentMap = new Tensor<int>(new[] { hw });
        var segments = new List<SegmentInfo>();
        var stuffSegment = new Dictionary<int, int>();
        foreach (int q in order)
        {
            if (confident[q] == 0) continue;
            var queryMask = engine.Reshape(engine.TensorSlice(binaryInt, new[] { q, 0 }, new[] { 1, hw }), new[] { hw });
            var newMask = engine.TensorMultiply(queryMask, engine.TensorEquals(segmentMap, 0));
            int newCount = engine.TensorSum(newMask);
            if (!(newCount > originalCount[q] * settings.OverlapThreshold)) continue;
            int label = labels[q];
            bool thing = isThingClass[label];
            if (!thing && stuffSegment.TryGetValue(label, out int existing))
            {
                segmentMap = engine.TensorAdd(segmentMap, engine.TensorMultiplyScalar(newMask, existing));
                continue;
            }

            int id = segments.Count + 1;
            if (!thing) stuffSegment[label] = id;
            segmentMap = engine.TensorAdd(segmentMap, engine.TensorMultiplyScalar(newMask, id));
            segments.Add(new SegmentInfo(id, label, thing, confidence[q]));
        }

        return Assemble<T>(segmentMap, h, w, segments);
    }

    private static PanopticSegmentationResult<T> MergeKMaXDirect<T>(
        Tensor<T> classProbabilities, Tensor<T> maskProbabilities, bool[] isThingClass, KMaXPanopticSettings settings,
        int n, int k, int h, int w, int hw)
    {
        int kp1 = k + 1;
        int[] labels = ArrayPool<int>.Shared.Rent(n);
        int[] originalCount = ArrayPool<int>.Shared.Rent(n);
        int[] order = ArrayPool<int>.Shared.Rent(n);
        double[] classScores = ArrayPool<double>.Shared.Rent(n);
        double[] reorder = ArrayPool<double>.Shared.Rent(n);
        int[] segmentMap = ArrayPool<int>.Shared.Rent(hw);
        try
        {
            Array.Clear(segmentMap, 0, hw);
            var segments = new List<SegmentInfo>();
            var stuffSegment = new Dictionary<int, int>();
            double objThresh = settings.ObjectMaskThreshold;
            double thingThresh = settings.ClassThresholdThing;
            double stuffThresh = settings.ClassThresholdStuff;
            double overlapThresh = settings.OverlapThreshold;
            double rcw = settings.ReorderClassWeight;
            double rmw = settings.ReorderMaskWeight;

            if (typeof(T) == typeof(double))
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(classProbabilities.AsSpan()));
                ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(maskProbabilities.AsSpan()));
                for (int q = 0; q < n; q++)
                {
                    int cOff = q * kp1;
                    double bestVal = Unsafe.Add(ref cRef, cOff);
                    int bestIdx = 0;
                    for (int c = 1; c < k; c++)
                    {
                        double v = Unsafe.Add(ref cRef, cOff + c);
                        if (v > bestVal) { bestVal = v; bestIdx = c; }
                    }

                    classScores[q] = bestVal;
                    labels[q] = bestIdx;
                    int mOff = q * hw;
                    int cnt = 0;
                    double sum = 0.0;
                    bool sawNaN = false;
                    for (int p = 0; p < hw; p++)
                    {
                        double mv = Unsafe.Add(ref mRef, mOff + p);
                        if (mv > objThresh) { cnt++; sum += mv; }
                        else if (double.IsNaN(mv)) sawNaN = true;
                    }

                    originalCount[q] = cnt;
                    // A NaN mask entry poisons the engine path's masked sum (NaN * 0 = NaN); mirror it
                    // so both paths reject corrupted masks instead of the direct path dropping them.
                    double maskScore = sawNaN ? double.NaN : cnt > 0 ? sum / cnt : 0.0;
                    double ro = Math.Pow(bestVal, rcw) * Math.Pow(maskScore, rmw);
                    if (double.IsNaN(ro)) throw new ArgumentException("Scores must not be NaN.", nameof(reorder));
                    reorder[q] = ro;
                    order[q] = q;
                }

                if (n > 1) HeapSortDescendingStable(ref reorder[0], order, n);

                for (int idx = 0; idx < n; idx++)
                {
                    int q = order[idx];
                    int label = labels[q];
                    bool thing = isThingClass[label];
                    if (!(classScores[q] > (thing ? thingThresh : stuffThresh))) continue;
                    int mOff = q * hw;
                    int newCount = 0;
                    for (int p = 0; p < hw; p++)
                    {
                        if (segmentMap[p] == 0 && Unsafe.Add(ref mRef, mOff + p) > objThresh) newCount++;
                    }

                    if (!(newCount > originalCount[q] * overlapThresh)) continue;
                    int writeId;
                    if (!thing && stuffSegment.TryGetValue(label, out int existing))
                    {
                        writeId = existing;
                    }
                    else
                    {
                        writeId = segments.Count + 1;
                        if (!thing) stuffSegment[label] = writeId;
                        segments.Add(new SegmentInfo(writeId, label, thing, classScores[q]));
                    }

                    for (int p = 0; p < hw; p++)
                    {
                        if (segmentMap[p] == 0 && Unsafe.Add(ref mRef, mOff + p) > objThresh) segmentMap[p] = writeId;
                    }
                }
            }
            else
            {
                float objThreshF = (float)objThresh;
                float thingThreshF = (float)thingThresh;
                float stuffThreshF = (float)stuffThresh;
                float rcwF = (float)rcw;
                float rmwF = (float)rmw;
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(classProbabilities.AsSpan()));
                ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(maskProbabilities.AsSpan()));
                for (int q = 0; q < n; q++)
                {
                    int cOff = q * kp1;
                    float bestVal = Unsafe.Add(ref cRef, cOff);
                    int bestIdx = 0;
                    for (int c = 1; c < k; c++)
                    {
                        float v = Unsafe.Add(ref cRef, cOff + c);
                        if (v > bestVal) { bestVal = v; bestIdx = c; }
                    }

                    classScores[q] = bestVal;
                    labels[q] = bestIdx;
                    int mOff = q * hw;
                    int cnt = 0;
                    double sum = 0.0;
                    bool sawNaN = false;
                    for (int p = 0; p < hw; p++)
                    {
                        float mv = Unsafe.Add(ref mRef, mOff + p);
                        if (mv > objThreshF) { cnt++; sum += mv; }
                        else if (float.IsNaN(mv)) sawNaN = true;
                    }

                    originalCount[q] = cnt;
                    float maskScore = sawNaN ? float.NaN : cnt > 0 ? (float)(sum / cnt) : 0.0f;
                    float ro = (float)Math.Pow(bestVal, rcwF) * (float)Math.Pow(maskScore, rmwF);
                    if (float.IsNaN(ro)) throw new ArgumentException("Scores must not be NaN.", nameof(reorder));
                    reorder[q] = ro;
                    order[q] = q;
                }

                if (n > 1) HeapSortDescendingStable(ref reorder[0], order, n);

                for (int idx = 0; idx < n; idx++)
                {
                    int q = order[idx];
                    int label = labels[q];
                    bool thing = isThingClass[label];
                    if (!((float)classScores[q] > (thing ? thingThreshF : stuffThreshF))) continue;
                    int mOff = q * hw;
                    int newCount = 0;
                    for (int p = 0; p < hw; p++)
                    {
                        if (segmentMap[p] == 0 && Unsafe.Add(ref mRef, mOff + p) > objThreshF) newCount++;
                    }

                    if (!(newCount > originalCount[q] * overlapThresh)) continue;
                    int writeId;
                    if (!thing && stuffSegment.TryGetValue(label, out int existing))
                    {
                        writeId = existing;
                    }
                    else
                    {
                        writeId = segments.Count + 1;
                        if (!thing) stuffSegment[label] = writeId;
                        segments.Add(new SegmentInfo(writeId, label, thing, classScores[q]));
                    }

                    for (int p = 0; p < hw; p++)
                    {
                        if (segmentMap[p] == 0 && Unsafe.Add(ref mRef, mOff + p) > objThreshF) segmentMap[p] = writeId;
                    }
                }
            }

            return AssembleDirect<T>(segmentMap, h, w, segments);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(labels);
            ArrayPool<int>.Shared.Return(originalCount);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(classScores);
            ArrayPool<double>.Shared.Return(reorder);
            ArrayPool<int>.Shared.Return(segmentMap);
        }
    }

    /// <summary>
    /// Mask2Former's panoptic inference (<c>panoptic_inference</c>), which ODISE uses: queries whose best class
    /// is not void and scores above the object-mask threshold are kept; each pixel goes to the kept query
    /// with the largest <c>score * maskProb</c>; a query becomes a segment when its share of its own mask
    /// (<c>maskProb &gt;= 0.5</c>) is at least the overlap threshold; stuff queries of one class merge.
    /// </summary>
    /// <param name="classProbabilities">Class probabilities <c>[N, K + 1]</c> (void last).</param>
    /// <param name="maskProbabilities">Sigmoid mask probabilities <c>[N, H, W]</c>.</param>
    /// <param name="isThingClass">Whether each of the K classes is a thing class.</param>
    /// <param name="objectMaskThreshold">Minimum class score of a kept query.</param>
    /// <param name="overlapThreshold">Minimum share of a query's own mask it must win.</param>
    internal static PanopticSegmentationResult<T> MergeMask2Former<T>(
        Tensor<T> classProbabilities, Tensor<T> maskProbabilities, bool[] isThingClass,
        double objectMaskThreshold, double overlapThreshold)
    {
        int n = maskProbabilities.Shape[0], h = maskProbabilities.Shape[1], w = maskProbabilities.Shape[2], hw = h * w;
        int k = classProbabilities.Shape[1] - 1;
        if (isThingClass.Length != k)
            throw new ArgumentException($"Expected {k} thing/stuff flags, got {isThingClass.Length}.", nameof(isThingClass));

        if (CanUseDirectCpuReal<T>() && IsDense(classProbabilities) && IsDense(maskProbabilities) && n > 0)
        {
            return MergeMask2FormerDirect(classProbabilities, maskProbabilities, isThingClass, objectMaskThreshold, overlapThreshold, n, k, h, w, hw);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var scores = engine.ReduceMax(classProbabilities, new[] { 1 }, false);   // [N], over K + 1
        var labelTensor = engine.TensorArgMax(classProbabilities, 1);            // [N]
        var notVoid = engine.TensorNotEquals(labelTensor, k).Cast<T>();
        var keep = engine.TensorMultiply(notVoid, engine.TensorGreaterThan(scores, ops.FromDouble(objectMaskThreshold)));
        var masks = engine.Reshape(maskProbabilities, new[] { n, hw });
        // Dropped queries get -1 so they never win the per-pixel argmax over kept queries.
        var weighted = engine.TensorAdd(
            engine.TensorMultiply(engine.TensorBroadcastTo(engine.Reshape(engine.TensorMultiply(scores, keep), new[] { n, 1 }), new[] { n, hw }), masks),
            engine.TensorBroadcastTo(engine.Reshape(engine.TensorSubtractScalar(keep, ops.One), new[] { n, 1 }), new[] { n, hw }));
        var owner = engine.TensorArgMax(weighted, 0);                              // [HW]
        var ownedOneHot = engine.TensorPermute(engine.TensorOneHot<int>(owner, n), new[] { 1, 0 }); // [N, HW]
        var ownMask = engine.TensorGreaterEqual(masks, Tensor<T>.CreateDefault(new[] { n, hw }, ops.FromDouble(0.5))).Cast<int>();
        var finalMask = engine.TensorMultiply(ownedOneHot, ownMask);
        int[] ownedArea = engine.ReduceSum(ownedOneHot, new[] { 1 }, false).ToArray();
        int[] originalArea = engine.ReduceSum(ownMask, new[] { 1 }, false).ToArray();
        int[] finalArea = engine.ReduceSum(finalMask, new[] { 1 }, false).ToArray();
        int[] kept = keep.Cast<int>().ToArray();
        int[] labels = labelTensor.ToArray();
        double[] confidence = scores.Cast<double>().ToArray();

        var segmentMap = new Tensor<int>(new[] { hw });
        var segments = new List<SegmentInfo>();
        var stuffSegment = new Dictionary<int, int>();
        for (int q = 0; q < n; q++)
        {
            if (kept[q] == 0) continue;
            if (ownedArea[q] <= 0 || originalArea[q] <= 0 || finalArea[q] <= 0) continue;
            if ((double)ownedArea[q] / originalArea[q] < overlapThreshold) continue;
            var queryMask = engine.Reshape(engine.TensorSlice(finalMask, new[] { q, 0 }, new[] { 1, hw }), new[] { hw });
            int label = labels[q];
            bool thing = isThingClass[label];
            if (!thing && stuffSegment.TryGetValue(label, out int existing))
            {
                segmentMap = engine.TensorAdd(segmentMap, engine.TensorMultiplyScalar(queryMask, existing));
                continue;
            }

            int id = segments.Count + 1;
            if (!thing) stuffSegment[label] = id;
            segmentMap = engine.TensorAdd(segmentMap, engine.TensorMultiplyScalar(queryMask, id));
            segments.Add(new SegmentInfo(id, label, thing, confidence[q]));
        }

        return Assemble<T>(segmentMap, h, w, segments);
    }

    private static PanopticSegmentationResult<T> MergeMask2FormerDirect<T>(
        Tensor<T> classProbabilities, Tensor<T> maskProbabilities, bool[] isThingClass,
        double objectMaskThreshold, double overlapThreshold, int n, int k, int h, int w, int hw)
    {
        int kp1 = k + 1;
        int[] labels = ArrayPool<int>.Shared.Rent(n);
        bool[] kept = ArrayPool<bool>.Shared.Rent(n);
        double[] confidence = ArrayPool<double>.Shared.Rent(n);
        int[] ownedArea = ArrayPool<int>.Shared.Rent(n);
        int[] originalArea = ArrayPool<int>.Shared.Rent(n);
        int[] finalArea = ArrayPool<int>.Shared.Rent(n);
        int[] queryToSeg = ArrayPool<int>.Shared.Rent(n);
        int[] owner = ArrayPool<int>.Shared.Rent(hw);
        double[] bestScore = ArrayPool<double>.Shared.Rent(hw);
        int[] segmentMap = ArrayPool<int>.Shared.Rent(hw);
        try
        {
            Array.Clear(ownedArea, 0, n);
            Array.Clear(originalArea, 0, n);
            Array.Clear(finalArea, 0, n);
            Array.Clear(queryToSeg, 0, n);
            Array.Clear(owner, 0, hw);
            for (int p = 0; p < hw; p++) bestScore[p] = double.NegativeInfinity;

            bool appliedDropped = false;
            if (typeof(T) == typeof(double))
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(classProbabilities.AsSpan()));
                ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(maskProbabilities.AsSpan()));
                for (int q = 0; q < n; q++)
                {
                    int cOff = q * kp1;
                    double bestVal = Unsafe.Add(ref cRef, cOff);
                    int bestIdx = 0;
                    for (int c = 1; c < kp1; c++)
                    {
                        double v = Unsafe.Add(ref cRef, cOff + c);
                        if (v > bestVal) { bestVal = v; bestIdx = c; }
                    }

                    confidence[q] = bestVal;
                    labels[q] = bestIdx;
                    bool isKept = bestIdx != k && bestVal > objectMaskThreshold;
                    kept[q] = isKept;

                    int mOff = q * hw;
                    if (isKept)
                    {
                        int orig = 0;
                        for (int p = 0; p < hw; p++)
                        {
                            double mv = Unsafe.Add(ref mRef, mOff + p);
                            if (mv >= 0.5) orig++;
                            double wv = bestVal * mv;
                            if (wv > bestScore[p]) { bestScore[p] = wv; owner[p] = q; }
                        }

                        originalArea[q] = orig;
                    }
                    else if (!appliedDropped)
                    {
                        appliedDropped = true;
                        for (int p = 0; p < hw; p++)
                        {
                            if (-1.0 > bestScore[p]) { bestScore[p] = -1.0; owner[p] = q; }
                        }
                    }
                }

                for (int p = 0; p < hw; p++)
                {
                    int o = owner[p];
                    ownedArea[o]++;
                    if (Unsafe.Add(ref mRef, o * hw + p) >= 0.5) finalArea[o]++;
                }
            }
            else
            {
                float threshF = (float)objectMaskThreshold;
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(classProbabilities.AsSpan()));
                ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(maskProbabilities.AsSpan()));
                for (int q = 0; q < n; q++)
                {
                    int cOff = q * kp1;
                    float bestVal = Unsafe.Add(ref cRef, cOff);
                    int bestIdx = 0;
                    for (int c = 1; c < kp1; c++)
                    {
                        float v = Unsafe.Add(ref cRef, cOff + c);
                        if (v > bestVal) { bestVal = v; bestIdx = c; }
                    }

                    confidence[q] = bestVal;
                    labels[q] = bestIdx;
                    bool isKept = bestIdx != k && bestVal > threshF;
                    kept[q] = isKept;

                    int mOff = q * hw;
                    if (isKept)
                    {
                        int orig = 0;
                        for (int p = 0; p < hw; p++)
                        {
                            float mv = Unsafe.Add(ref mRef, mOff + p);
                            if (mv >= 0.5f) orig++;
                            float wv = bestVal * mv;
                            if (wv > bestScore[p]) { bestScore[p] = wv; owner[p] = q; }
                        }

                        originalArea[q] = orig;
                    }
                    else if (!appliedDropped)
                    {
                        appliedDropped = true;
                        for (int p = 0; p < hw; p++)
                        {
                            if (-1.0 > bestScore[p]) { bestScore[p] = -1.0; owner[p] = q; }
                        }
                    }
                }

                for (int p = 0; p < hw; p++)
                {
                    int o = owner[p];
                    ownedArea[o]++;
                    if (Unsafe.Add(ref mRef, o * hw + p) >= 0.5f) finalArea[o]++;
                }
            }

            var segments = new List<SegmentInfo>();
            var stuffSegment = new Dictionary<int, int>();
            for (int q = 0; q < n; q++)
            {
                if (!kept[q]) continue;
                if (ownedArea[q] <= 0 || originalArea[q] <= 0 || finalArea[q] <= 0) continue;
                if ((double)ownedArea[q] / originalArea[q] < overlapThreshold) continue;
                int label = labels[q];
                bool thing = isThingClass[label];
                if (!thing && stuffSegment.TryGetValue(label, out int existing))
                {
                    queryToSeg[q] = existing;
                    continue;
                }

                int id = segments.Count + 1;
                if (!thing) stuffSegment[label] = id;
                queryToSeg[q] = id;
                segments.Add(new SegmentInfo(id, label, thing, confidence[q]));
            }

            if (typeof(T) == typeof(double))
            {
                ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(maskProbabilities.AsSpan()));
                for (int p = 0; p < hw; p++)
                {
                    int o = owner[p];
                    int segId = queryToSeg[o];
                    segmentMap[p] = segId != 0 && Unsafe.Add(ref mRef, o * hw + p) >= 0.5 ? segId : 0;
                }
            }
            else
            {
                ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(maskProbabilities.AsSpan()));
                for (int p = 0; p < hw; p++)
                {
                    int o = owner[p];
                    int segId = queryToSeg[o];
                    segmentMap[p] = segId != 0 && Unsafe.Add(ref mRef, o * hw + p) >= 0.5f ? segId : 0;
                }
            }

            return AssembleDirect<T>(segmentMap, h, w, segments);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(labels);
            ArrayPool<bool>.Shared.Return(kept);
            ArrayPool<double>.Shared.Return(confidence);
            ArrayPool<int>.Shared.Return(ownedArea);
            ArrayPool<int>.Shared.Return(originalArea);
            ArrayPool<int>.Shared.Return(finalArea);
            ArrayPool<int>.Shared.Return(queryToSeg);
            ArrayPool<int>.Shared.Return(owner);
            ArrayPool<double>.Shared.Return(bestScore);
            ArrayPool<int>.Shared.Return(segmentMap);
        }
    }

    /// <summary>
    /// Panoptic FPN's combine step (Kirillov et al. 2019; detectron2 <c>combine_semantic_and_instance_outputs</c>),
    /// the inference merge of the Panoptic Cascade Mask R-CNN that CUPS trains: instances are pasted by
    /// descending score while their score reaches the instance threshold and at most <c>overlap</c> of each
    /// instance is already claimed; then every stuff class of the semantic map whose unclaimed area reaches
    /// the stuff-area threshold becomes one segment.
    /// </summary>
    /// <param name="semanticLabels">Semantic class map <c>[HW]</c> (int).</param>
    /// <param name="semanticProbabilities">Class probabilities <c>[K, HW]</c>; a stuff segment's confidence is
    /// the mean probability of its class over the segment.</param>
    /// <param name="instanceMasks">Binary instance masks <c>[M, HW]</c> (int).</param>
    /// <param name="instanceClasses">Class of each instance.</param>
    /// <param name="instanceScores">Score of each instance <c>[M]</c>.</param>
    /// <param name="isThingClass">Whether each class is a thing class.</param>
    /// <param name="height">Map height.</param>
    /// <param name="width">Map width.</param>
    /// <param name="settings">Thresholds; <see cref="PanopticFpnSettings.StuffAreaThreshold"/> is counted
    /// in input-resolution pixels, so each map pixel counts as <paramref name="pixelArea"/> of them.</param>
    /// <param name="pixelArea">Input pixels covered by one map pixel.</param>
    internal static PanopticSegmentationResult<T> MergePanopticFpn<T>(
        Tensor<int> semanticLabels, Tensor<T> semanticProbabilities, Tensor<int> instanceMasks, int[] instanceClasses,
        Tensor<T> instanceScores, bool[] isThingClass, int height, int width, PanopticFpnSettings settings, double pixelArea)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(semanticLabels) && IsDense(semanticProbabilities)
            && IsDense(instanceMasks) && IsDense(instanceScores))
        {
            return MergePanopticFpnDirect(semanticLabels, semanticProbabilities, instanceMasks, instanceClasses,
                instanceScores, isThingClass, height, width, settings, pixelArea);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = instanceClasses.Length, hw = height * width;
        var segmentMap = new Tensor<int>(new[] { hw });
        var segments = new List<SegmentInfo>();

        if (m > 0)
        {
            int[] order = DescendingOrder(instanceScores);
            int[] passes = engine.TensorGreaterEqual(
                instanceScores, Tensor<T>.CreateDefault(new[] { m }, ops.FromDouble(settings.InstanceScoreThreshold))).Cast<int>().ToArray();
            double[] confidence = instanceScores.Cast<double>().ToArray();
            int[] area = engine.ReduceSum(instanceMasks, new[] { 1 }, false).ToArray();
            foreach (int i in order)
            {
                if (passes[i] == 0) break;
                if (area[i] == 0) continue;
                var mask = engine.Reshape(engine.TensorSlice(instanceMasks, new[] { i, 0 }, new[] { 1, hw }), new[] { hw });
                var free = engine.TensorEquals(segmentMap, 0);
                int intersect = area[i] - engine.TensorSum(engine.TensorMultiply(mask, free));
                if ((double)intersect / area[i] > settings.OverlapThreshold) continue;
                var newMask = engine.TensorMultiply(mask, free);
                int id = segments.Count + 1;
                segmentMap = engine.TensorAdd(segmentMap, engine.TensorMultiplyScalar(newMask, id));
                segments.Add(new SegmentInfo(id, instanceClasses[i], true, confidence[i]));
            }
        }

        int numClasses = isThingClass.Length;
        var unclaimed = engine.TensorEquals(segmentMap, 0);
        // Unclaimed pixels keep their class; claimed pixels move to an extra bin that is never read.
        var binned = engine.TensorAdd(
            engine.TensorMultiply(semanticLabels, unclaimed),
            engine.TensorMultiplyScalar(engine.ScalarMinusTensor(1, unclaimed), numClasses));
        var areaTensor = engine.TensorBinCount(binned, numClasses + 1);
        int[] stuffArea = areaTensor.ToArray();
        // Mean probability of each class over its unclaimed pixels, summed in double: a per-class sum in Half stops
        // growing near 2048 and overflows past 65504 (see MeanOverMask). The confidence is reported as a double.
        var ownProbability = engine.TensorGatherClassValues(
            engine.TensorPermute(semanticProbabilities, new[] { 1, 0 }), semanticLabels.Cast<T>()).Cast<double>();
        var probabilitySums = engine.TensorScatterAdd(
            new Tensor<double>(new[] { numClasses + 1 }), binned, engine.TensorMultiply(ownProbability, unclaimed.Cast<double>()), 0);
        double[] stuffConfidence = engine.TensorDivide(
            probabilitySums, engine.TensorClampMin(areaTensor, 1).Cast<double>()).ToArray();
        for (int cls = 0; cls < numClasses; cls++)
        {
            if (isThingClass[cls] || stuffArea[cls] == 0) continue;
            if (stuffArea[cls] * pixelArea < settings.StuffAreaThreshold) continue;
            var mask = engine.TensorMultiply(engine.TensorEquals(semanticLabels, cls), unclaimed);
            int id = segments.Count + 1;
            segmentMap = engine.TensorAdd(segmentMap, engine.TensorMultiplyScalar(mask, id));
            segments.Add(new SegmentInfo(id, cls, false, stuffConfidence[cls]));
        }

        return Assemble<T>(segmentMap, height, width, segments);
    }

    private static PanopticSegmentationResult<T> MergePanopticFpnDirect<T>(
        Tensor<int> semanticLabels, Tensor<T> semanticProbabilities, Tensor<int> instanceMasks, int[] instanceClasses,
        Tensor<T> instanceScores, bool[] isThingClass, int height, int width, PanopticFpnSettings settings, double pixelArea)
    {
        int m = instanceClasses.Length;
        int hw = height * width;
        int numClasses = isThingClass.Length;
        int[] segmentMap = ArrayPool<int>.Shared.Rent(hw);
        int[] stuffArea = ArrayPool<int>.Shared.Rent(numClasses + 1);
        int[] classToSeg = ArrayPool<int>.Shared.Rent(numClasses + 1);
        double[] probSums = ArrayPool<double>.Shared.Rent(numClasses + 1);
        try
        {
            Array.Clear(segmentMap, 0, hw);
            Array.Clear(stuffArea, 0, numClasses + 1);
            Array.Clear(classToSeg, 0, numClasses + 1);
            Array.Clear(probSums, 0, numClasses + 1);
            var segments = new List<SegmentInfo>();

            if (m > 0)
            {
                int[] order = DescendingOrder(instanceScores);
                ref int imRef = ref MemoryMarshal.GetReference(instanceMasks.AsSpan());
                if (typeof(T) == typeof(double))
                {
                    ref double isRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(instanceScores.AsSpan()));
                    double scoreThresh = settings.InstanceScoreThreshold;
                    for (int idx = 0; idx < m; idx++)
                    {
                        int i = order[idx];
                        double sc = Unsafe.Add(ref isRef, i);
                        if (sc < scoreThresh) break;
                        int mOff = i * hw;
                        int area = 0;
                        int freeSum = 0;
                        for (int p = 0; p < hw; p++)
                        {
                            int mv = Unsafe.Add(ref imRef, mOff + p);
                            area += mv;
                            if (segmentMap[p] == 0) freeSum += mv;
                        }

                        if (area == 0) continue;
                        if ((double)(area - freeSum) / area > settings.OverlapThreshold) continue;
                        int id = segments.Count + 1;
                        for (int p = 0; p < hw; p++)
                        {
                            if (segmentMap[p] == 0) segmentMap[p] = Unsafe.Add(ref imRef, mOff + p) * id;
                        }

                        segments.Add(new SegmentInfo(id, instanceClasses[i], true, sc));
                    }
                }
                else
                {
                    ref float isRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(instanceScores.AsSpan()));
                    float scoreThresh = (float)settings.InstanceScoreThreshold;
                    for (int idx = 0; idx < m; idx++)
                    {
                        int i = order[idx];
                        float sc = Unsafe.Add(ref isRef, i);
                        if (sc < scoreThresh) break;
                        int mOff = i * hw;
                        int area = 0;
                        int freeSum = 0;
                        for (int p = 0; p < hw; p++)
                        {
                            int mv = Unsafe.Add(ref imRef, mOff + p);
                            area += mv;
                            if (segmentMap[p] == 0) freeSum += mv;
                        }

                        if (area == 0) continue;
                        if ((double)(area - freeSum) / area > settings.OverlapThreshold) continue;
                        int id = segments.Count + 1;
                        for (int p = 0; p < hw; p++)
                        {
                            if (segmentMap[p] == 0) segmentMap[p] = Unsafe.Add(ref imRef, mOff + p) * id;
                        }

                        segments.Add(new SegmentInfo(id, instanceClasses[i], true, sc));
                    }
                }
            }

            ref int slRef = ref MemoryMarshal.GetReference(semanticLabels.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double spRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(semanticProbabilities.AsSpan()));
                for (int p = 0; p < hw; p++)
                {
                    if (segmentMap[p] == 0)
                    {
                        int cls = Unsafe.Add(ref slRef, p);
                        if ((uint)cls < (uint)numClasses)
                        {
                            stuffArea[cls]++;
                            probSums[cls] += Unsafe.Add(ref spRef, cls * hw + p);
                        }
                    }
                }
            }
            else
            {
                ref float spRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(semanticProbabilities.AsSpan()));
                for (int p = 0; p < hw; p++)
                {
                    if (segmentMap[p] == 0)
                    {
                        int cls = Unsafe.Add(ref slRef, p);
                        if ((uint)cls < (uint)numClasses)
                        {
                            stuffArea[cls]++;
                            probSums[cls] += Unsafe.Add(ref spRef, cls * hw + p);
                        }
                    }
                }
            }

            bool anyStuff = false;
            for (int cls = 0; cls < numClasses; cls++)
            {
                if (isThingClass[cls] || stuffArea[cls] == 0) continue;
                if (stuffArea[cls] * pixelArea < settings.StuffAreaThreshold) continue;
                int id = segments.Count + 1;
                classToSeg[cls] = id;
                anyStuff = true;
                segments.Add(new SegmentInfo(id, cls, false, probSums[cls] / stuffArea[cls]));
            }

            if (anyStuff)
            {
                for (int p = 0; p < hw; p++)
                {
                    if (segmentMap[p] == 0)
                    {
                        int cls = Unsafe.Add(ref slRef, p);
                        if ((uint)cls < (uint)numClasses)
                        {
                            int id = classToSeg[cls];
                            if (id != 0) segmentMap[p] = id;
                        }
                    }
                }
            }

            return AssembleDirect<T>(segmentMap, height, width, segments);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(segmentMap);
            ArrayPool<int>.Shared.Return(stuffArea);
            ArrayPool<int>.Shared.Return(classToSeg);
            ArrayPool<double>.Shared.Return(probSums);
        }
    }

    /// <summary>
    /// Builds the result maps from a segment-id map (<c>0</c> = void): <c>SemanticMap</c> holds the class (or
    /// <c>-1</c> on void pixels), <c>InstanceMap</c> the segment id of thing segments (<c>0</c> for stuff and
    /// void), and <c>PanopticMap</c> <c>classId * 1000 + instanceId</c> (<c>-1</c> on void).
    /// </summary>
    internal static PanopticSegmentationResult<T> Assemble<T>(Tensor<int> segmentMap, int height, int width, List<SegmentInfo> segments)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(segmentMap) && segmentMap.Length == height * width)
        {
            int hw = height * width;
            int[] mapBuf = ArrayPool<int>.Shared.Rent(hw);
            try
            {
                segmentMap.AsSpan().CopyTo(mapBuf.AsSpan(0, hw));
                return AssembleDirect<T>(mapBuf, height, width, segments);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(mapBuf);
            }
        }

        var engine = AiDotNetEngine.Current;
        int s = segments.Count;
        var semantic = new int[s + 1];
        var instance = new int[s + 1];
        var panoptic = new int[s + 1];
        semantic[0] = -1;
        panoptic[0] = -1;
        foreach (var segment in segments)
        {
            int instanceId = segment.IsThing ? segment.SegmentId : 0;
            semantic[segment.SegmentId] = segment.ClassId;
            instance[segment.SegmentId] = instanceId;
            panoptic[segment.SegmentId] = segment.ClassId * 1000 + instanceId;
        }

        Tensor<T> Lookup(int[] table) => engine.Reshape(
            engine.TensorIndexSelect(new Tensor<int>(table, new[] { s + 1 }), segmentMap, 0).Cast<T>(),
            new[] { height, width });

        int[] areas = engine.TensorBinCount(segmentMap, s + 1).ToArray();
        var result = new List<PanopticSegment<T>>(s);
        foreach (var segment in segments)
        {
            result.Add(new PanopticSegment<T>
            {
                SegmentId = segment.SegmentId,
                ClassId = segment.ClassId,
                IsThing = segment.IsThing,
                Confidence = segment.Confidence,
                Area = areas[segment.SegmentId],
                Mask = engine.Reshape(engine.TensorEquals(segmentMap, segment.SegmentId).Cast<T>(), new[] { height, width }),
            });
        }

        return new PanopticSegmentationResult<T>
        {
            SemanticMap = Lookup(semantic),
            InstanceMap = Lookup(instance),
            PanopticMap = Lookup(panoptic),
            Segments = result,
        };
    }

    private static PanopticSegmentationResult<T> AssembleDirect<T>(int[] segmentMap, int height, int width, List<SegmentInfo> segments)
    {
        int hw = height * width;
        int s = segments.Count;
        var semanticMap = new Tensor<T>(new[] { height, width });
        var instanceMap = new Tensor<T>(new[] { height, width });
        var panopticMap = new Tensor<T>(new[] { height, width });

        var masks = new Tensor<T>[s];
        int[] semanticLut = ArrayPool<int>.Shared.Rent(s + 1);
        int[] instanceLut = ArrayPool<int>.Shared.Rent(s + 1);
        int[] panopticLut = ArrayPool<int>.Shared.Rent(s + 1);
        int[] idToIndex = ArrayPool<int>.Shared.Rent(s + 1);
        int[] areas = ArrayPool<int>.Shared.Rent(s + 1);
        try
        {
            Array.Clear(semanticLut, 0, s + 1);
            Array.Clear(instanceLut, 0, s + 1);
            Array.Clear(panopticLut, 0, s + 1);
            Array.Clear(areas, 0, s + 1);
            for (int i = 0; i <= s; i++) idToIndex[i] = -1;
            semanticLut[0] = -1;
            panopticLut[0] = -1;

            for (int i = 0; i < s; i++)
            {
                var seg = segments[i];
                int instanceId = seg.IsThing ? seg.SegmentId : 0;
                semanticLut[seg.SegmentId] = seg.ClassId;
                instanceLut[seg.SegmentId] = instanceId;
                panopticLut[seg.SegmentId] = seg.ClassId * 1000 + instanceId;
                idToIndex[seg.SegmentId] = i;
                masks[i] = new Tensor<T>(new[] { height, width });
            }

            if (typeof(T) == typeof(double))
            {
                ref double semRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(semanticMap.AsWritableSpan()));
                ref double instRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(instanceMap.AsWritableSpan()));
                ref double panRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(panopticMap.AsWritableSpan()));
                for (int p = 0; p < hw; p++)
                {
                    int segId = segmentMap[p];
                    areas[segId]++;
                    Unsafe.Add(ref semRef, p) = semanticLut[segId];
                    Unsafe.Add(ref instRef, p) = instanceLut[segId];
                    Unsafe.Add(ref panRef, p) = panopticLut[segId];
                    int mIdx = idToIndex[segId];
                    if (mIdx >= 0)
                    {
                        Unsafe.As<T, double>(ref Unsafe.Add(ref MemoryMarshal.GetReference(masks[mIdx].AsWritableSpan()), p)) = 1.0;
                    }
                }
            }
            else
            {
                ref float semRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(semanticMap.AsWritableSpan()));
                ref float instRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(instanceMap.AsWritableSpan()));
                ref float panRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(panopticMap.AsWritableSpan()));
                for (int p = 0; p < hw; p++)
                {
                    int segId = segmentMap[p];
                    areas[segId]++;
                    Unsafe.Add(ref semRef, p) = semanticLut[segId];
                    Unsafe.Add(ref instRef, p) = instanceLut[segId];
                    Unsafe.Add(ref panRef, p) = panopticLut[segId];
                    int mIdx = idToIndex[segId];
                    if (mIdx >= 0)
                    {
                        Unsafe.As<T, float>(ref Unsafe.Add(ref MemoryMarshal.GetReference(masks[mIdx].AsWritableSpan()), p)) = 1.0f;
                    }
                }
            }

            var result = new List<PanopticSegment<T>>(s);
            for (int i = 0; i < s; i++)
            {
                var seg = segments[i];
                result.Add(new PanopticSegment<T>
                {
                    SegmentId = seg.SegmentId,
                    ClassId = seg.ClassId,
                    IsThing = seg.IsThing,
                    Confidence = seg.Confidence,
                    Area = areas[seg.SegmentId],
                    Mask = masks[i],
                });
            }

            return new PanopticSegmentationResult<T>
            {
                SemanticMap = semanticMap,
                InstanceMap = instanceMap,
                PanopticMap = panopticMap,
                Segments = result,
            };
        }
        finally
        {
            ArrayPool<int>.Shared.Return(semanticLut);
            ArrayPool<int>.Shared.Return(instanceLut);
            ArrayPool<int>.Shared.Return(panopticLut);
            ArrayPool<int>.Shared.Return(idToIndex);
            ArrayPool<int>.Shared.Return(areas);
        }
    }

    /// <summary>A 0/1 lookup table <c>[K]</c> of <paramref name="flags"/>.</summary>
    internal static Tensor<T> BoolTable<T>(bool[] flags)
    {
        if (CanUseDirectCpuReal<T>())
        {
            int len = flags.Length;
            var result = new Tensor<T>(new[] { len });
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < len; i++) Unsafe.Add(ref dRef, i) = flags[i] ? 1.0 : 0.0;
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < len; i++) Unsafe.Add(ref dRef, i) = flags[i] ? 1.0f : 0.0f;
            }

            return result;
        }

        var values = new int[flags.Length];
        for (int i = 0; i < flags.Length; i++) values[i] = flags[i] ? 1 : 0;
        return new Tensor<int>(values, new[] { flags.Length }).Cast<T>();
    }

    /// <summary>One panoptic segment before the result maps are built.</summary>
    internal readonly struct SegmentInfo
    {
        internal SegmentInfo(int segmentId, int classId, bool isThing, double confidence)
        {
            SegmentId = segmentId;
            ClassId = classId;
            IsThing = isThing;
            Confidence = confidence;
        }

        internal int SegmentId { get; }
        internal int ClassId { get; }
        internal bool IsThing { get; }
        internal double Confidence { get; }
    }
}

/// <summary>Thresholds of kMaX-DeepLab's panoptic post-processing.</summary>
internal readonly struct KMaXPanopticSettings
{
    internal KMaXPanopticSettings(double classThresholdThing, double classThresholdStuff, double objectMaskThreshold,
        double overlapThreshold, double reorderClassWeight, double reorderMaskWeight)
    {
        ClassThresholdThing = classThresholdThing;
        ClassThresholdStuff = classThresholdStuff;
        ObjectMaskThreshold = objectMaskThreshold;
        OverlapThreshold = overlapThreshold;
        ReorderClassWeight = reorderClassWeight;
        ReorderMaskWeight = reorderMaskWeight;
    }

    internal double ClassThresholdThing { get; }
    internal double ClassThresholdStuff { get; }
    internal double ObjectMaskThreshold { get; }
    internal double OverlapThreshold { get; }
    internal double ReorderClassWeight { get; }
    internal double ReorderMaskWeight { get; }
}

/// <summary>Thresholds of Panoptic FPN's semantic-plus-instance combine step.</summary>
internal readonly struct PanopticFpnSettings
{
    internal PanopticFpnSettings(double instanceScoreThreshold, double overlapThreshold, double stuffAreaThreshold)
    {
        InstanceScoreThreshold = instanceScoreThreshold;
        OverlapThreshold = overlapThreshold;
        StuffAreaThreshold = stuffAreaThreshold;
    }

    internal double InstanceScoreThreshold { get; }
    internal double OverlapThreshold { get; }
    internal double StuffAreaThreshold { get; }
}
