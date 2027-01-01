using System.Buffers;
using System.Runtime.CompilerServices;
using SysVector = System.Numerics.Vector;
using VecDouble = System.Numerics.Vector<double>;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection;

/// <summary>
/// Whole-array engine helpers shared by the feature selectors (column statistics, rank transforms and
/// class-wise moments), generic in <typeparamref name="T"/> and free of per-element loops.
/// </summary>
internal static class SelectorTensorOps
{
    private const double InvLn2 = 1.4426950408889634;
    private const double InvSqrt2 = 0.70710678118654752;

    private static bool IsDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;
    /// <summary>Column medians of an [n, p] tensor (mean of the two middle values for even n), as [p].</summary>
    public static Tensor<T> ColumnMedian<T>(Tensor<T> x, bool keepDims = false) =>
        AiDotNetEngine.Current.TensorQuantile(x, 0.5, 0, keepDims, QuantileInterpolation.Linear);

    /// <summary>Column median absolute deviation (unscaled, scipy <c>median_abs_deviation(scale=1)</c>), as [p].</summary>
    public static Tensor<T> ColumnMedianAbsoluteDeviation<T>(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var deviations = engine.TensorAbs(engine.TensorSubtract(x, ColumnMedian(x, keepDims: true)));
        return ColumnMedian(deviations);
    }

    /// <summary>
    /// Power spectrum <c>|DFT_k|^2</c>, k = 0 .. w/2, of every column of a [w, m] tensor by the direct DFT
    /// (angle <c>2 pi k i / w</c>), as [w/2 + 1, m].
    /// </summary>
    public static Tensor<T> DftPower<T>(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int w = x.Shape[0];
        int bins = w / 2 + 1;
        var angle = engine.TensorMultiplyScalar(
            engine.TensorOuter(engine.TensorArange<T>(0, bins, 1), engine.TensorArange<T>(0, w, 1)),
            ops.FromDouble(2 * Math.PI / w));
        var re = engine.TensorMatMul(engine.TensorCos(angle), x);
        var im = engine.TensorMatMul(engine.TensorSin(angle), x);
        return engine.TensorAdd(engine.TensorMultiply(re, re), engine.TensorMultiply(im, im));
    }

    /// <summary>
    /// Shannon entropy in bits of each column of a non-negative [k, m] tensor after normalising the column to sum
    /// to 1, counting only probabilities above <paramref name="minProbability"/>; a column whose total is not above
    /// <paramref name="minTotal"/> scores 0. Returns [m].
    /// </summary>
    public static Tensor<T> ColumnEntropyBits<T>(Tensor<T> weights, double minTotal, double minProbability)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(weights) && weights.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int k = weights.Shape[0];
            int m = weights.Shape[1];
            var result = new Tensor<T>(new[] { m });
            if (k == 0 || m == 0)
                return result;

            var buf = ArrayPool<double>.Shared.Rent(m * 2);
            try
            {
                Array.Clear(buf, 0, m * 2);
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(weights.AsSpan()));
                    for (int i = 0; i < k; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                            buf[j] += Unsafe.Add(ref src, off + j);
                    }

                    for (int i = 0; i < k; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                        {
                            double tot = buf[j];
                            if (tot > minTotal)
                            {
                                double pr = Unsafe.Add(ref src, off + j) / tot;
                                if (pr > minProbability)
                                    buf[m + j] -= pr * Math.Log(pr) * InvLn2;
                            }
                        }
                    }

                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int j = 0; j < m; j++)
                        Unsafe.Add(ref dst, j) = buf[j] > minTotal ? buf[m + j] : 0.0;
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(weights.AsSpan()));
                    for (int i = 0; i < k; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                            buf[j] += Unsafe.Add(ref src, off + j);
                    }

                    for (int i = 0; i < k; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                        {
                            double tot = buf[j];
                            if (tot > minTotal)
                            {
                                double pr = Unsafe.Add(ref src, off + j) / tot;
                                if (pr > minProbability)
                                    buf[m + j] -= pr * Math.Log(pr) * InvLn2;
                            }
                        }
                    }

                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int j = 0; j < m; j++)
                        Unsafe.Add(ref dst, j) = buf[j] > minTotal ? (float)buf[m + j] : 0.0f;
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(buf);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var total = engine.ReduceSum(weights, new[] { 0 }, true);
        var probability = engine.TensorDivide(weights, total);
        var counted = engine.TensorGreaterThan(probability, PreprocessingTensorOps.Tolerance<T>(minProbability));
        var zeros = PreprocessingTensorOps.Filled(weights.Shape.ToArray(), ops.Zero);
        var terms = engine.TensorWhere(counted, engine.TensorMultiply(probability, engine.TensorLog2(probability)), zeros);
        var entropy = engine.TensorNegate(engine.ReduceSum(terms, new[] { 0 }, false));
        var valid = engine.TensorGreaterThan(engine.Reshape(total, new[] { total.Length }), PreprocessingTensorOps.Tolerance<T>(minTotal));
        return engine.TensorWhere(valid, entropy, PreprocessingTensorOps.Filled(new[] { total.Length }, ops.Zero));
    }

    /// <summary>
    /// Squared DFT magnitude <c>|sum_i x_i e^(-2 pi f i)|^2</c> of every column of an [n, m] tensor at each
    /// frequency of <paramref name="frequencies"/> (cycles per sample, shape [f]), as [f, m].
    /// </summary>
    public static Tensor<T> FrequencyPower<T>(Tensor<T> x, Tensor<T> frequencies)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        var angle = engine.TensorMultiplyScalar(
            engine.TensorOuter(frequencies, engine.TensorArange<T>(0, n, 1)), ops.FromDouble(2 * Math.PI));
        var re = engine.TensorMatMul(engine.TensorCos(angle), x);
        var im = engine.TensorMatMul(engine.TensorSin(angle), x);
        return engine.TensorAdd(engine.TensorMultiply(re, re), engine.TensorMultiply(im, im));
    }

    /// <summary>Column sums of squares of an [n, m] tensor, as [m].</summary>
    public static Tensor<T> ColumnSumOfSquares<T>(Tensor<T> x)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int m = x.Shape[1];
            var result = new Tensor<T>(new[] { m });
            if (n == 0 || m == 0)
                return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int off = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        double v = Unsafe.Add(ref src, off + j);
                        Unsafe.Add(ref dst, j) += v * v;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int off = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        float v = Unsafe.Add(ref src, off + j);
                        Unsafe.Add(ref dst, j) += v * v;
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        return engine.ReduceSum(engine.TensorMultiply(x, x), new[] { 0 }, false);
    }

    /// <summary>
    /// Column sums of squares of an [n, m] tensor divided by <paramref name="divisor"/>, as [m]. Half and BFloat16
    /// are summed in float and converted once: the sum of squares passes Half's 65504 (1,000 rows of magnitude 10)
    /// while the mean itself still fits, and a running sum in Half stops growing at 2048.
    /// </summary>
    public static Tensor<T> ColumnMeanOfSquares<T>(Tensor<T> x, int divisor)
    {
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return ColumnMeanOfSquares(x.Cast<float>(), divisor).Cast<T>();

        var ops = MathHelper.GetNumericOperations<T>();
        return AiDotNetEngine.Current.TensorDivideScalar(ColumnSumOfSquares(x), ops.FromDouble(divisor));
    }

    /// <summary>
    /// The population covariance <c>X'X / n</c> of the centred columns of an [n, m] tensor, as [m, m], widened as
    /// <see cref="ColumnMeanOfSquares{T}"/> is.
    /// </summary>
    public static Tensor<T> CenteredCovariance<T>(Tensor<T> centered)
    {
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return CenteredCovariance(centered.Cast<float>()).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        return engine.TensorDivideScalar(
            engine.TensorMatMul(engine.TensorTranspose(centered), centered), ops.FromDouble(centered.Shape[0]));
    }

    /// <summary>
    /// Lag means <c>sum_{i &lt; n - lag} x[i, j] * x[i + lag, j] / (n - lag)</c> of every column of an [n, m] tensor,
    /// as [m], widened as <see cref="ColumnMeanOfSquares{T}"/> is.
    /// </summary>
    public static Tensor<T> LagMeans<T>(Tensor<T> x, int lag)
    {
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return LagMeans(x.Cast<float>(), lag).Cast<T>();

        var ops = MathHelper.GetNumericOperations<T>();
        return AiDotNetEngine.Current.TensorDivideScalar(LagProducts(x, lag), ops.FromDouble(x.Shape[0] - lag));
    }

    /// <summary>
    /// <see cref="FrequencyPower{T}"/> divided by n^2, widened as <see cref="ColumnMeanOfSquares{T}"/> is: the power
    /// itself reaches n^2 times the squared amplitude.
    /// </summary>
    public static Tensor<T> FrequencyPowerPerSquaredLength<T>(Tensor<T> x, Tensor<T> frequencies)
    {
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return FrequencyPowerPerSquaredLength(x.Cast<float>(), frequencies.Cast<float>()).Cast<T>();

        var ops = MathHelper.GetNumericOperations<T>();
        double n = x.Shape[0];
        return AiDotNetEngine.Current.TensorDivideScalar(FrequencyPower(x, frequencies), ops.FromDouble(n * n));
    }

    /// <summary>Column sample variances (divisor n - 1) of an [n, m] tensor, as [m].</summary>
    public static Tensor<T> ColumnSampleVariance<T>(Tensor<T> x)
    {
        if (typeof(T) == typeof(double) && IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2 && x.Shape[0] > 1 && x.Shape[1] > 0)
            return ColumnVarianceDouble<T>(x, x.Shape[0] - 1);
        return ColumnMeanOfSquares(FilterStatisticTensorOps.CenterColumns(x), x.Shape[0] - 1);
    }

    /// <summary>Column population variances (divisor n) of an [n, m] tensor, as [m].</summary>
    public static Tensor<T> ColumnVariance<T>(Tensor<T> x)
    {
        if (typeof(T) == typeof(double) && IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2 && x.Shape[0] > 0 && x.Shape[1] > 0)
            return ColumnVarianceDouble<T>(x, x.Shape[0]);
        return ColumnMeanOfSquares(FilterStatisticTensorOps.CenterColumns(x), x.Shape[0]);
    }

    private static Tensor<T> ColumnVarianceDouble<T>(Tensor<T> x, int divisor)
    {
        int n = x.Shape[0];
        int m = x.Shape[1];
        var result = new Tensor<T>(new[] { m });
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        int simdWidth = System.Numerics.Vector<double>.Count;

        double[] means = System.Buffers.ArrayPool<double>.Shared.Rent(m);
        try
        {
            Array.Clear(means, 0, m);
            ref double mRef = ref means[0];
            for (int r = 0; r < n; r++)
            {
                int rowOff = r * m;
                int j = 0;
                for (; j <= m - simdWidth; j += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                    var mv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)), mv + xv);
                }
                for (; j < m; j++)
                    Unsafe.Add(ref mRef, j) += Unsafe.Add(ref src, rowOff + j);
            }

            double invN = 1.0 / n;
            for (int j = 0; j < m; j++)
                Unsafe.Add(ref mRef, j) *= invN;

            for (int r = 0; r < n; r++)
            {
                int rowOff = r * m;
                int j = 0;
                for (; j <= m - simdWidth; j += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                    var mv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                    var d = xv - mv;
                    var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, j)), vv + d * d);
                }
                for (; j < m; j++)
                {
                    double d = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref mRef, j);
                    Unsafe.Add(ref dst, j) += d * d;
                }
            }

            double invDiv = 1.0 / divisor;
            for (int j = 0; j < m; j++)
                Unsafe.Add(ref dst, j) *= invDiv;

            return result;
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(means);
        }
    }

    /// <summary>
    /// Lag products <c>sum_{i &lt; n - lag} x[i, j] * x[i + lag, j]</c> of every column of an [n, m] tensor, as [m].
    /// </summary>
    public static Tensor<T> LagProducts<T>(Tensor<T> x, int lag)
    {
        int n = x.Shape[0];
        int m = x.Shape[1];
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2 && lag >= 0 && lag <= n
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { m });
            int count = n - lag;
            if (count == 0 || m == 0)
                return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    int o1 = i * m;
                    int o2 = (i + lag) * m;
                    for (int j = 0; j < m; j++)
                        Unsafe.Add(ref dst, j) += Unsafe.Add(ref src, o1 + j) * Unsafe.Add(ref src, o2 + j);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    int o1 = i * m;
                    int o2 = (i + lag) * m;
                    for (int j = 0; j < m; j++)
                        Unsafe.Add(ref dst, j) += Unsafe.Add(ref src, o1 + j) * Unsafe.Add(ref src, o2 + j);
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var head = engine.TensorSlice(x, new[] { 0, 0 }, new[] { n - lag, m });
        var tail = engine.TensorSlice(x, new[] { lag, 0 }, new[] { n - lag, m });
        return engine.ReduceSum(engine.TensorMultiply(head, tail), new[] { 0 }, false);
    }

    /// <summary>Entries of <paramref name="values"/> where <paramref name="condition"/> is non-zero, 0 elsewhere.</summary>
    public static Tensor<T> ZeroUnless<T>(Tensor<T> condition, Tensor<T> values)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return AiDotNetEngine.Current.TensorWhere(condition, values,
            PreprocessingTensorOps.Filled(values.Shape.ToArray(), ops.Zero));
    }

    /// <summary>A [p, p] 0/1 mask of the strictly upper-triangular entries (column &gt; row).</summary>
    public static Tensor<T> StrictUpperMask<T>(int p)
    {
        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { p, p });
            if (p <= 1)
                return result;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < p; i++)
                {
                    int row = i * p;
                    for (int j = i + 1; j < p; j++)
                        Unsafe.Add(ref dst, row + j) = 1.0;
                }
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < p; i++)
                {
                    int row = i * p;
                    for (int j = i + 1; j < p; j++)
                        Unsafe.Add(ref dst, row + j) = 1.0f;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var index = engine.TensorArange<T>(0, p, 1);
        var rows = engine.TensorBroadcastTo(engine.Reshape(index, new[] { p, 1 }), new[] { p, p });
        var columns = engine.TensorBroadcastTo(engine.Reshape(index, new[] { 1, p }), new[] { p, p });
        return engine.TensorGreaterThan(columns, rows);
    }

    /// <summary>
    /// Pearson correlation matrix of the columns of an [n, p] tensor using sample covariances and sample
    /// standard deviations offset by <paramref name="stdEpsilon"/>, with the diagonal set to 1. Returns [p, p].
    /// </summary>
    public static Tensor<T> SampleCorrelationMatrix<T>(Tensor<T> x, double stdEpsilon)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        var centered = FilterStatisticTensorOps.CenterColumns(x);
        var covariance = engine.TensorDivideScalar(
            engine.TensorMatMul(engine.TensorTranspose(centered), centered), ops.FromDouble(n - 1));
        var std = engine.TensorAddScalar(
            engine.TensorSqrt(engine.TensorDivideScalar(ColumnSumOfSquares(centered), ops.FromDouble(n - 1))),
            PreprocessingTensorOps.Tolerance<T>(stdEpsilon));
        var correlation = engine.TensorDivide(covariance, engine.TensorOuter(std, std));
        return engine.TensorWhere(engine.TensorEye<T>(p), PreprocessingTensorOps.Filled(new[] { p, p }, ops.One), correlation);
    }

    /// <summary>
    /// Greedy redundancy pruning: walking the features in order, each kept feature removes every later feature
    /// whose entry in the [p, p] 0/1 <paramref name="redundant"/> matrix is set. Returns the kept indices, ascending.
    /// </summary>
    public static int[] KeepFirstOfRedundantPairs<T>(Tensor<T> redundant)
    {
        int p = redundant.Shape[0];
        if (IsDirectCpu<T>() && IsDirectTensor(redundant) && redundant.Rank == 2 && redundant.Shape[1] == p
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (p == 0)
                return Array.Empty<int>();
            var rem = ArrayPool<bool>.Shared.Rent(p);
            try
            {
                Array.Clear(rem, 0, p);
                int keptCount = 0;
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(redundant.AsSpan()));
                    for (int i = 0; i < p; i++)
                    {
                        if (rem[i]) continue;
                        keptCount++;
                        int row = i * p;
                        for (int j = i + 1; j < p; j++)
                        {
                            if (Unsafe.Add(ref src, row + j) != 0.0)
                                rem[j] = true;
                        }
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(redundant.AsSpan()));
                    for (int i = 0; i < p; i++)
                    {
                        if (rem[i]) continue;
                        keptCount++;
                        int row = i * p;
                        for (int j = i + 1; j < p; j++)
                        {
                            if (Unsafe.Add(ref src, row + j) != 0.0f)
                                rem[j] = true;
                        }
                    }
                }

                var result = new int[keptCount];
                int w = 0;
                for (int j = 0; j < p; j++)
                {
                    if (!rem[j]) result[w++] = j;
                }

                return result;
            }
            finally
            {
                ArrayPool<bool>.Shared.Return(rem);
            }
        }

        var pairs = PreprocessingTensorOps.MaskPositions(
            AiDotNetEngine.Current.TensorMultiply(redundant, StrictUpperMask<T>(p)));
        var removed = new bool[p];
        foreach (int position in pairs)
        {
            int first = position / p;
            int second = position % p;
            if (!removed[first])
                removed[second] = true;
        }

        return Enumerable.Range(0, p).Where(j => !removed[j]).ToArray();
    }

    /// <summary>
    /// One Haar analysis step on every column of an [len, m] tensor (len &gt;= 2; a trailing odd row is dropped):
    /// approximation <c>(x[2i] + x[2i+1]) / sqrt(2)</c> and detail <c>(x[2i] - x[2i+1]) / sqrt(2)</c>, each [len/2, m].
    /// </summary>
    public static (Tensor<T> Approximation, Tensor<T> Detail) HaarStep<T>(Tensor<T> x)
    {
        int half = x.Shape[0] / 2;
        int m = x.Shape[1];
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var approx = new Tensor<T>(new[] { half, m });
            var detail = new Tensor<T>(new[] { half, m });
            if (half == 0 || m == 0)
                return (approx, detail);
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double da = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(approx.AsWritableSpan()));
                ref double dd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(detail.AsWritableSpan()));
                for (int i = 0; i < half; i++)
                {
                    int se = (2 * i) * m;
                    int so = se + m;
                    int dOff = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        double e = Unsafe.Add(ref src, se + j);
                        double o = Unsafe.Add(ref src, so + j);
                        Unsafe.Add(ref da, dOff + j) = (e + o) * InvSqrt2;
                        Unsafe.Add(ref dd, dOff + j) = (e - o) * InvSqrt2;
                    }
                }
            }
            else
            {
                float s = (float)InvSqrt2;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float da = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(approx.AsWritableSpan()));
                ref float dd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(detail.AsWritableSpan()));
                for (int i = 0; i < half; i++)
                {
                    int se = (2 * i) * m;
                    int so = se + m;
                    int dOff = i * m;
                    for (int j = 0; j < m; j++)
                    {
                        float e = Unsafe.Add(ref src, se + j);
                        float o = Unsafe.Add(ref src, so + j);
                        Unsafe.Add(ref da, dOff + j) = (e + o) * s;
                        Unsafe.Add(ref dd, dOff + j) = (e - o) * s;
                    }
                }
            }

            return (approx, detail);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var pairs = engine.Reshape(engine.TensorSlice(x, new[] { 0, 0 }, new[] { 2 * half, m }), new[] { half, 2, m });
        var even = engine.TensorSliceAxis(pairs, 1, 0);
        var odd = engine.TensorSliceAxis(pairs, 1, 1);
        T scale = ops.FromDouble(Math.Sqrt(2));
        return (engine.TensorDivideScalar(engine.TensorAdd(even, odd), scale),
            engine.TensorDivideScalar(engine.TensorSubtract(even, odd), scale));
    }

    /// <summary>
    /// Columns of an [n, m] tensor centred and divided by their standard deviation (population, or sample when
    /// <paramref name="sample"/> is set); a deviation below <paramref name="minStd"/> is replaced by 1.
    /// </summary>
    public static Tensor<T> StandardizeColumns<T>(Tensor<T> x, bool sample = false, double minStd = 1e-10)
    {
        int n = x.Shape[0];
        int m = x.Shape[1];
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2 && n > 0 && (!sample || n > 1)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { n, m });
            if (m == 0)
                return result;
            var buf = ArrayPool<double>.Shared.Rent(m * 2);
            try
            {
                Array.Clear(buf, 0, m * 2);
                double invN = 1.0 / n;
                double invVar = 1.0 / (sample ? n - 1 : n);
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                            buf[j] += Unsafe.Add(ref src, off + j);
                    }

                    for (int j = 0; j < m; j++)
                        buf[j] *= invN;
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                        {
                            double d = Unsafe.Add(ref src, off + j) - buf[j];
                            buf[m + j] += d * d;
                        }
                    }

                    for (int j = 0; j < m; j++)
                    {
                        double s = Math.Sqrt(buf[m + j] * invVar);
                        buf[m + j] = s < minStd ? 1.0 : 1.0 / s;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                            Unsafe.Add(ref dst, off + j) = (Unsafe.Add(ref src, off + j) - buf[j]) * buf[m + j];
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                            buf[j] += Unsafe.Add(ref src, off + j);
                    }

                    for (int j = 0; j < m; j++)
                        buf[j] *= invN;
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                        {
                            double d = Unsafe.Add(ref src, off + j) - buf[j];
                            buf[m + j] += d * d;
                        }
                    }

                    for (int j = 0; j < m; j++)
                    {
                        double s = Math.Sqrt(buf[m + j] * invVar);
                        buf[m + j] = s < minStd ? 1.0 : 1.0 / s;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int off = i * m;
                        for (int j = 0; j < m; j++)
                            Unsafe.Add(ref dst, off + j) = (float)((Unsafe.Add(ref src, off + j) - buf[j]) * buf[m + j]);
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(buf);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var centered = FilterStatisticTensorOps.CenterColumns(x);
        var std = engine.TensorSqrt(ColumnMeanOfSquares(centered, sample ? n - 1 : n));
        std = engine.TensorWhere(engine.TensorLessThan(std, PreprocessingTensorOps.Tolerance<T>(minStd)),
            PreprocessingTensorOps.Filled(new[] { m }, ops.One), std);
        return engine.TensorDivide(centered, engine.Reshape(std, new[] { 1, m }));
    }

    /// <summary>A vector centred on its mean, as an [n, 1] column.</summary>
    public static Tensor<T> CenteredColumn<T>(Vector<T> y)
    {
        var engine = AiDotNetEngine.Current;
        var yt = Tensor<T>.FromVector(y);
        return engine.Reshape(engine.TensorSubtractScalar(yt, engine.TensorMean(yt)), new[] { y.Length, 1 });
    }

    /// <summary>Ridge coefficients <c>(X'X + alpha I)^-1 X'y</c> for an [n, p] X and an [n, 1] y, as [p].</summary>
    public static Tensor<T> RidgeCoefficients<T>(Tensor<T> x, Tensor<T> y, T alpha)
    {
        var engine = AiDotNetEngine.Current;
        int p = x.Shape[1];
        var xt = engine.TensorTranspose(x);
        var gram = engine.TensorAdd(engine.TensorMatMul(xt, x), engine.TensorMultiplyScalar(engine.TensorEye<T>(p), alpha));
        return engine.Reshape(PreprocessingTensorOps.Solve(gram, engine.TensorMatMul(xt, y)), new[] { p });
    }

    /// <summary>
    /// Average ranks (1-based; tied values share the mean of their positions, scipy <c>rankdata(method="average")</c>)
    /// of every column of an [n, m] tensor, as [n, m].
    /// </summary>
    public static Tensor<T> AverageRanks<T>(Tensor<T> x)
    {
        int n = x.Shape[0];
        int m = x.Shape[1];
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { n, m });
            if (n == 0 || m == 0)
                return result;
            var idx = ArrayPool<int>.Shared.Rent(n);
            try
            {
                if (typeof(T) == typeof(double))
                {
                    var vals = ArrayPool<double>.Shared.Rent(n);
                    try
                    {
                        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                        for (int j = 0; j < m; j++)
                        {
                            for (int i = 0; i < n; i++)
                            {
                                vals[i] = Unsafe.Add(ref src, i * m + j);
                                idx[i] = i;
                            }

                            Array.Sort(vals, idx, 0, n);
                            int i0 = 0;
                            while (i0 < n)
                            {
                                int i1 = i0 + 1;
                                double v0 = vals[i0];
                                while (i1 < n && vals[i1] == v0)
                                    i1++;
                                double avgRank = 0.5 * (i0 + i1 + 1);
                                for (int t = i0; t < i1; t++)
                                    Unsafe.Add(ref dst, idx[t] * m + j) = avgRank;
                                i0 = i1;
                            }
                        }
                    }
                    finally
                    {
                        ArrayPool<double>.Shared.Return(vals);
                    }
                }
                else
                {
                    var vals = ArrayPool<float>.Shared.Rent(n);
                    try
                    {
                        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                        for (int j = 0; j < m; j++)
                        {
                            for (int i = 0; i < n; i++)
                            {
                                vals[i] = Unsafe.Add(ref src, i * m + j);
                                idx[i] = i;
                            }

                            Array.Sort(vals, idx, 0, n);
                            int i0 = 0;
                            while (i0 < n)
                            {
                                int i1 = i0 + 1;
                                float v0 = vals[i0];
                                while (i1 < n && vals[i1] == v0)
                                    i1++;
                                float avgRank = (float)(0.5 * (i0 + i1 + 1));
                                for (int t = i0; t < i1; t++)
                                    Unsafe.Add(ref dst, idx[t] * m + j) = avgRank;
                                i0 = i1;
                            }
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(vals);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(idx);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var columns = new Tensor<T>[m];
        for (int j = 0; j < m; j++)
        {
            var column = engine.Reshape(engine.TensorSliceAxis(x, 1, j), new[] { n });
            var sorted = engine.TensorSort(column, 0, false).Values;
            var below = engine.TensorSearchSorted(sorted, column, false);
            var atMost = engine.TensorSearchSorted(sorted, column, true);
            columns[j] = engine.Reshape(engine.TensorAdd(below, atMost).Cast<T>(), new[] { n, 1 });
        }

        // (below + atMost + 1) / 2 = mean of the 1-based positions below + 1 .. atMost
        var sum = m == 0 ? new Tensor<T>(new[] { n, 0 }) : engine.TensorConcatenate(columns, 1);
        return engine.TensorDivideScalar(engine.TensorAddScalar(sum, ops.One), ops.FromDouble(2));
    }

    /// <summary>Pearson correlation of every column of an [n, m] tensor with an [n, 1] column, 0 where either
    /// sum of squares is not above <paramref name="epsilon"/>. Returns [m].</summary>
    public static Tensor<T> PearsonWithColumn<T>(Tensor<T> x, Tensor<T> y, double epsilon = 1e-10)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = x.Shape[1];
        var xc = FilterStatisticTensorOps.CenterColumns(x);
        var yc = FilterStatisticTensorOps.CenterColumns(y);
        var sxx = ColumnSumOfSquares(xc);
        T syy = engine.TensorSum(engine.TensorMultiply(yc, yc));
        // r from max-magnitude-scaled columns: sxx and sxx syy overflow Half (the ranks of 100 samples suffice)
        var r = PreprocessingTensorOps.CenteredCorrelations(xc, yc);
        var valid = engine.TensorMultiply(
            engine.TensorGreaterThan(sxx, PreprocessingTensorOps.Tolerance<T>(epsilon)),
            PreprocessingTensorOps.Filled(new[] { m }, ops.GreaterThan(syy, PreprocessingTensorOps.Tolerance<T>(epsilon)) ? ops.One : ops.Zero));
        return ZeroUnless(valid, r);
    }

    /// <summary>
    /// Robust z-scores of every column of an [n, m] tensor: <c>(x - median) / (1.4826 * MAD + epsilon)</c>.
    /// </summary>
    public static Tensor<T> RobustZScores<T>(Tensor<T> x, double epsilon = 1e-10)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var deviation = engine.TensorSubtract(x, ColumnMedian(x, keepDims: true));
        var scale = engine.TensorAddScalar(
            engine.TensorMultiplyScalar(ColumnMedian(engine.TensorAbs(deviation), keepDims: true), ops.FromDouble(1.4826)),
            PreprocessingTensorOps.Tolerance<T>(epsilon));
        return engine.TensorDivide(deviation, scale);
    }

    /// <summary>Huber weights <c>min(1, delta / |z|)</c> of every element.</summary>
    public static Tensor<T> HuberWeights<T>(Tensor<T> z, T delta)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorDivide(PreprocessingTensorOps.Filled(z.Shape.ToArray(), delta), engine.TensorMax(engine.TensorAbs(z), delta));
    }

    /// <summary>
    /// Every column of an [n, m] tensor clipped to its order statistics at <c>(int)(n * lower)</c> and
    /// <c>min((int)(n * upper), n - 1)</c> (0-based positions in the sorted column).
    /// </summary>
    public static Tensor<T> WinsorizeColumns<T>(Tensor<T> x, double lower, double upper)
    {
        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0];
        int m = x.Shape[1];
        int lowerIndex = (int)(n * lower);
        int upperIndex = Math.Min((int)(n * upper), n - 1);
        var shape = new[] { n, m };
        var low = engine.TensorBroadcastTo(
            engine.Reshape(PreprocessingTensorOps.ColumnOrderStatistic(x, lowerIndex), new[] { 1, m }), shape);
        var high = engine.TensorBroadcastTo(
            engine.Reshape(PreprocessingTensorOps.ColumnOrderStatistic(x, upperIndex), new[] { 1, m }), shape);
        return engine.TensorMin(engine.TensorMax(x, low), high);
    }

    /// <summary>
    /// Pearson correlation of every column of an [n, m] tensor with an [n, 1] column over the rows where the [n, m]
    /// 0/1 <paramref name="mask"/> is set (each column its own rows), 0 where <c>sqrt(sxx * syy)</c> is not above
    /// <paramref name="epsilon"/> or fewer than <paramref name="minRows"/> rows are kept. Returns [m].
    /// </summary>
    public static Tensor<T> MaskedPearson<T>(Tensor<T> x, Tensor<T> y, Tensor<T> mask, int minRows, double epsilon = 1e-10)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int m = x.Shape[1];
        var yFull = engine.TensorBroadcastTo(y, new[] { n, m });
        // Row counts in int: 0/1 sums in a narrow T (Half) stop growing at 2048
        var count = engine.ReduceSum(mask.Cast<int>(), new[] { 0 }, true).Cast<T>();
        var xMean = engine.TensorDivide(engine.ReduceSum(engine.TensorMultiply(mask, x), new[] { 0 }, true), count);
        var yMean = engine.TensorDivide(engine.ReduceSum(engine.TensorMultiply(mask, yFull), new[] { 0 }, true), count);
        var xd = engine.TensorMultiply(mask, engine.TensorSubtract(x, xMean));
        var yd = engine.TensorMultiply(mask, engine.TensorSubtract(yFull, yMean));
        var sxy = engine.ReduceSum(engine.TensorMultiply(xd, yd), new[] { 0 }, false);
        var denominator = engine.TensorSqrt(engine.TensorMultiply(ColumnSumOfSquares(xd), ColumnSumOfSquares(yd)));
        var valid = engine.TensorMultiply(
            engine.TensorGreaterThan(denominator, PreprocessingTensorOps.Tolerance<T>(epsilon)),
            AtLeastCount(engine.Reshape(count, new[] { m }), minRows));
        return ZeroUnless(valid, engine.TensorDivide(sxy, denominator));
    }

    /// <summary>0/1 mask of the entries that are at least <paramref name="minimum"/>.</summary>
    public static Tensor<T> AtLeastCount<T>(Tensor<T> counts, int minimum) =>
        PreprocessingTensorOps.AtLeast(counts, MathHelper.GetNumericOperations<T>().FromDouble(minimum));

    /// <summary>
    /// Chi-squared survival function <c>P(X &gt;= statistic)</c> for X ~ chi2(df), i.e. the regularized upper incomplete
    /// gamma <c>Q(df / 2, statistic / 2)</c> (scipy.stats.chi2.sf); 1 where <c>df &lt;= 0</c> or the statistic is not
    /// positive.
    /// </summary>
    public static Tensor<T> ChiSquaredSurvival<T>(Tensor<T> statistic, Tensor<T> df)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var shape = statistic.Shape.ToArray();
        var one = PreprocessingTensorOps.Filled(shape, ops.One);
        var defined = engine.TensorMultiply(engine.TensorGreaterThan(df, ops.Zero), engine.TensorGreaterThan(statistic, ops.Zero));
        T half = ops.FromDouble(0.5);
        var q = engine.TensorIgammac(engine.TensorMultiplyScalar(engine.TensorWhere(defined, df, one), half),
            engine.TensorMultiplyScalar(engine.TensorWhere(defined, statistic, one), half));
        return engine.TensorWhere(defined, q, one);
    }

    /// <summary>
    /// Per-group column means: <paramref name="membership"/> is a 0/1 [n, k] one-hot of each row's group and
    /// <paramref name="x"/> is [n, p]. Returns [k, p]; an empty group's mean is 0. <paramref name="counts"/> gets
    /// the [k] group sizes.
    /// </summary>
    public static Tensor<T> GroupMeans<T>(Tensor<T> membership, Tensor<T> x, out Tensor<T> counts)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int k = membership.Shape[1];
        // Group sizes in int: 0/1 sums in a narrow T (Half) stop growing at 2048
        counts = engine.ReduceSum(membership.Cast<int>(), new[] { 0 }, false).Cast<T>();
        var sums = engine.TensorMatMul(engine.TensorTranspose(membership), x);
        var divisor = engine.Reshape(engine.TensorMax(counts, ops.One), new[] { k, 1 });
        return engine.TensorDivide(sums, engine.TensorBroadcastTo(divisor, sums.Shape.ToArray()));
    }

    /// <summary>
    /// Kendall rank correlation of every column of <paramref name="x"/> ([n, p]) with <paramref name="y"/> ([n]).
    /// A pair counts as tied in a variable when its difference is below 1e-10 in magnitude. Tau-b is
    /// <c>(C - D) / sqrt((n0 - n1)(n0 - n2))</c> with n1 / n2 the pairs tied in x / y (joint ties included in both,
    /// as in scipy.stats.kendalltau), 0 when the denominator is 0; tau-a is <c>(C - D) / n0</c>. Returns [p].
    /// </summary>
    public static Tensor<T> KendallTau<T>(Tensor<T> x, Tensor<T> y, bool tauB)
    {
        int n = x.Shape[0];
        int p = x.Shape[1];
        var zeros = new Tensor<T>(new[] { p });
        if (p == 0 || n <= 1)
            return zeros;

        if (IsDirectCpu<T>() && IsDirectTensor(x) && IsDirectTensor(y) && x.Rank == 2 && y.Length == n
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            const double tol = 1e-10;
            var xCol = ArrayPool<double>.Shared.Rent(n);
            try
            {
                long totalPairs = (long)n * (n - 1) / 2;
                if (typeof(T) == typeof(double))
                {
                    ref double rx = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double ry = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(zeros.AsWritableSpan()));
                    long yUntiedCount = 0;
                    for (int i = 0; i < n; i++)
                    {
                        double yi = Unsafe.Add(ref ry, i);
                        for (int k = i + 1; k < n; k++)
                        {
                            if (Math.Abs(yi - Unsafe.Add(ref ry, k)) >= tol)
                                yUntiedCount++;
                        }
                    }

                    double sqrtYUntied = Math.Sqrt(yUntiedCount);
                    for (int j = 0; j < p; j++)
                    {
                        for (int i = 0; i < n; i++)
                            xCol[i] = Unsafe.Add(ref rx, i * p + j);
                        long signSum = 0;
                        long xUntiedCount = 0;
                        for (int i = 0; i < n; i++)
                        {
                            double xi = xCol[i];
                            double yi = Unsafe.Add(ref ry, i);
                            for (int k = i + 1; k < n; k++)
                            {
                                double dx = xi - xCol[k];
                                if (Math.Abs(dx) >= tol)
                                {
                                    xUntiedCount++;
                                    double dy = yi - Unsafe.Add(ref ry, k);
                                    if (Math.Abs(dy) >= tol)
                                        signSum += (dx > 0.0) == (dy > 0.0) ? 1 : -1;
                                }
                            }
                        }

                        if (tauB)
                        {
                            double denom = Math.Sqrt(xUntiedCount) * sqrtYUntied;
                            Unsafe.Add(ref dst, j) = denom > 0.0 ? signSum / denom : 0.0;
                        }
                        else
                        {
                            Unsafe.Add(ref dst, j) = signSum / (double)totalPairs;
                        }
                    }
                }
                else
                {
                    float tolF = (float)tol;
                    ref float rx = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float ry = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(zeros.AsWritableSpan()));
                    long yUntiedCount = 0;
                    for (int i = 0; i < n; i++)
                    {
                        float yi = Unsafe.Add(ref ry, i);
                        for (int k = i + 1; k < n; k++)
                        {
                            if (Math.Abs(yi - Unsafe.Add(ref ry, k)) >= tolF)
                                yUntiedCount++;
                        }
                    }

                    double sqrtYUntied = Math.Sqrt(yUntiedCount);
                    for (int j = 0; j < p; j++)
                    {
                        for (int i = 0; i < n; i++)
                            xCol[i] = Unsafe.Add(ref rx, i * p + j);
                        long signSum = 0;
                        long xUntiedCount = 0;
                        for (int i = 0; i < n; i++)
                        {
                            float xi = (float)xCol[i];
                            float yi = Unsafe.Add(ref ry, i);
                            for (int k = i + 1; k < n; k++)
                            {
                                float dx = xi - (float)xCol[k];
                                if (Math.Abs(dx) >= tolF)
                                {
                                    xUntiedCount++;
                                    float dy = yi - Unsafe.Add(ref ry, k);
                                    if (Math.Abs(dy) >= tolF)
                                        signSum += (dx > 0.0f) == (dy > 0.0f) ? 1 : -1;
                                }
                            }
                        }

                        if (tauB)
                        {
                            double denom = Math.Sqrt(xUntiedCount) * sqrtYUntied;
                            Unsafe.Add(ref dst, j) = denom > 0.0 ? (float)(signSum / denom) : 0.0f;
                        }
                        else
                        {
                            Unsafe.Add(ref dst, j) = (float)(signSum / (double)totalPairs);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(xCol);
            }

            return zeros;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();

        // Pair counts are integers (summed in int: 0/+-1 sums in a narrow T such as Half stop growing at 2048) and
        // tau is their ratio, formed in double and converted to T once: the counts themselves reach n (n - 1), past
        // Half's 65504 from n = 257 (and 2 (C - D) past it from n = 182), so in Half they would overflow to infinity.
        T tolerance = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var ySigns = PairSigns(y, tolerance);
        var ySignsInt = ySigns.Cast<int>();
        var signSums = new int[p];
        var untied = new int[p];
        for (int j = 0; j < p; j++)
        {
            var xSigns = PairSigns(PreprocessingTensorOps.ColumnVector(x, j), tolerance);
            signSums[j] = engine.TensorSum(engine.TensorMultiply(xSigns.Cast<int>(), ySignsInt));
            untied[j] = engine.TensorCountNonzero(xSigns);
        }

        // Over ordered pairs: sum(sx * sy) = 2 (C - D) and sum|sx| = 2 (n0 - n1)
        var differences = new Tensor<int>(signSums, new[] { p }).Cast<double>();
        if (tauB)
        {
            // sqrt(a) * sqrt(b) rather than sqrt(a * b): the product of two pair counts overflows int
            double yUntied = Math.Sqrt(engine.TensorCountNonzero(ySigns));
            var denominators = engine.TensorMultiplyScalar(
                engine.TensorSqrt(new Tensor<int>(untied, new[] { p }).Cast<double>()), yUntied);
            var usable = engine.TensorGreaterThan(denominators, 0.0);
            return engine.TensorWhere(usable, engine.TensorDivide(differences,
                engine.TensorWhere(usable, denominators, PreprocessingTensorOps.Filled(new[] { p }, 1.0))),
                new Tensor<double>(new[] { p })).Cast<T>();
        }

        long pairs = (long)n * (n - 1) / 2;
        return pairs > 0 ? engine.TensorDivideScalar(differences, 2.0 * pairs).Cast<T>() : zeros;
    }

    /// <summary>
    /// Signs of all ordered pairwise differences <c>v_i - v_k</c> of a 1-D tensor, flattened to [s * s];
    /// differences below <paramref name="tolerance"/> in magnitude count as ties (0).
    /// </summary>
    public static Tensor<T> PairSigns<T>(Tensor<T> values, T tolerance)
    {
        var engine = AiDotNetEngine.Current;
        int s = values.Length;
        var shape = new[] { s, s };
        var differences = engine.Reshape(engine.TensorSubtract(
            engine.TensorBroadcastTo(engine.Reshape(values, new[] { s, 1 }), shape),
            engine.TensorBroadcastTo(engine.Reshape(values, new[] { 1, s }), shape)), new[] { s * s });
        return engine.TensorWhere(engine.TensorLessThan(engine.TensorAbs(differences), tolerance),
            new Tensor<T>(new[] { s * s }), engine.TensorSign(differences));
    }

    /// <summary>
    /// Class scatter of every column of <paramref name="x"/> ([n, p]) for rows grouped by
    /// <paramref name="classIndex"/> (positions in 0..<paramref name="classCount"/>-1): returns the between-class sum
    /// of squares <c>sum_c n_c (mean_c - mean)^2</c> and, in <paramref name="within"/>, the within-class sum of
    /// squares <c>sum_i (x_i - mean_class(i))^2</c>. Both [p].
    /// </summary>
    public static Tensor<T> ClassScatter<T>(Tensor<T> x, Tensor<int> classIndex, int classCount, out Tensor<T> within)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && IsDirectTensor(classIndex) && x.Rank == 2 && classIndex.Length == x.Shape[0]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int pCols = x.Shape[1];
            var betweenT = new Tensor<T>(new[] { pCols });
            within = new Tensor<T>(new[] { pCols });
            if (pCols == 0 || classCount == 0 || n == 0)
                return betweenT;

            var clsCounts = ArrayPool<int>.Shared.Rent(classCount);
            var means = ArrayPool<double>.Shared.Rent((classCount + 1) * pCols);
            try
            {
                Array.Clear(clsCounts, 0, classCount);
                Array.Clear(means, 0, (classCount + 1) * pCols);
                int totalOff = classCount * pCols;
                ref int rcls = ref MemoryMarshal.GetReference(classIndex.AsSpan());
                if (typeof(T) == typeof(double))
                {
                    ref double rx = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int c = Unsafe.Add(ref rcls, i);
                        clsCounts[c]++;
                        int xOff = i * pCols;
                        int cOff = c * pCols;
                        for (int j = 0; j < pCols; j++)
                        {
                            double v = Unsafe.Add(ref rx, xOff + j);
                            means[cOff + j] += v;
                            means[totalOff + j] += v;
                        }
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < pCols; j++)
                        means[totalOff + j] *= invN;
                    for (int c = 0; c < classCount; c++)
                    {
                        if (clsCounts[c] == 0) continue;
                        double invC = 1.0 / clsCounts[c];
                        int cOff = c * pCols;
                        for (int j = 0; j < pCols; j++)
                            means[cOff + j] *= invC;
                    }

                    ref double db = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(betweenT.AsWritableSpan()));
                    ref double dw = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(within.AsWritableSpan()));
                    for (int c = 0; c < classCount; c++)
                    {
                        double cnt = clsCounts[c];
                        if (cnt == 0.0) continue;
                        int cOff = c * pCols;
                        for (int j = 0; j < pCols; j++)
                        {
                            double d = means[cOff + j] - means[totalOff + j];
                            Unsafe.Add(ref db, j) += cnt * d * d;
                        }
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int xOff = i * pCols;
                        int cOff = Unsafe.Add(ref rcls, i) * pCols;
                        for (int j = 0; j < pCols; j++)
                        {
                            double d = Unsafe.Add(ref rx, xOff + j) - means[cOff + j];
                            Unsafe.Add(ref dw, j) += d * d;
                        }
                    }
                }
                else
                {
                    ref float rx = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int c = Unsafe.Add(ref rcls, i);
                        clsCounts[c]++;
                        int xOff = i * pCols;
                        int cOff = c * pCols;
                        for (int j = 0; j < pCols; j++)
                        {
                            double v = Unsafe.Add(ref rx, xOff + j);
                            means[cOff + j] += v;
                            means[totalOff + j] += v;
                        }
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < pCols; j++)
                        means[totalOff + j] *= invN;
                    for (int c = 0; c < classCount; c++)
                    {
                        if (clsCounts[c] == 0) continue;
                        double invC = 1.0 / clsCounts[c];
                        int cOff = c * pCols;
                        for (int j = 0; j < pCols; j++)
                            means[cOff + j] *= invC;
                    }

                    var acc = ArrayPool<double>.Shared.Rent(pCols * 2);
                    try
                    {
                        Array.Clear(acc, 0, pCols * 2);
                        for (int c = 0; c < classCount; c++)
                        {
                            double cnt = clsCounts[c];
                            if (cnt == 0.0) continue;
                            int cOff = c * pCols;
                            for (int j = 0; j < pCols; j++)
                            {
                                double d = means[cOff + j] - means[totalOff + j];
                                acc[j] += cnt * d * d;
                            }
                        }

                        for (int i = 0; i < n; i++)
                        {
                            int xOff = i * pCols;
                            int cOff = Unsafe.Add(ref rcls, i) * pCols;
                            for (int j = 0; j < pCols; j++)
                            {
                                double d = Unsafe.Add(ref rx, xOff + j) - means[cOff + j];
                                acc[pCols + j] += d * d;
                            }
                        }

                        ref float db = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(betweenT.AsWritableSpan()));
                        ref float dw = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(within.AsWritableSpan()));
                        for (int j = 0; j < pCols; j++)
                        {
                            Unsafe.Add(ref db, j) = (float)acc[j];
                            Unsafe.Add(ref dw, j) = (float)acc[pCols + j];
                        }
                    }
                    finally
                    {
                        ArrayPool<double>.Shared.Return(acc);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(clsCounts);
                ArrayPool<double>.Shared.Return(means);
            }

            return betweenT;
        }

        var engine = AiDotNetEngine.Current;
        int p = x.Shape[1];
        var shape = new[] { classCount, p };
        var membership = engine.TensorOneHot<T>(classIndex, classCount);
        var classMeans = GroupMeans(membership, x, out var counts);
        var overallMean = engine.TensorBroadcastTo(engine.ReduceMean(x, new[] { 0 }, true), shape);
        within = engine.ReduceSum(engine.TensorSquare(engine.TensorSubtract(x,
            engine.TensorIndexSelect(classMeans, classIndex, 0))), new[] { 0 }, false);
        return engine.ReduceSum(engine.TensorMultiply(engine.TensorSquare(engine.TensorSubtract(classMeans, overallMean)),
            engine.TensorBroadcastTo(engine.Reshape(counts, new[] { classCount, 1 }), shape)), new[] { 0 }, false);
    }

    /// <summary>
    /// ANOVA F-value of every column of <paramref name="x"/> ([n, p]) against the integer classes of
    /// <paramref name="target"/> (scikit-learn <c>f_classif</c>): <c>F = (SSB / (k - 1)) / (SSW / (n - k))</c>.
    /// A feature with no within-class scatter whose class means differ separates the classes perfectly and scores
    /// +infinity (p-value 0); a constant feature scores 0 (p-value 1). Degenerate degrees of freedom give 0 / 1.
    /// </summary>
    public static Tensor<T> FClassif<T>(Tensor<T> x, Vector<T> target, out Tensor<T> pValues)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return FClassifDirect(x.AsSpan(), x.Shape[0], x.Shape[1], target, out pValues);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        int dfBetween = k - 1;
        int dfWithin = n - k;
        if (dfBetween <= 0 || dfWithin <= 0)
        {
            pValues = PreprocessingTensorOps.Filled(new[] { p }, ops.One);
            return PreprocessingTensorOps.Filled(new[] { p }, ops.Zero);
        }

        if (typeof(T) == typeof(double) && IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2 && p > 0)
        {
            var scoresDirect = FClassifDouble<T>(x, classIndex, k, dfBetween, dfWithin);
            pValues = FilterStatisticTensorOps.FSurvival(scoresDirect, dfBetween, dfWithin);
            return scoresDirect;
        }

        var between = ClassScatter(x, new Tensor<int>(classIndex, new[] { n }), k, out var within);
        var msb = engine.TensorDivideScalar(between, ops.FromDouble(dfBetween));
        var msw = engine.TensorDivideScalar(within, ops.FromDouble(dfWithin));
        var scores = SeparationRatio(msb, msw, 1e-10);
        pValues = FilterStatisticTensorOps.FSurvival(scores, dfBetween, dfWithin);
        return scores;
    }

    internal static Tensor<T> FClassifMatrix<T>(Matrix<T> data, Vector<T> target, out Tensor<T> pValues)
    {
        return FClassifDirect(data.AsSpan(), data.Rows, data.Columns, target, out pValues);
    }

    private static Tensor<T> FClassifDirect<T>(ReadOnlySpan<T> xSpan, int n, int p, Vector<T> target, out Tensor<T> pValues)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        int dfBetween = k - 1;
        int dfWithin = n - k;
        if (dfBetween <= 0 || dfWithin <= 0)
        {
            pValues = PreprocessingTensorOps.Filled(new[] { p }, ops.One);
            return PreprocessingTensorOps.Filled(new[] { p }, ops.Zero);
        }

        var scores = new Tensor<T>(new[] { p });
        if (p == 0)
        {
            pValues = new Tensor<T>(new[] { 0 });
            return scores;
        }

        int kp = k * p;
        int[] classCounts = ArrayPool<int>.Shared.Rent(k);
        double[] classSums = ArrayPool<double>.Shared.Rent(kp);
        double[] totalSums = ArrayPool<double>.Shared.Rent(p);
        double[] between = ArrayPool<double>.Shared.Rent(p);
        double[] within = ArrayPool<double>.Shared.Rent(p);
        try
        {
            Array.Clear(classCounts, 0, k);
            Array.Clear(classSums, 0, kp);
            Array.Clear(totalSums, 0, p);
            Array.Clear(between, 0, p);
            Array.Clear(within, 0, p);

            ref double classSumRef = ref MemoryMarshal.GetReference(classSums.AsSpan());
            ref double totalSumRef = ref MemoryMarshal.GetReference(totalSums.AsSpan());
            ref double withinRef = ref MemoryMarshal.GetReference(within.AsSpan());
            int vecCount = VecDouble.Count;
            bool useSimd = SysVector.IsHardwareAccelerated && p >= vecCount;

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xSpan));
                for (int i = 0; i < n; i++)
                {
                    int c = classIndex[i];
                    classCounts[c]++;
                    int rowOff = i * p;
                    int cOff = c * p;
                    int j = 0;
                    if (useSimd)
                    {
                        int limit = p - vecCount;
                        for (; j <= limit; j += vecCount)
                        {
                            var v = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                            var vcs = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref classSumRef, cOff + j)));
                            var vts = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref totalSumRef, j)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref classSumRef, cOff + j)), vcs + v);
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref totalSumRef, j)), vts + v);
                        }
                    }
                    for (; j < p; j++)
                    {
                        double v = Unsafe.Add(ref src, rowOff + j);
                        Unsafe.Add(ref classSumRef, cOff + j) += v;
                        Unsafe.Add(ref totalSumRef, j) += v;
                    }
                }

                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                    totalSums[j] *= invN;

                for (int c = 0; c < k; c++)
                {
                    int cnt = classCounts[c];
                    if (cnt == 0) continue;
                    double invCnt = 1.0 / cnt;
                    int cOff = c * p;
                    for (int j = 0; j < p; j++)
                    {
                        double cm = classSums[cOff + j] * invCnt;
                        classSums[cOff + j] = cm;
                        double d = cm - totalSums[j];
                        between[j] += cnt * d * d;
                    }
                }

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    int j = 0;
                    if (useSimd)
                    {
                        int limit = p - vecCount;
                        for (; j <= limit; j += vecCount)
                        {
                            var v = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                            var vcm = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref classSumRef, cOff + j)));
                            var diff = v - vcm;
                            var vw = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref withinRef, j)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref withinRef, j)), vw + diff * diff);
                        }
                    }
                    for (; j < p; j++)
                    {
                        double d = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref classSumRef, cOff + j);
                        Unsafe.Add(ref withinRef, j) += d * d;
                    }
                }

                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsWritableSpan()));
                double invDfB = 1.0 / dfBetween;
                double invDfW = 1.0 / dfWithin;
                for (int j = 0; j < p; j++)
                {
                    double msb = between[j] * invDfB;
                    double msw = within[j] * invDfW;
                    Unsafe.Add(ref dst, j) = msw > 1e-10 ? msb / msw : (msb > 1e-10 ? double.PositiveInfinity : 0.0);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xSpan));
                for (int i = 0; i < n; i++)
                {
                    int c = classIndex[i];
                    classCounts[c]++;
                    int rowOff = i * p;
                    int cOff = c * p;
                    for (int j = 0; j < p; j++)
                    {
                        double v = Unsafe.Add(ref src, rowOff + j);
                        Unsafe.Add(ref classSumRef, cOff + j) += v;
                        Unsafe.Add(ref totalSumRef, j) += v;
                    }
                }

                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                    totalSums[j] *= invN;

                for (int c = 0; c < k; c++)
                {
                    int cnt = classCounts[c];
                    if (cnt == 0) continue;
                    double invCnt = 1.0 / cnt;
                    int cOff = c * p;
                    for (int j = 0; j < p; j++)
                    {
                        double cm = classSums[cOff + j] * invCnt;
                        classSums[cOff + j] = cm;
                        double d = cm - totalSums[j];
                        between[j] += cnt * d * d;
                    }
                }

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref classSumRef, cOff + j);
                        Unsafe.Add(ref withinRef, j) += d * d;
                    }
                }

                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsWritableSpan()));
                double invDfB = 1.0 / dfBetween;
                double invDfW = 1.0 / dfWithin;
                for (int j = 0; j < p; j++)
                {
                    double msb = between[j] * invDfB;
                    double msw = within[j] * invDfW;
                    Unsafe.Add(ref dst, j) = (float)(msw > 1e-10 ? msb / msw : (msb > 1e-10 ? double.PositiveInfinity : 0.0));
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<double>.Shared.Return(classSums);
            ArrayPool<double>.Shared.Return(totalSums);
            ArrayPool<double>.Shared.Return(between);
            ArrayPool<double>.Shared.Return(within);
        }

        pValues = FilterStatisticTensorOps.FSurvival(scores, dfBetween, dfWithin);
        return scores;
    }

    /// <summary>
    /// F-value of the univariate least-squares regression of the target on every column (scikit-learn
    /// <c>f_regression</c>): <c>F = SS_regression / (SS_residual / (n - 2))</c>, +infinity for a perfect fit,
    /// 0 for a constant feature or target; p-values from F(1, n - 2).
    /// </summary>
    public static Tensor<T> FRegression<T>(Tensor<T> x, Vector<T> target, out Tensor<T> pValues)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return FRegressionDirect(x.AsSpan(), x.Shape[0], x.Shape[1], target, out pValues);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        int dfResidual = n - 2;
        if (dfResidual <= 0)
        {
            pValues = PreprocessingTensorOps.Filled(new[] { p }, ops.One);
            return PreprocessingTensorOps.Filled(new[] { p }, ops.Zero);
        }

        if (typeof(T) == typeof(double) && IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2 && p > 0)
        {
            var scoresDirect = FRegressionDouble<T>(x, target, dfResidual);
            pValues = FilterStatisticTensorOps.FSurvival(scoresDirect, 1, dfResidual);
            return scoresDirect;
        }

        var xc = FilterStatisticTensorOps.CenterColumns(x);
        var yc = CenteredColumn(target);
        var sxy = engine.ReduceSum(engine.TensorMultiply(xc, yc), new[] { 0 }, false);
        var sxx = ColumnSumOfSquares(xc);
        T ssTotal = engine.TensorSum(engine.TensorMultiply(yc, yc));

        // Slope (0 for a near-constant feature) and the residual sum of squares of y - beta x
        var beta = ZeroUnless(engine.TensorGreaterThan(sxx, PreprocessingTensorOps.Tolerance<T>(1e-10)), engine.TensorDivide(sxy, sxx));
        var residual = engine.TensorSubtract(yc, engine.TensorMultiply(xc, engine.Reshape(beta, new[] { 1, p })));
        var ssResidual = ColumnSumOfSquares(residual);
        var ssRegression = engine.TensorMax(engine.TensorSubtract(
            PreprocessingTensorOps.Filled(new[] { p }, ssTotal), ssResidual), ops.Zero);
        var msResidual = engine.TensorDivideScalar(ssResidual, ops.FromDouble(dfResidual));

        var scores = SeparationRatio(ssRegression, msResidual, 1e-10);
        pValues = FilterStatisticTensorOps.FSurvival(scores, 1, dfResidual);
        return scores;
    }

    internal static Tensor<T> FRegressionMatrix<T>(Matrix<T> data, Vector<T> target, out Tensor<T> pValues)
    {
        return FRegressionDirect(data.AsSpan(), data.Rows, data.Columns, target, out pValues);
    }

    private static Tensor<T> FRegressionDirect<T>(ReadOnlySpan<T> xSpan, int n, int p, Vector<T> target, out Tensor<T> pValues)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int dfResidual = n - 2;
        if (dfResidual <= 0)
        {
            pValues = PreprocessingTensorOps.Filled(new[] { p }, ops.One);
            return PreprocessingTensorOps.Filled(new[] { p }, ops.Zero);
        }

        var scores = new Tensor<T>(new[] { p });
        if (p == 0)
        {
            pValues = new Tensor<T>(new[] { 0 });
            return scores;
        }

        double[] meanX = ArrayPool<double>.Shared.Rent(p);
        double[] sxx = ArrayPool<double>.Shared.Rent(p);
        double[] sxy = ArrayPool<double>.Shared.Rent(p);
        try
        {
            Array.Clear(meanX, 0, p);
            Array.Clear(sxx, 0, p);
            Array.Clear(sxy, 0, p);

            ref double meanXRef = ref MemoryMarshal.GetReference(meanX.AsSpan());
            ref double sxxRef = ref MemoryMarshal.GetReference(sxx.AsSpan());
            ref double sxyRef = ref MemoryMarshal.GetReference(sxy.AsSpan());
            int vecCount = VecDouble.Count;
            bool useSimd = SysVector.IsHardwareAccelerated && p >= vecCount;
            double invN = 1.0 / n;
            double invDfR = 1.0 / dfResidual;

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xSpan));
                ref double ySrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                double sumY = 0.0;
                for (int i = 0; i < n; i++)
                {
                    sumY += Unsafe.Add(ref ySrc, i);
                    int rowOff = i * p;
                    int j = 0;
                    if (useSimd)
                    {
                        int limit = p - vecCount;
                        for (; j <= limit; j += vecCount)
                        {
                            var v = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                            var vm = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref meanXRef, j)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref meanXRef, j)), vm + v);
                        }
                    }
                    for (; j < p; j++)
                        Unsafe.Add(ref meanXRef, j) += Unsafe.Add(ref src, rowOff + j);
                }

                double meanY = sumY * invN;
                for (int j = 0; j < p; j++)
                    meanX[j] *= invN;

                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySrc, i) - meanY;
                    syy += dy * dy;
                    int rowOff = i * p;
                    int j = 0;
                    if (useSimd)
                    {
                        var vDy = new VecDouble(dy);
                        int limit = p - vecCount;
                        for (; j <= limit; j += vecCount)
                        {
                            var v = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                            var vm = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref meanXRef, j)));
                            var dx = v - vm;
                            var vsxx = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxxRef, j)));
                            var vsxy = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxyRef, j)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxxRef, j)), vsxx + dx * dx);
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxyRef, j)), vsxy + dx * vDy);
                        }
                    }
                    for (; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref meanXRef, j);
                        Unsafe.Add(ref sxxRef, j) += dx * dx;
                        Unsafe.Add(ref sxyRef, j) += dx * dy;
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    sxy[j] = sxx[j] > 1e-10 ? sxy[j] / sxx[j] : 0.0;
                    sxx[j] = 0.0;
                }

                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySrc, i) - meanY;
                    int rowOff = i * p;
                    int j = 0;
                    if (useSimd)
                    {
                        var vDy = new VecDouble(dy);
                        int limit = p - vecCount;
                        for (; j <= limit; j += vecCount)
                        {
                            var v = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                            var vm = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref meanXRef, j)));
                            var vBeta = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxyRef, j)));
                            var vRes = vDy - vBeta * (v - vm);
                            var vSsRes = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxxRef, j)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxxRef, j)), vSsRes + vRes * vRes);
                        }
                    }
                    for (; j < p; j++)
                    {
                        double res = dy - Unsafe.Add(ref sxyRef, j) * (Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref meanXRef, j));
                        Unsafe.Add(ref sxxRef, j) += res * res;
                    }
                }

                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    double ssRes = sxx[j];
                    double ssReg = syy - ssRes;
                    if (ssReg < 0.0) ssReg = 0.0;
                    double msRes = ssRes * invDfR;
                    Unsafe.Add(ref dst, j) = msRes > 1e-10 ? ssReg / msRes : (ssReg > 1e-10 ? double.PositiveInfinity : 0.0);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xSpan));
                ref float ySrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                double sumY = 0.0;
                for (int i = 0; i < n; i++)
                {
                    sumY += Unsafe.Add(ref ySrc, i);
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                        Unsafe.Add(ref meanXRef, j) += Unsafe.Add(ref src, rowOff + j);
                }

                double meanY = sumY * invN;
                for (int j = 0; j < p; j++)
                    meanX[j] *= invN;

                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySrc, i) - meanY;
                    syy += dy * dy;
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref meanXRef, j);
                        Unsafe.Add(ref sxxRef, j) += dx * dx;
                        Unsafe.Add(ref sxyRef, j) += dx * dy;
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    sxy[j] = sxx[j] > 1e-10 ? sxy[j] / sxx[j] : 0.0;
                    sxx[j] = 0.0;
                }

                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySrc, i) - meanY;
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double res = dy - Unsafe.Add(ref sxyRef, j) * (Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref meanXRef, j));
                        Unsafe.Add(ref sxxRef, j) += res * res;
                    }
                }

                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    double ssRes = sxx[j];
                    double ssReg = syy - ssRes;
                    if (ssReg < 0.0) ssReg = 0.0;
                    double msRes = ssRes * invDfR;
                    Unsafe.Add(ref dst, j) = (float)(msRes > 1e-10 ? ssReg / msRes : (ssReg > 1e-10 ? double.PositiveInfinity : 0.0));
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(meanX);
            ArrayPool<double>.Shared.Return(sxx);
            ArrayPool<double>.Shared.Return(sxy);
        }

        pValues = FilterStatisticTensorOps.FSurvival(scores, 1, dfResidual);
        return scores;
    }

    private static Tensor<T> FClassifDouble<T>(Tensor<T> x, int[] classIndex, int k, int dfBetween, int dfWithin)
    {
        int n = x.Shape[0];
        int p = x.Shape[1];
        var scores = new Tensor<T>(new[] { p });
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsWritableSpan()));
        int simdWidth = System.Numerics.Vector<double>.Count;

        int[] counts = System.Buffers.ArrayPool<int>.Shared.Rent(k);
        double[] classMeans = System.Buffers.ArrayPool<double>.Shared.Rent(k * p);
        double[] overallMean = System.Buffers.ArrayPool<double>.Shared.Rent(p);
        double[] within = System.Buffers.ArrayPool<double>.Shared.Rent(p);
        try
        {
            Array.Clear(counts, 0, k);
            Array.Clear(classMeans, 0, k * p);
            Array.Clear(overallMean, 0, p);
            Array.Clear(within, 0, p);

            ref double cmRef = ref classMeans[0];
            ref double omRef = ref overallMean[0];
            ref double wRef = ref within[0];

            for (int r = 0; r < n; r++)
            {
                int ci = classIndex[r];
                counts[ci]++;
                int rowOff = r * p;
                int cmOff = ci * p;
                int j = 0;
                for (; j <= p - simdWidth; j += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                    var cmv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cmRef, cmOff + j)));
                    var omv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref omRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cmRef, cmOff + j)), cmv + xv);
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref omRef, j)), omv + xv);
                }
                for (; j < p; j++)
                {
                    double v = Unsafe.Add(ref src, rowOff + j);
                    Unsafe.Add(ref cmRef, cmOff + j) += v;
                    Unsafe.Add(ref omRef, j) += v;
                }
            }

            double invN = 1.0 / n;
            for (int j = 0; j < p; j++)
                Unsafe.Add(ref omRef, j) *= invN;

            for (int c = 0; c < k; c++)
            {
                if (counts[c] > 0)
                {
                    double invC = 1.0 / counts[c];
                    int cmOff = c * p;
                    for (int j = 0; j < p; j++)
                        Unsafe.Add(ref cmRef, cmOff + j) *= invC;
                }
            }

            for (int r = 0; r < n; r++)
            {
                int ci = classIndex[r];
                int rowOff = r * p;
                int cmOff = ci * p;
                int j = 0;
                for (; j <= p - simdWidth; j += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                    var cmv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cmRef, cmOff + j)));
                    var d = xv - cmv;
                    var wv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref wRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref wRef, j)), wv + d * d);
                }
                for (; j < p; j++)
                {
                    double d = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref cmRef, cmOff + j);
                    Unsafe.Add(ref wRef, j) += d * d;
                }
            }

            double invDfB = 1.0 / dfBetween;
            double invDfW = 1.0 / dfWithin;
            const double eps = 1e-10;

            for (int j = 0; j < p; j++)
            {
                double om = Unsafe.Add(ref omRef, j);
                double between = 0.0;
                for (int c = 0; c < k; c++)
                {
                    double d = Unsafe.Add(ref cmRef, c * p + j) - om;
                    between += counts[c] * d * d;
                }
                double msb = between * invDfB;
                double msw = Unsafe.Add(ref wRef, j) * invDfW;
                Unsafe.Add(ref dst, j) = msw > eps
                    ? msb / msw
                    : (msb > eps ? double.PositiveInfinity : 0.0);
            }

            return scores;
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(counts);
            System.Buffers.ArrayPool<double>.Shared.Return(classMeans);
            System.Buffers.ArrayPool<double>.Shared.Return(overallMean);
            System.Buffers.ArrayPool<double>.Shared.Return(within);
        }
    }

    private static Tensor<T> FRegressionDouble<T>(Tensor<T> x, Vector<T> target, int dfResidual)
    {
        int n = x.Shape[0];
        int p = x.Shape[1];
        var scores = new Tensor<T>(new[] { p });
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsWritableSpan()));
        int simdWidth = System.Numerics.Vector<double>.Count;

        double[] meanX = System.Buffers.ArrayPool<double>.Shared.Rent(p);
        double[] sxx = System.Buffers.ArrayPool<double>.Shared.Rent(p);
        double[] sxy = System.Buffers.ArrayPool<double>.Shared.Rent(p);
        try
        {
            Array.Clear(meanX, 0, p);
            Array.Clear(sxx, 0, p);
            Array.Clear(sxy, 0, p);

            ref double mxRef = ref meanX[0];
            ref double sxxRef = ref sxx[0];
            ref double sxyRef = ref sxy[0];

            double meanY = 0.0;
            for (int r = 0; r < n; r++)
            {
                meanY += Unsafe.Add(ref yRef, r);
                int rowOff = r * p;
                int j = 0;
                for (; j <= p - simdWidth; j += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                    var mv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mxRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mxRef, j)), mv + xv);
                }
                for (; j < p; j++)
                    Unsafe.Add(ref mxRef, j) += Unsafe.Add(ref src, rowOff + j);
            }

            double invN = 1.0 / n;
            meanY *= invN;
            for (int j = 0; j < p; j++)
                Unsafe.Add(ref mxRef, j) *= invN;

            double ssTotal = 0.0;
            for (int r = 0; r < n; r++)
            {
                double yc = Unsafe.Add(ref yRef, r) - meanY;
                ssTotal += yc * yc;
                var vYc = new System.Numerics.Vector<double>(yc);
                int rowOff = r * p;
                int j = 0;
                for (; j <= p - simdWidth; j += simdWidth)
                {
                    var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                    var mv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mxRef, j)));
                    var xc = xv - mv;
                    var xxv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxxRef, j)));
                    var xyv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxyRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxxRef, j)), xxv + xc * xc);
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sxyRef, j)), xyv + xc * vYc);
                }
                for (; j < p; j++)
                {
                    double xc = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref mxRef, j);
                    Unsafe.Add(ref sxxRef, j) += xc * xc;
                    Unsafe.Add(ref sxyRef, j) += xc * yc;
                }
            }

            double invDfR = 1.0 / dfResidual;
            const double eps = 1e-10;
            for (int j = 0; j < p; j++)
            {
                double xx = Unsafe.Add(ref sxxRef, j);
                double xy = Unsafe.Add(ref sxyRef, j);
                double ssReg = xx > eps ? (xy * xy) / xx : 0.0;
                double ssRes = ssTotal - ssReg;
                if (ssRes < 0.0) ssRes = 0.0;
                double msRes = ssRes * invDfR;
                Unsafe.Add(ref dst, j) = msRes > eps
                    ? ssReg / msRes
                    : (ssReg > eps ? double.PositiveInfinity : 0.0);
            }

            return scores;
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(meanX);
            System.Buffers.ArrayPool<double>.Shared.Return(sxx);
            System.Buffers.ArrayPool<double>.Shared.Return(sxy);
        }
    }

    /// <summary>
    /// <c>numerator / denominator</c> where the denominator is above <paramref name="epsilon"/>; otherwise +infinity
    /// when the numerator is above <paramref name="epsilon"/> (a perfect separation or fit) and 0 when it is not.
    /// </summary>
    public static Tensor<T> SeparationRatio<T>(Tensor<T> numerator, Tensor<T> denominator, double epsilon)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var shape = numerator.Shape.ToArray();
        T eps = PreprocessingTensorOps.Tolerance<T>(epsilon);
        var usable = engine.TensorGreaterThan(denominator, eps);
        var safeDenominator = engine.TensorWhere(usable, denominator, PreprocessingTensorOps.Filled(shape, ops.One));
        var degenerate = engine.TensorWhere(engine.TensorGreaterThan(numerator, eps),
            PreprocessingTensorOps.Filled(shape, ops.FromDouble(double.PositiveInfinity)),
            PreprocessingTensorOps.Filled(shape, ops.Zero));
        return engine.TensorWhere(usable, engine.TensorDivide(numerator, safeDenominator), degenerate);
    }

    /// <summary>
    /// Chi-squared statistic of every non-negative column of <paramref name="x"/> against the integer classes of
    /// <paramref name="target"/> (scikit-learn <c>chi2</c>): observed class sums against
    /// <c>expected = total * classCount / n</c>, p-values from chi2(k - 1).
    /// </summary>
    /// <exception cref="ArgumentException">Any feature value is negative.</exception>
    public static Tensor<T> Chi2<T>(Tensor<T> x, Vector<T> target, out Tensor<T> pValues)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return Chi2Direct(x.AsSpan(), x.Shape[0], x.Shape[1], target, out pValues);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        if (x.Length > 0 && PreprocessingTensorOps.IsBelow(engine.TensorMinValue(x), ops.Zero))
            throw new ArgumentException("Chi-squared scoring requires non-negative feature values (counts or frequencies).");

        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        var membership = PreprocessingTensorOps.ClassOneHot<T>(classIndex, k);
        var observed = engine.TensorMatMul(engine.TensorTranspose(membership), x);
        // Class sizes counted in int: 0/1 sums in a narrow T (Half) stop growing at 2048
        var classSizes = PreprocessingTensorOps.CategoryCounts<T>(
            new Tensor<int>((int[])classIndex.Clone(), new[] { classIndex.Length }), k);
        var classShare = engine.TensorDivideScalar(classSizes, ops.FromDouble(n));
        var expected = engine.TensorOuter(classShare, engine.ReduceSum(x, new[] { 0 }, false));
        var difference = engine.TensorSubtract(observed, expected);
        var counted = engine.TensorGreaterThan(expected, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var safeExpected = engine.TensorWhere(counted, expected, PreprocessingTensorOps.Filled(new[] { k, p }, ops.One));
        var terms = ZeroUnless(counted, engine.TensorDivide(engine.TensorMultiply(difference, difference), safeExpected));
        var scores = engine.ReduceSum(terms, new[] { 0 }, false);
        pValues = ChiSquaredSurvival(scores, PreprocessingTensorOps.Filled(new[] { p }, ops.FromDouble(k - 1)));
        return scores;
    }

    internal static Tensor<T> Chi2Matrix<T>(Matrix<T> data, Vector<T> target, out Tensor<T> pValues)
    {
        return Chi2Direct(data.AsSpan(), data.Rows, data.Columns, target, out pValues);
    }

    private static Tensor<T> Chi2Direct<T>(ReadOnlySpan<T> xSpan, int n, int p, Vector<T> target, out Tensor<T> pValues)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;

        var scores = new Tensor<T>(new[] { p });
        if (p == 0 || n == 0)
        {
            pValues = ChiSquaredSurvival(scores, PreprocessingTensorOps.Filled(new[] { p }, ops.FromDouble(k - 1)));
            return scores;
        }

        int kp = k * p;
        int[] classCounts = ArrayPool<int>.Shared.Rent(k);
        double[] observed = ArrayPool<double>.Shared.Rent(kp);
        double[] colSums = ArrayPool<double>.Shared.Rent(p);
        double[] scoreBuf = ArrayPool<double>.Shared.Rent(p);
        try
        {
            Array.Clear(classCounts, 0, k);
            Array.Clear(observed, 0, kp);
            Array.Clear(colSums, 0, p);
            Array.Clear(scoreBuf, 0, p);

            ref double obsRef = ref MemoryMarshal.GetReference(observed.AsSpan());
            ref double colSumRef = ref MemoryMarshal.GetReference(colSums.AsSpan());
            int vecCount = VecDouble.Count;
            bool useSimd = SysVector.IsHardwareAccelerated && p >= vecCount;

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xSpan));
                var vZero = VecDouble.Zero;
                for (int i = 0; i < n; i++)
                {
                    int c = classIndex[i];
                    classCounts[c]++;
                    int rowOff = i * p;
                    int cOff = c * p;
                    int j = 0;
                    if (useSimd)
                    {
                        int limit = p - vecCount;
                        for (; j <= limit; j += vecCount)
                        {
                            var v = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                            if (SysVector.LessThanAny(v, vZero))
                                throw new ArgumentException("Chi-squared scoring requires non-negative feature values (counts or frequencies).");
                            var vo = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref obsRef, cOff + j)));
                            var vc = Unsafe.ReadUnaligned<VecDouble>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref colSumRef, j)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref obsRef, cOff + j)), vo + v);
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref colSumRef, j)), vc + v);
                        }
                    }
                    for (; j < p; j++)
                    {
                        double v = Unsafe.Add(ref src, rowOff + j);
                        if (v < 0.0)
                            throw new ArgumentException("Chi-squared scoring requires non-negative feature values (counts or frequencies).");
                        Unsafe.Add(ref obsRef, cOff + j) += v;
                        Unsafe.Add(ref colSumRef, j) += v;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xSpan));
                for (int i = 0; i < n; i++)
                {
                    int c = classIndex[i];
                    classCounts[c]++;
                    int rowOff = i * p;
                    int cOff = c * p;
                    for (int j = 0; j < p; j++)
                    {
                        float v = Unsafe.Add(ref src, rowOff + j);
                        if (v < 0f)
                            throw new ArgumentException("Chi-squared scoring requires non-negative feature values (counts or frequencies).");
                        Unsafe.Add(ref obsRef, cOff + j) += v;
                        Unsafe.Add(ref colSumRef, j) += v;
                    }
                }
            }

            double invN = 1.0 / n;
            for (int c = 0; c < k; c++)
            {
                double share = classCounts[c] * invN;
                int cOff = c * p;
                for (int j = 0; j < p; j++)
                {
                    double exp = share * colSums[j];
                    if (exp > 1e-10)
                    {
                        double diff = observed[cOff + j] - exp;
                        scoreBuf[j] += (diff * diff) / exp;
                    }
                }
            }

            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = scoreBuf[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)scoreBuf[j];
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<double>.Shared.Return(observed);
            ArrayPool<double>.Shared.Return(colSums);
            ArrayPool<double>.Shared.Return(scoreBuf);
        }

        pValues = ChiSquaredSurvival(scores, PreprocessingTensorOps.Filled(new[] { p }, ops.FromDouble(k - 1)));
        return scores;
    }

    /// <summary>
    /// The digamma function of positive integer counts, <c>psi(k) = H_(k-1) - gamma</c>, read from a table of the
    /// harmonic numbers up to the largest count (built in double, where it is exact to rounding). The engine's
    /// <c>TensorDigamma</c> is 2.4e-9 off for arguments below about 6 in AiDotNet.Tensors 0.150.0
    /// (psi(3) = 0.9227843327 instead of 0.9227843351), which is where the neighbour counts of the estimator below
    /// sit. A count of 0 gives negative infinity, as scipy does.
    /// </summary>
    private static Tensor<T> IntegerDigamma<T>(Tensor<int> counts)
    {
        const double eulerGamma = 0.57721566490153286;
        var engine = AiDotNetEngine.Current;
        int largest = Math.Max(engine.TensorMaxValue(counts), 1);
        // psi(k) = H_k - 1 / k - gamma for k = 1 .. largest, behind psi(0) = -infinity
        var reciprocals = engine.TensorReciprocal(engine.TensorArange<double>(1, largest + 1, 1));
        var positive = engine.TensorSubtractScalar(
            engine.TensorSubtract(engine.TensorCumSum(reciprocals, 0), reciprocals), eulerGamma);
        var table = engine.TensorConcatenate(
            new[] { PreprocessingTensorOps.Filled(new[] { 1 }, double.NegativeInfinity), positive }, 0);
        var flat = engine.Reshape(counts, new[] { counts.Length });
        return engine.Reshape(engine.TensorIndexSelect(table, flat, 0), counts.Shape.ToArray()).Cast<T>();
    }

    /// <summary>
    /// Mutual information (nats) between every continuous column of <paramref name="x"/> and the integer classes of
    /// <paramref name="target"/> by the nearest-neighbour estimator of Ross (2014), as scikit-learn
    /// <c>mutual_info_classif</c> with <c>n_neighbors = 3</c>:
    /// <c>psi(N) + mean psi(k_i) - mean psi(N_c(i)) - mean psi(m_i)</c>, clamped at 0, where k_i = min(3, N_c - 1),
    /// d_i is the distance to the k_i-th nearest same-class sample and m_i counts all samples closer than d_i
    /// (itself included). Samples whose class has a single member are ignored. The 1e-10 tie-breaking noise of
    /// scikit-learn is not added, so tie-free data reproduces it exactly.
    /// </summary>
    /// <remarks>
    /// One-dimensional neighbour search on sorted columns: the k_i nearest same-class samples lie within k_i places
    /// of each sample in its class's sorted order, and the samples closer than d_i form a contiguous run of the
    /// sorted column found by binary search, so memory is O(n p) and time O(n log n) per column. Class sizes and
    /// neighbour counts are integers; only the final digamma terms are in <typeparamref name="T"/>.
    /// </remarks>
    public static Tensor<T> MutualInfoClassif<T>(Tensor<T> x, Vector<T> target)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = x.Shape[1];
        var zeros = PreprocessingTensorOps.Filled(new[] { p }, ops.Zero);
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        if (p == 0 || classIndex.Length == 0)
            return zeros;

        // Keep the samples whose class has more than one member (class sizes counted in int)
        var allClasses = new Tensor<int>((int[])classIndex.Clone(), new[] { classIndex.Length });
        var classSizes = engine.TensorBinCount(allClasses, k);
        var rowClassCount = engine.TensorIndexSelect(classSizes, allClasses, 0);
        var kept = PreprocessingTensorOps.MaskPositions(engine.TensorGreaterThan(rowClassCount, 1));
        int m = kept.Length;
        if (m == 0)
            return zeros;

        var keptIndex = new Tensor<int>(kept, new[] { m });
        var labelCounts = engine.TensorIndexSelect(rowClassCount, keptIndex, 0);
        var neighbours = engine.TensorMin(engine.TensorSubtractScalar(labelCounts, 1), 3);
        T constant = ops.Subtract(
            ops.Add(engine.TensorSum(IntegerDigamma<T>(new Tensor<int>(new[] { m }, new[] { 1 }))),
                engine.TensorMean(IntegerDigamma<T>(neighbours))),
            engine.TensorMean(IntegerDigamma<T>(labelCounts)));
        var constantTensor = PreprocessingTensorOps.Filled(new[] { 1 }, constant);

        // Group the kept rows by class; the order inside a class is irrelevant because each block is sorted next
        var keptRows = engine.TensorIndexSelect(x, keptIndex, 0);
        var byClass = engine.TensorIndexSelect(
            keptRows, engine.TensorArgsort(engine.TensorIndexSelect(allClasses, keptIndex, 0), 0, false), 0);
        int[] sizes = classSizes.ToArray();
        var classValues = new List<Tensor<T>>();
        var classRadii = new List<Tensor<T>>();
        int offset = 0;
        for (int c = 0; c < k; c++)
        {
            if (sizes[c] < 2)
                continue;
            var sortedClass = engine.TensorSort(engine.TensorNarrow(byClass, 0, offset, sizes[c]), 0, false).Values;
            offset += sizes[c];
            classValues.Add(sortedClass);
            classRadii.Add(KthNeighbourDistance(sortedClass, Math.Min(3, sizes[c] - 1)));
        }

        // Every sample's own value and radius, in class-sorted order (the estimate is a mean over samples)
        var centres = engine.TensorConcatenate(classValues.ToArray(), 0);
        var radii = engine.TensorConcatenate(classRadii.ToArray(), 0);
        var positive = engine.TensorGreaterThan(radii, ops.Zero);
        var sortedColumns = engine.TensorSort(keptRows, 0, false).Values;
        var results = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
        {
            var counts = CountWithinRadius(engine.TensorSliceAxis(sortedColumns, 1, j),
                engine.TensorSliceAxis(centres, 1, j), engine.TensorSliceAxis(radii, 1, j),
                engine.TensorSliceAxis(positive, 1, j));
            results[j] = engine.TensorSubtract(constantTensor,
                engine.Reshape(engine.ReduceMean(IntegerDigamma<T>(counts), new[] { 0 }, false), new[] { 1 }));
        }

        return engine.TensorMax(engine.TensorConcatenate(results, 0), ops.Zero);
    }

    /// <summary>
    /// For an [s, p] tensor sorted along axis 0, the distance from every entry to its <paramref name="k"/>-th
    /// nearest other entry of the same column (1 &lt;= k &lt; s): the k-th smallest of the gaps to the entries up to
    /// k places before and after it, which in one dimension hold its k nearest neighbours. Returns [s, p].
    /// </summary>
    private static Tensor<T> KthNeighbourDistance<T>(Tensor<T> sorted, int k)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int s = sorted.Shape[0];
        int p = sorted.Shape[1];
        var candidates = new Tensor<T>[2 * k];
        T infinity = ops.FromDouble(double.PositiveInfinity);
        for (int step = 1; step <= k; step++)
        {
            // gap[r] = sorted[r + step] - sorted[r]: the forward gap of row r and the backward gap of row r + step
            var gap = engine.TensorSubtract(
                engine.TensorNarrow(sorted, 0, step, s - step), engine.TensorNarrow(sorted, 0, 0, s - step));
            var missing = PreprocessingTensorOps.Filled(new[] { step, p }, infinity);
            candidates[2 * step - 2] = engine.TensorConcatenate(new[] { gap, missing }, 0);
            candidates[2 * step - 1] = engine.TensorConcatenate(new[] { missing, gap }, 0);
        }

        var nearest = engine.TensorSort(engine.TensorStack(candidates, 2), 2, false).Values;
        return engine.TensorSliceAxis(nearest, 2, k - 1);
    }

    /// <summary>
    /// For every centre (a value of the 1-D ascending <paramref name="sequence"/>), the number of entries of the
    /// sequence at distance below its radius, or at distance 0 where <paramref name="positive"/> is 0. That set is a
    /// contiguous run of the sequence containing the centre: it is located by binary search on
    /// <c>centre -/+ radius</c>, then each end is moved a whole value at a time until the entry just inside it passes
    /// the distance test and the entry just beyond it fails, so the count matches the distance test exactly even
    /// where <c>centre + radius</c> rounds.
    /// </summary>
    private static Tensor<int> CountWithinRadius<T>(Tensor<T> sequence, Tensor<T> centre, Tensor<T> radius, Tensor<T> positive)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = sequence.Length;
        var origin = PreprocessingTensorOps.Filled(new[] { centre.Length }, ops.Zero);

        // 1 where the sequence entry at each position passes the distance test of its centre
        Tensor<int> Inside(Tensor<int> position)
        {
            var value = engine.TensorIndexSelect(sequence, engine.TensorClamp(position, 0, n - 1), 0);
            var distance = engine.TensorAbs(engine.TensorSubtract(value, centre));
            return engine.TensorWhere(positive, engine.TensorLessThan(distance, radius),
                engine.TensorLessEqual(distance, origin)).Cast<int>();
        }

        // The first position (right: one past the last) holding the value found at each position
        Tensor<int> ValueEdge(Tensor<int> position, bool right) => engine.TensorSearchSorted(sequence,
            engine.TensorIndexSelect(sequence, engine.TensorClamp(position, 0, n - 1), 0), right);

        // Initial ends, widened to cover every copy of the centre itself
        var upper = engine.TensorMax(engine.TensorSearchSorted(sequence, engine.TensorAdd(centre, radius), false),
            engine.TensorSearchSorted(sequence, centre, true));
        var lower = engine.TensorMin(engine.TensorSearchSorted(sequence, engine.TensorSubtract(centre, radius), true),
            engine.TensorSearchSorted(sequence, centre, false));

        // Every move lands on a value boundary between the current end and the true one, so this terminates
        bool moved = true;
        while (moved)
        {
            var grow = engine.TensorMultiply(engine.TensorLessThan(upper, n), Inside(upper));
            var nextUpper = engine.TensorWhere(grow, ValueEdge(upper, true), upper);
            var last = engine.TensorSubtractScalar(nextUpper, 1);
            var shrink = engine.TensorMultiply(engine.TensorGreaterThan(nextUpper, 0), engine.TensorEquals(Inside(last), 0));
            nextUpper = engine.TensorWhere(shrink, ValueEdge(last, false), nextUpper);

            var below = engine.TensorSubtractScalar(lower, 1);
            grow = engine.TensorMultiply(engine.TensorGreaterThan(lower, 0), Inside(below));
            var nextLower = engine.TensorWhere(grow, ValueEdge(below, false), lower);
            shrink = engine.TensorMultiply(engine.TensorLessThan(nextLower, n), engine.TensorEquals(Inside(nextLower), 0));
            nextLower = engine.TensorWhere(shrink, ValueEdge(nextLower, true), nextLower);

            moved = engine.TensorCountNonzero(engine.TensorSubtract(nextUpper, upper)) > 0
                || engine.TensorCountNonzero(engine.TensorSubtract(nextLower, lower)) > 0;
            upper = nextUpper;
            lower = nextLower;
        }

        return engine.TensorSubtract(upper, lower);
    }

    /// <summary>
    /// R^2 (against the centred total sum of squares; 0 when that is not positive) of the no-intercept ridge
    /// regression of the [n, 1] <paramref name="y"/> on the <paramref name="columns"/> of the [n, p]
    /// <paramref name="x"/>, with <paramref name="ridge"/> added to the Gram diagonal. An empty subset scores 0.
    /// </summary>
    public static T RidgeRSquared<T>(Tensor<T> x, Tensor<T> y, IReadOnlyCollection<int> columns, double ridge)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        if (columns.Count == 0)
            return ops.Zero;

        var indices = columns.ToArray();
        var xs = engine.TensorIndexSelect(x, new Tensor<int>(indices, new[] { indices.Length }), 1);
        var coefficients = RidgeCoefficients(xs, y, ops.FromDouble(ridge));
        var predictions = engine.TensorMatMul(xs, engine.Reshape(coefficients, new[] { indices.Length, 1 }));
        var residual = engine.TensorSubtract(y, predictions);
        T ssRes = engine.TensorSum(engine.TensorMultiply(residual, residual));
        var centered = FilterStatisticTensorOps.CenterColumns(y);
        T ssTot = engine.TensorSum(engine.TensorMultiply(centered, centered));
        return ops.GreaterThan(ssTot, ops.Zero) ? ops.Subtract(ops.One, ops.Divide(ssRes, ssTot)) : ops.Zero;
    }

    /// <summary>A [length] tensor holding <paramref name="values"/> at their keys and 0 elsewhere.</summary>
    public static Tensor<T> FromSparse<T>(IReadOnlyDictionary<int, T> values, int length)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var result = PreprocessingTensorOps.Filled(new[] { length }, ops.Zero);
        if (values.Count == 0)
            return result;

        var keys = values.Keys.ToArray();
        var entries = new Tensor<T>(keys.Select(key => values[key]).ToArray(), new[] { keys.Length });
        return AiDotNetEngine.Current.TensorIndexCopy(result, 0, new Tensor<int>(keys, new[] { keys.Length }), entries);
    }

    /// <summary>The values divided by their maximum when that maximum is positive, unchanged otherwise.</summary>
    public static Tensor<T> NormalizeByPositiveMax<T>(Tensor<T> values)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        if (values.Length == 0)
            return values;

        T max = engine.TensorMaxValue(values);
        return ops.GreaterThan(max, ops.Zero) ? engine.TensorDivideScalar(values, max) : values;
    }

    /// <summary>The scalar difference <c>a - b</c> (for once-per-iteration bookkeeping in wrapper searches).</summary>
    public static T Difference<T>(T a, T b) => MathHelper.GetNumericOperations<T>().Subtract(a, b);
}
