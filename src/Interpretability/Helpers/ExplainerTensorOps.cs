using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Interpretability.Helpers;

/// <summary>
/// Whole-array building blocks shared by the explainers: path interpolation, path integration,
/// finite-difference gradients and row/tensor conversions, all expressed as engine operations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class ExplainerTensorOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Indices that order a tensor's values descending, equal values kept in index order, as LINQ
    /// <c>OrderByDescending</c> does.
    /// </summary>
    public static int[] StableDescendingOrder(Tensor<T> values)
    {
        int count = values.Length;
        if (count == 0)
            return Array.Empty<int>();

        if (IsDirectCpu() && IsDirectTensor(values) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                var sortKeys = ArrayPool<double>.Shared.Rent(count);
                try
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    bool hasNaN = false;
                    for (int i = 0; i < count; i++)
                    {
                        double v = Unsafe.Add(ref src, i);
                        if (double.IsNaN(v)) { hasNaN = true; break; }
                        sortKeys[i] = v;
                    }

                    if (!hasNaN)
                    {
                        var indices = new int[count];
                        for (int i = 0; i < count; i++) indices[i] = i;
                        Array.Sort(indices, new DescendingDoubleIndexComparer(sortKeys));
                        return indices;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(sortKeys);
                }
            }
            else
            {
                var sortKeys = ArrayPool<float>.Shared.Rent(count);
                try
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    bool hasNaN = false;
                    for (int i = 0; i < count; i++)
                    {
                        float v = Unsafe.Add(ref src, i);
                        if (float.IsNaN(v)) { hasNaN = true; break; }
                        sortKeys[i] = v;
                    }

                    if (!hasNaN)
                    {
                        var indices = new int[count];
                        for (int i = 0; i < count; i++) indices[i] = i;
                        Array.Sort(indices, new DescendingFloatIndexComparer(sortKeys));
                        return indices;
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(sortKeys);
                }
            }
        }

        // Stable descending order with NaN ranked last (matching LINQ OrderByDescending).
        // Avoids TensorSort/TensorSearchSorted NaN-first misranking while keeping zero per-element NumOps calls.
        var contiguous = values.IsContiguous ? values : values.Contiguous();
        double[] wideKeys = ConversionsHelper.ToDoubles<T>(contiguous.AsSpan());
        var fallbackIndices = new int[count];
        for (int j = 0; j < count; j++) fallbackIndices[j] = j;
        Array.Sort(fallbackIndices, new DescendingDoubleNaNLastIndexComparer(wideKeys));
        return fallbackIndices;
    }

    private sealed class DescendingDoubleNaNLastIndexComparer : IComparer<int>
    {
        private readonly double[] _keys;

        public DescendingDoubleNaNLastIndexComparer(double[] keys) => _keys = keys;

        public int Compare(int a, int b)
        {
            double va = _keys[a];
            double vb = _keys[b];
            bool na = double.IsNaN(va);
            bool nb = double.IsNaN(vb);
            if (na && nb) return a.CompareTo(b);
            if (na) return 1;
            if (nb) return -1;
            int cmp = vb.CompareTo(va);
            return cmp != 0 ? cmp : a.CompareTo(b);
        }
    }

    /// <summary>
    /// A [1, n] tensor holding a copy of <paramref name="row"/>.
    /// </summary>
    public static Tensor<T> RowTensor(Vector<T> row)
    {
        return new Tensor<T>(new[] { 1, row.Length }, row.Clone());
    }

    /// <summary>
    /// A 1-row matrix holding a copy of <paramref name="row"/>.
    /// </summary>
    public static Matrix<T> RowMatrix(Vector<T> row)
    {
        var matrix = new Matrix<T>(1, row.Length);
        AiDotNetEngine.Current.SetRow(matrix, 0, row);
        return matrix;
    }

    /// <summary>
    /// <paramref name="epsilon"/> as a T, raised to the smallest positive normal Half when T is Half (Half rounds
    /// 1e-10 to 0, which disables "above epsilon" guards); other types keep <paramref name="epsilon"/>.
    /// </summary>
    public static T Tolerance(double epsilon) =>
        AiDotNet.Preprocessing.DimensionalityReduction.DimensionalityReductionOps.Tolerance<T>(epsilon);

    /// <summary>
    /// The sums of squares of <paramref name="numerator"/> and <paramref name="denominator"/>, both divided by the
    /// square of the largest magnitude in either, so their ratio is exact while neither sum overflows (a Half square
    /// overflows above 256). Returns (0, 0) when both tensors are all zero.
    /// </summary>
    /// <remarks>
    /// The scaled sums only carry the ratio. A "denominator is degenerate" test has to look at the unscaled sum,
    /// <c>DenominatorIsNegligible</c>: against a fixed epsilon the scaled denominator is never small unless it is
    /// exactly zero, so a denominator made of rounding residue (a flat partial dependence, a constant target) would
    /// pass the guard and the ratio of two rounding errors would be reported.
    /// </remarks>
    public static (T Numerator, T Denominator, bool DenominatorIsNegligible) ScaledSumsOfSquares(
        Tensor<T> numerator, Tensor<T> denominator, double epsilon)
    {
        if (IsDirectCpu() && IsDirectTensor(numerator) && IsDirectTensor(denominator)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int nLen = numerator.Length;
            int dLen = denominator.Length;
            if (typeof(T) == typeof(double))
            {
                double maxAbs = 0.0;
                if (nLen > 0)
                {
                    ref double nSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(numerator.AsSpan()));
                    for (int i = 0; i < nLen; i++)
                    {
                        double a = Math.Abs(Unsafe.Add(ref nSrc, i));
                        if (a > maxAbs) maxAbs = a;
                    }
                }
                if (dLen > 0)
                {
                    ref double dSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(denominator.AsSpan()));
                    for (int i = 0; i < dLen; i++)
                    {
                        double a = Math.Abs(Unsafe.Add(ref dSrc, i));
                        if (a > maxAbs) maxAbs = a;
                    }
                }
                if (!(maxAbs > 0.0)) return (NumOps.Zero, NumOps.Zero, true);

                double invScale = 1.0 / maxAbs;
                double sNum = 0.0;
                double sDen = 0.0;
                if (nLen > 0)
                {
                    ref double nSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(numerator.AsSpan()));
                    for (int i = 0; i < nLen; i++)
                    {
                        double v = Unsafe.Add(ref nSrc, i) * invScale;
                        sNum += v * v;
                    }
                }
                if (dLen > 0)
                {
                    ref double dSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(denominator.AsSpan()));
                    for (int i = 0; i < dLen; i++)
                    {
                        double v = Unsafe.Add(ref dSrc, i) * invScale;
                        sDen += v * v;
                    }
                }
                double unscaledD = maxAbs * maxAbs * sDen;
                return (Unsafe.As<double, T>(ref sNum), Unsafe.As<double, T>(ref sDen), unscaledD < epsilon);
            }
            else
            {
                float maxAbs = 0.0f;
                if (nLen > 0)
                {
                    ref float nSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(numerator.AsSpan()));
                    for (int i = 0; i < nLen; i++)
                    {
                        float a = Math.Abs(Unsafe.Add(ref nSrc, i));
                        if (a > maxAbs) maxAbs = a;
                    }
                }
                if (dLen > 0)
                {
                    ref float dSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(denominator.AsSpan()));
                    for (int i = 0; i < dLen; i++)
                    {
                        float a = Math.Abs(Unsafe.Add(ref dSrc, i));
                        if (a > maxAbs) maxAbs = a;
                    }
                }
                if (!(maxAbs > 0.0f)) return (NumOps.Zero, NumOps.Zero, true);

                float invScale = 1.0f / maxAbs;
                float sNum = 0.0f;
                float sDen = 0.0f;
                if (nLen > 0)
                {
                    ref float nSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(numerator.AsSpan()));
                    for (int i = 0; i < nLen; i++)
                    {
                        float v = Unsafe.Add(ref nSrc, i) * invScale;
                        sNum += v * v;
                    }
                }
                if (dLen > 0)
                {
                    ref float dSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(denominator.AsSpan()));
                    for (int i = 0; i < dLen; i++)
                    {
                        float v = Unsafe.Add(ref dSrc, i) * invScale;
                        sDen += v * v;
                    }
                }
                double scaleD = maxAbs;
                double unscaledD = scaleD * scaleD * sDen;
                return (Unsafe.As<float, T>(ref sNum), Unsafe.As<float, T>(ref sDen), unscaledD < (float)epsilon);
            }
        }

        var engine = AiDotNetEngine.Current;
        T scale = MathHelper.Max(
            engine.TensorMaxValue(engine.TensorAbs(numerator)), engine.TensorMaxValue(engine.TensorAbs(denominator)));
        if (!NumOps.GreaterThan(scale, NumOps.Zero))
        {
            return (NumOps.Zero, NumOps.Zero, true);
        }

        T scaledNumerator = TensorReductionHelper.SumOfSquares(engine, engine.TensorDivideScalar(numerator, scale));
        T scaledDenominator = TensorReductionHelper.SumOfSquares(engine, engine.TensorDivideScalar(denominator, scale));

        // The unscaled denominator, in double so the product cannot overflow a narrow T
        double scaleValue = NumOps.ToDouble(scale);
        double unscaled = scaleValue * scaleValue * NumOps.ToDouble(scaledDenominator);
        return (scaledNumerator, scaledDenominator, unscaled < NumOps.ToDouble(Tolerance(epsilon)));
    }

    /// <summary>
    /// sqrt(sum over rows of x^2 / <paramref name="divisor"/>) for every column of a [rows, columns] tensor, with the
    /// squares taken of x divided by its largest magnitude and the root scaled back, so no square overflows (a Half
    /// square overflows above 256) while the result is representable.
    /// </summary>
    public static Tensor<T> ColumnRootMeanSquares(Tensor<T> rows, int divisor)
    {
        if (IsDirectCpu() && IsDirectTensor(rows) && rows.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int r = rows.Shape[0];
            int c = rows.Shape[1];
            var result = new Tensor<T>(new[] { c });
            int total = r * c;
            if (total == 0) return result;

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                double maxAbs = 0.0;
                for (int i = 0; i < total; i++)
                {
                    double a = Math.Abs(Unsafe.Add(ref src, i));
                    if (a > maxAbs) maxAbs = a;
                }
                if (!(maxAbs > 0.0)) return result;

                double invScale = 1.0 / maxAbs;
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int row = 0; row < r; row++)
                {
                    int offset = row * c;
                    for (int col = 0; col < c; col++)
                    {
                        double v = Unsafe.Add(ref src, offset + col) * invScale;
                        Unsafe.Add(ref dst, col) += v * v;
                    }
                }
                double invDiv = 1.0 / divisor;
                for (int col = 0; col < c; col++)
                {
                    Unsafe.Add(ref dst, col) = Math.Sqrt(Unsafe.Add(ref dst, col) * invDiv) * maxAbs;
                }
                return result;
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rows.AsSpan()));
                float maxAbs = 0.0f;
                for (int i = 0; i < total; i++)
                {
                    float a = Math.Abs(Unsafe.Add(ref src, i));
                    if (a > maxAbs) maxAbs = a;
                }
                if (!(maxAbs > 0.0f)) return result;

                float invScale = 1.0f / maxAbs;
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int row = 0; row < r; row++)
                {
                    int offset = row * c;
                    for (int col = 0; col < c; col++)
                    {
                        float v = Unsafe.Add(ref src, offset + col) * invScale;
                        Unsafe.Add(ref dst, col) += v * v;
                    }
                }
                float invDiv = 1.0f / divisor;
                for (int col = 0; col < c; col++)
                {
                    Unsafe.Add(ref dst, col) = (float)Math.Sqrt(Unsafe.Add(ref dst, col) * invDiv) * maxAbs;
                }
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        T scale = engine.TensorMaxValue(engine.TensorAbs(rows));
        if (!NumOps.GreaterThan(scale, NumOps.Zero))
        {
            return new Tensor<T>(new[] { rows.Shape[1] });
        }

        var scaledSquares = engine.ReduceSum(engine.TensorSquare(engine.TensorDivideScalar(rows, scale)), new[] { 0 }, false);
        var root = engine.TensorSqrt(engine.TensorDivideScalar(scaledSquares, NumOps.FromDouble(divisor)));
        return engine.TensorMultiplyScalar(root, scale);
    }

    /// <summary>
    /// Index of the largest entry (first one on ties).
    /// </summary>
    public static int ArgMax(Vector<T> values)
    {
        if (values.Length == 0)
            throw new ArgumentException("Cannot take the arg max of an empty vector.", nameof(values));

        // The engine arg max does not promise the first index on ties
        return AiDotNet.AnomalyDetection.AnomalyTensorOps.FirstArgMax(values.AsTensor());
    }

    /// <summary>
    /// Index of the first largest entry strictly above <paramref name="seed"/> (NaN never is), or -1 when no entry is:
    /// the scan "best = seed; move only on a strictly larger entry" without its default index.
    /// </summary>
    public static int FirstArgMaxAbove(Vector<T> values, T seed)
    {
        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            if (n == 0) return -1;
            if (typeof(T) == typeof(double))
            {
                double best = Unsafe.As<T, double>(ref seed);
                int bestIdx = -1;
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (v > best)
                    {
                        best = v;
                        bestIdx = i;
                    }
                }
                return bestIdx;
            }
            else
            {
                float best = Unsafe.As<T, float>(ref seed);
                int bestIdx = -1;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (v > best)
                    {
                        best = v;
                        bestIdx = i;
                    }
                }
                return bestIdx;
            }
        }

        var engine = AiDotNetEngine.Current;
        var tensor = values.AsTensor();
        var above = engine.TensorGreaterThan(tensor, seed);
        if (values.Length == 0 || engine.TensorCountNonzero(above) == 0)
        {
            return -1;
        }

        var candidates = engine.TensorWhere(above, tensor, engine.TensorFullLike(tensor, seed));
        var isMax = engine.TensorMultiply(engine.TensorEquals(candidates, engine.TensorMaxValue(candidates)), above);
        return AiDotNet.AnomalyDetection.AnomalyTensorOps.FirstArgMax(isMax);
    }

    /// <summary>
    /// Index of the first largest entry, skipping NaN, or 0 when every entry is NaN or the type's minimum: what the
    /// scan "best = MinValue; move only on a strictly larger entry" returns.
    /// </summary>
    public static int ArgMaxSkippingNaN(Vector<T> values)
    {
        return Math.Max(0, FirstArgMaxAbove(values, NumOps.MinValue));
    }

    /// <summary>
    /// Rows baseline + alpha_s * (input - baseline) for each alpha_s, as an [alphas, n] tensor.
    /// </summary>
    public static Tensor<T> InterpolationPath(Vector<T> baseline, Vector<T> input, Tensor<T> alphas)
    {
        if (IsDirectCpu() && IsDirectTensor(alphas) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int s = alphas.Length;
            int n = baseline.Length;
            var result = new Tensor<T>(new[] { s, n });
            if (s == 0 || n == 0) return result;

            if (typeof(T) == typeof(double))
            {
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(baseline.AsSpan()));
                ref double iRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(alphas.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int row = 0; row < s; row++)
                {
                    double alpha = Unsafe.Add(ref aRef, row);
                    int offset = row * n;
                    for (int col = 0; col < n; col++)
                    {
                        double bv = Unsafe.Add(ref bRef, col);
                        Unsafe.Add(ref dst, offset + col) = bv + alpha * (Unsafe.Add(ref iRef, col) - bv);
                    }
                }
                return result;
            }
            else
            {
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(baseline.AsSpan()));
                ref float iRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(alphas.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int row = 0; row < s; row++)
                {
                    float alpha = Unsafe.Add(ref aRef, row);
                    int offset = row * n;
                    for (int col = 0; col < n; col++)
                    {
                        float bv = Unsafe.Add(ref bRef, col);
                        Unsafe.Add(ref dst, offset + col) = bv + alpha * (Unsafe.Add(ref iRef, col) - bv);
                    }
                }
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var offsets = engine.TensorOuter(alphas, engine.Subtract(input, baseline).AsTensor());
        var baselineRows = engine.TensorBroadcastTo(baseline.AsTensor().Reshape(new[] { 1, baseline.Length }), offsets.Shape.ToArray());
        return engine.TensorAdd(offsets, baselineRows);
    }

    /// <summary>
    /// alpha_s = s / steps for s = 0..steps (both end points), as a [steps + 1] tensor.
    /// </summary>
    public static Tensor<T> UniformAlphasWithEndpoints(int steps)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorDivideScalar(engine.TensorArange<T>(0, steps + 1, 1), NumOps.FromDouble(steps));
    }

    /// <summary>
    /// Trapezoid-rule average of gradients sampled at s / steps for s = 0..steps: the end points weigh 0.5,
    /// interior points 1, and the sum is divided by steps.
    /// </summary>
    public static Vector<T> TrapezoidAverage(IReadOnlyList<Vector<T>> gradients)
    {
        var engine = AiDotNetEngine.Current;
        int count = gradients.Count;
        int steps = count - 1;
        var weights = engine.Fill(count, NumOps.Divide(NumOps.One, NumOps.FromDouble(steps)));
        T halfWeight = NumOps.Divide(NumOps.FromDouble(0.5), NumOps.FromDouble(steps));
        weights[0] = halfWeight;
        weights[steps] = halfWeight;
        return WeightedSum(gradients, weights);
    }

    /// <summary>
    /// Sum over i of weights[i] * vectors[i].
    /// </summary>
    public static Vector<T> WeightedSum(IReadOnlyList<Vector<T>> vectors, Vector<T> weights)
    {
        if (IsDirectCpu() && vectors.Count > 0 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int count = vectors.Count;
            int len = vectors[0].Length;
            var result = new Vector<T>(len);
            if (len == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(weights.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    double w = Unsafe.Add(ref wRef, i);
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vectors[i].AsSpan()));
                    for (int j = 0; j < len; j++)
                    {
                        Unsafe.Add(ref dst, j) += w * Unsafe.Add(ref src, j);
                    }
                }
                return result;
            }
            else
            {
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(weights.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    float w = Unsafe.Add(ref wRef, i);
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vectors[i].AsSpan()));
                    for (int j = 0; j < len; j++)
                    {
                        Unsafe.Add(ref dst, j) += w * Unsafe.Add(ref src, j);
                    }
                }
                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var stacked = Stack(vectors);
        return engine.TensorMatMul(weights.AsTensor().Reshape(new[] { 1, vectors.Count }), stacked).ToVector();
    }

    /// <summary>
    /// Element-wise mean of equally long vectors.
    /// </summary>
    public static Vector<T> Mean(IReadOnlyList<Vector<T>> vectors)
    {
        if (IsDirectCpu() && vectors.Count > 0 && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int count = vectors.Count;
            int len = vectors[0].Length;
            var result = new Vector<T>(len);
            if (len == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vectors[i].AsSpan()));
                    for (int j = 0; j < len; j++) Unsafe.Add(ref dst, j) += Unsafe.Add(ref src, j);
                }
                double inv = 1.0 / count;
                for (int j = 0; j < len; j++) Unsafe.Add(ref dst, j) *= inv;
                return result;
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < count; i++)
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vectors[i].AsSpan()));
                    for (int j = 0; j < len; j++) Unsafe.Add(ref dst, j) += Unsafe.Add(ref src, j);
                }
                float inv = 1.0f / count;
                for (int j = 0; j < len; j++) Unsafe.Add(ref dst, j) *= inv;
                return result;
            }
        }

        return AiDotNetEngine.Current.ReduceMean(Stack(vectors), new[] { 0 }, false).ToVector();
    }

    /// <summary>
    /// Equally long vectors as the rows of a [count, length] tensor.
    /// </summary>
    public static Tensor<T> Stack(IReadOnlyList<Vector<T>> vectors)
    {
        var rows = new Tensor<T>[vectors.Count];
        for (int i = 0; i < rows.Length; i++)
        {
            rows[i] = vectors[i].AsTensor();
        }

        return AiDotNetEngine.Current.TensorStack(rows, 0);
    }

    /// <summary>
    /// Central-difference gradient (f(x + eps e_j) - f(x - eps e_j)) / (2 eps) of output
    /// <paramref name="outputIndex"/> for each of the first <paramref name="count"/> features, evaluating the
    /// plus then the minus input for each feature in turn.
    /// </summary>
    /// <param name="predict">The model's prediction for one input.</param>
    /// <param name="input">The point to differentiate at.</param>
    /// <param name="outputIndex">The output to differentiate.</param>
    /// <param name="epsilon">The finite-difference step.</param>
    /// <param name="count">How many leading features to differentiate.</param>
    /// <param name="outOfRangeIsZero">When true, an output index past the prediction yields zero gradients
    /// instead of throwing.</param>
    public static Vector<T> CentralDifferenceGradient(
        Func<Vector<T>, Vector<T>> predict, Vector<T> input, int outputIndex, double epsilon, int count,
        bool outOfRangeIsZero = false)
    {
        var engine = AiDotNetEngine.Current;
        T eps = NumOps.FromDouble(epsilon);
        var inputTensor = input.AsTensor();
        var plusAll = engine.TensorAddScalar(inputTensor, eps);
        var minusAll = engine.TensorSubtractScalar(inputTensor, eps);
        var positions = engine.TensorArange<int>(0, input.Length, 1);

        var plusOutputs = new Tensor<T>[count];
        var minusOutputs = new Tensor<T>[count];
        for (int j = 0; j < count; j++)
        {
            var isFeature = engine.TensorEqScalar(positions, j);
            plusOutputs[j] = predict(engine.TensorWhere(isFeature, plusAll, inputTensor).ToVector()).AsTensor();
            minusOutputs[j] = predict(engine.TensorWhere(isFeature, minusAll, inputTensor).ToVector()).AsTensor();
        }

        if (count == 0)
            return new Vector<T>(0);

        int outputs = plusOutputs[0].Length;
        if (outOfRangeIsZero && outputIndex >= outputs)
            return new Vector<T>(count);
        if (outputIndex < 0 || outputIndex >= outputs)
            throw new ArgumentOutOfRangeException(nameof(outputIndex),
                $"Output index {outputIndex} is out of bounds for prediction with {outputs} outputs.");

        var plus = engine.TensorSliceAxis(engine.TensorStack(plusOutputs, 0), 1, outputIndex);
        var minus = engine.TensorSliceAxis(engine.TensorStack(minusOutputs, 0), 1, outputIndex);
        return engine.TensorDivideScalar(engine.TensorSubtract(plus, minus), NumOps.FromDouble(2 * epsilon)).ToVector();
    }

    /// <summary>
    /// "+" for entries at or above zero and "" for negative ones (a negative value prints its own sign).
    /// </summary>
    public static string[] SignPrefixes(IEnumerable<T> values)
    {
        var engine = AiDotNetEngine.Current;
        var vector = new Vector<T>(values).AsTensor();
        var atOrAboveZero = engine.TensorGreaterEqual(vector, engine.TensorFullLike(vector, NumOps.Zero)).Cast<int>().ToVector();
        return Enumerable.Select(atOrAboveZero, flag => flag != 0 ? "+" : "").ToArray();
    }

    /// <summary>
    /// Dense ranks of the values (0 for the smallest, equal values share a rank), so that comparing or
    /// ordering by rank (a stable LINQ order on an int key) matches comparing or ordering by value.
    /// </summary>
    public static int[] DenseRanks(Tensor<T> values)
    {
        int n = values.Length;
        var ranks = new int[n];
        if (n <= 1)
        {
            return ranks;
        }

        if (IsDirectCpu() && IsDirectTensor(values) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                var keys = ArrayPool<double>.Shared.Rent(n);
                var pos = ArrayPool<int>.Shared.Rent(n);
                try
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    bool hasNaN = false;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref src, i);
                        if (double.IsNaN(v)) { hasNaN = true; break; }
                        keys[i] = v;
                        pos[i] = i;
                    }
                    if (!hasNaN)
                    {
                        Array.Sort(keys, pos, 0, n);
                        int currentRank = 0;
                        ranks[pos[0]] = 0;
                        for (int k = 1; k < n; k++)
                        {
                            if (keys[k] > keys[k - 1]) currentRank++;
                            ranks[pos[k]] = currentRank;
                        }
                        return ranks;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(keys);
                    ArrayPool<int>.Shared.Return(pos);
                }
            }
            else
            {
                var keys = ArrayPool<float>.Shared.Rent(n);
                var pos = ArrayPool<int>.Shared.Rent(n);
                try
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    bool hasNaN = false;
                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref src, i);
                        if (float.IsNaN(v)) { hasNaN = true; break; }
                        keys[i] = v;
                        pos[i] = i;
                    }
                    if (!hasNaN)
                    {
                        Array.Sort(keys, pos, 0, n);
                        int currentRank = 0;
                        ranks[pos[0]] = 0;
                        for (int k = 1; k < n; k++)
                        {
                            if (keys[k] > keys[k - 1]) currentRank++;
                            ranks[pos[k]] = currentRank;
                        }
                        return ranks;
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(keys);
                    ArrayPool<int>.Shared.Return(pos);
                }
            }
        }

        var engine = AiDotNetEngine.Current;
        var (sorted, order) = engine.TensorSort(values);
        var increases = engine.TensorGreaterThan(
            engine.TensorSlice(sorted, new[] { 1 }, new[] { n - 1 }),
            engine.TensorSlice(sorted, new[] { 0 }, new[] { n - 1 }));
        // Count in int: a 0/1 running sum in Half stops growing at 2048
        var denseRanks = engine.TensorCumSum(increases.Cast<int>(), 0).ToArray();
        var positions = order.ToArray();
        for (int k = 1; k < n; k++)
        {
            ranks[positions[k]] = denseRanks[k - 1];
        }

        return ranks;
    }

    /// <summary>
    /// The first <paramref name="length"/> entries of <paramref name="values"/>, zero-padded when it is shorter.
    /// </summary>
    public static Vector<T> PadOrTruncate(Vector<T> values, int length)
    {
        int count = Math.Min(values.Length, length);
        if (count == length)
        {
            return values.GetSubVector(0, length);
        }

        if (count == 0)
        {
            return new Vector<T>(length);
        }

        if (IsDirectCpu())
        {
            var result = new Vector<T>(length);
            values.AsSpan().Slice(0, count).CopyTo(result.AsWritableSpan());
            return result;
        }

        var padded = AiDotNetEngine.Current.TensorConcatenate(
            new[] { values.GetSubVector(0, count).AsTensor(), new Tensor<T>(new[] { length - count }) }, 0);
        return padded.ToVector();
    }

    /// <summary>
    /// A 0/1 vector of length <paramref name="length"/> that is 1 at indices in [start, end).
    /// </summary>
    public static Tensor<T> RangeIndicator(int length, int start, int end)
    {
        if (IsDirectCpu())
        {
            var result = new Tensor<T>(new[] { length });
            int lo = Math.Max(0, start);
            int hi = Math.Min(length, end);
            if (hi > lo)
            {
                result.AsWritableSpan().Slice(lo, hi - lo).Fill(NumOps.One);
            }
            return result;
        }

        var engine = AiDotNetEngine.Current;
        // Compare indices in int: Half cannot represent every index above 2048
        var indices = engine.TensorArange<int>(0, length, 1);
        var atOrAfterStart = engine.TensorGreaterThan(indices, start - 1);
        var beforeEnd = engine.TensorLessThan(indices, end);
        return engine.TensorMultiply(atOrAfterStart, beforeEnd).Cast<T>();
    }

    /// <summary>
    /// (x - min) / (max - min), with a range below <paramref name="minimumRange"/> replaced by 1.
    /// </summary>
    public static Tensor<T> MinMaxNormalize(Tensor<T> values, double minimumRange)
    {
        if (values.Length == 0)
        {
            return values;
        }

        if (IsDirectCpu() && IsDirectTensor(values) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                double minV = Unsafe.Add(ref src, 0);
                double maxV = minV;
                bool hasNaN = double.IsNaN(minV);
                for (int i = 1; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (double.IsNaN(v)) { hasNaN = true; break; }
                    if (v < minV) minV = v;
                    if (v > maxV) maxV = v;
                }
                if (!hasNaN)
                {
                    double rangeD = maxV - minV;
                    if (rangeD < minimumRange) rangeD = 1.0;
                    double invRange = 1.0 / rangeD;
                    var result = new Tensor<T>(values.Shape.ToArray());
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = (Unsafe.Add(ref src, i) - minV) * invRange;
                    }
                    return result;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                float minV = Unsafe.Add(ref src, 0);
                float maxV = minV;
                bool hasNaN = float.IsNaN(minV);
                for (int i = 1; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (float.IsNaN(v)) { hasNaN = true; break; }
                    if (v < minV) minV = v;
                    if (v > maxV) maxV = v;
                }
                if (!hasNaN)
                {
                    float rangeF = maxV - minV;
                    if (rangeF < (float)minimumRange) rangeF = 1.0f;
                    float invRange = 1.0f / rangeF;
                    var result = new Tensor<T>(values.Shape.ToArray());
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = (Unsafe.Add(ref src, i) - minV) * invRange;
                    }
                    return result;
                }
            }
        }

        var engine = AiDotNetEngine.Current;
        T minValue = engine.TensorMinValue(values);
        T range = NumOps.Subtract(engine.TensorMaxValue(values), minValue);
        if (NumOps.LessThan(range, NumOps.FromDouble(minimumRange)))
        {
            range = NumOps.One;
        }

        return engine.TensorDivideScalar(engine.TensorSubtractScalar(values, minValue), range);
    }

    /// <summary>
    /// Bilinear resize of a [height, width] map, sampling source coordinate i / target * source along each axis
    /// (clamped at the last row and column), as R_h * map * R_w^T with per-axis interpolation matrices.
    /// </summary>
    public static Tensor<T> BilinearResize(Tensor<T> map, int targetHeight, int targetWidth)
    {
        if (IsDirectCpu() && IsDirectTensor(map) && map.Rank == 2 && targetHeight > 0 && targetWidth > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int srcH = map.Shape[0];
            int srcW = map.Shape[1];
            var result = new Tensor<T>(new[] { targetHeight, targetWidth });
            if (srcH == 0 || srcW == 0) return result;

            var colLo = ArrayPool<int>.Shared.Rent(targetWidth);
            var colHi = ArrayPool<int>.Shared.Rent(targetWidth);
            if (typeof(T) == typeof(double))
            {
                var colFrac = ArrayPool<double>.Shared.Rent(targetWidth);
                try
                {
                    double invW = 1.0 / targetWidth;
                    double invH = 1.0 / targetHeight;
                    int maxCol = srcW - 1;
                    int maxRow = srcH - 1;
                    for (int j = 0; j < targetWidth; j++)
                    {
                        long prod = (long)j * srcW;
                        int lo = (int)(prod / targetWidth);
                        if (lo > maxCol) lo = maxCol;
                        colLo[j] = lo;
                        colHi[j] = lo < maxCol ? lo + 1 : maxCol;
                        colFrac[j] = (prod % targetWidth) * invW;
                    }

                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(map.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < targetHeight; i++)
                    {
                        long prod = (long)i * srcH;
                        int rLo = (int)(prod / targetHeight);
                        if (rLo > maxRow) rLo = maxRow;
                        int rHi = rLo < maxRow ? rLo + 1 : maxRow;
                        double rFrac = (prod % targetHeight) * invH;
                        double rComp = 1.0 - rFrac;
                        int rowLoOff = rLo * srcW;
                        int rowHiOff = rHi * srcW;
                        int dstOff = i * targetWidth;
                        for (int j = 0; j < targetWidth; j++)
                        {
                            int cLo = colLo[j];
                            int cHi = colHi[j];
                            double cf = colFrac[j];
                            double cc = 1.0 - cf;
                            // Where both neighbours on an axis are the same sample, that sample is used as is:
                            // splitting it into two weighted halves would round a subnormal to zero and turn
                            // an infinity into NaN (0 * inf), unlike weights that sum to one first.
                            double top = cLo == cHi
                                ? Unsafe.Add(ref src, rowLoOff + cLo)
                                : cc * Unsafe.Add(ref src, rowLoOff + cLo) + cf * Unsafe.Add(ref src, rowLoOff + cHi);
                            if (rLo == rHi)
                            {
                                Unsafe.Add(ref dst, dstOff + j) = top;
                                continue;
                            }

                            double bot = cLo == cHi
                                ? Unsafe.Add(ref src, rowHiOff + cLo)
                                : cc * Unsafe.Add(ref src, rowHiOff + cLo) + cf * Unsafe.Add(ref src, rowHiOff + cHi);
                            Unsafe.Add(ref dst, dstOff + j) = rComp * top + rFrac * bot;
                        }
                    }
                    return result;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(colLo);
                    ArrayPool<int>.Shared.Return(colHi);
                    ArrayPool<double>.Shared.Return(colFrac);
                }
            }
            else
            {
                var colFrac = ArrayPool<float>.Shared.Rent(targetWidth);
                try
                {
                    float invW = 1.0f / targetWidth;
                    float invH = 1.0f / targetHeight;
                    int maxCol = srcW - 1;
                    int maxRow = srcH - 1;
                    for (int j = 0; j < targetWidth; j++)
                    {
                        long prod = (long)j * srcW;
                        int lo = (int)(prod / targetWidth);
                        if (lo > maxCol) lo = maxCol;
                        colLo[j] = lo;
                        colHi[j] = lo < maxCol ? lo + 1 : maxCol;
                        colFrac[j] = (prod % targetWidth) * invW;
                    }

                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(map.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < targetHeight; i++)
                    {
                        long prod = (long)i * srcH;
                        int rLo = (int)(prod / targetHeight);
                        if (rLo > maxRow) rLo = maxRow;
                        int rHi = rLo < maxRow ? rLo + 1 : maxRow;
                        float rFrac = (prod % targetHeight) * invH;
                        float rComp = 1.0f - rFrac;
                        int rowLoOff = rLo * srcW;
                        int rowHiOff = rHi * srcW;
                        int dstOff = i * targetWidth;
                        for (int j = 0; j < targetWidth; j++)
                        {
                            int cLo = colLo[j];
                            int cHi = colHi[j];
                            float cf = colFrac[j];
                            float cc = 1.0f - cf;
                            // Where both neighbours on an axis are the same sample, that sample is used as is:
                            // splitting it into two weighted halves would round a subnormal to zero and turn
                            // an infinity into NaN (0 * inf), unlike weights that sum to one first.
                            float top = cLo == cHi
                                ? Unsafe.Add(ref src, rowLoOff + cLo)
                                : cc * Unsafe.Add(ref src, rowLoOff + cLo) + cf * Unsafe.Add(ref src, rowLoOff + cHi);
                            if (rLo == rHi)
                            {
                                Unsafe.Add(ref dst, dstOff + j) = top;
                                continue;
                            }

                            float bot = cLo == cHi
                                ? Unsafe.Add(ref src, rowHiOff + cLo)
                                : cc * Unsafe.Add(ref src, rowHiOff + cLo) + cf * Unsafe.Add(ref src, rowHiOff + cHi);
                            Unsafe.Add(ref dst, dstOff + j) = rComp * top + rFrac * bot;
                        }
                    }
                    return result;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(colLo);
                    ArrayPool<int>.Shared.Return(colHi);
                    ArrayPool<float>.Shared.Return(colFrac);
                }
            }
        }

        var engine = AiDotNetEngine.Current;
        var rows = InterpolationMatrix(map.Shape[0], targetHeight);
        var columns = InterpolationMatrix(map.Shape[1], targetWidth);
        return engine.TensorMatMul(engine.TensorMatMul(rows, map), engine.TensorTranspose(columns));
    }

    /// <summary>
    /// The [target, source] linear-interpolation matrix: row i weighs (1 - f) at floor(s) and f at
    /// min(floor(s) + 1, source - 1), where s = i / target * source and f = s - floor(s).
    /// </summary>
    private static Tensor<T> InterpolationMatrix(int source, int target)
    {
        var engine = AiDotNetEngine.Current;
        var lower = Enumerable.Range(0, target).Select(i => Math.Min((int)((long)i * source / target), source - 1)).ToArray();
        var upper = lower.Select(index => Math.Min(index + 1, source - 1)).ToArray();
        var lowerIndex = new Tensor<int>(lower, new[] { target });

        // f = s - floor(s) = ((i * source) mod target) / target, from int index arithmetic (an index tensor in Half
        // cannot represent positions above 2048, so s - floor(s) taken in T loses the fraction)
        var remainders = Enumerable.Range(0, target).Select(i => (int)((long)i * source % target)).ToArray();
        var fraction = engine.TensorDivideScalar(
            new Tensor<int>(remainders, new[] { target }).Cast<T>(), NumOps.FromDouble(target)).Reshape(new[] { target, 1 });
        var complement = engine.TensorSubtract(engine.TensorFullLike(fraction, NumOps.One), fraction);

        var identity = engine.TensorEye<T>(source);
        var lowerRows = engine.TensorIndexSelect(identity, lowerIndex, 0);
        var upperRows = engine.TensorIndexSelect(identity, new Tensor<int>(upper, new[] { target }), 0);
        var shape = new[] { target, source };
        return engine.TensorAdd(
            engine.TensorMultiply(lowerRows, engine.TensorBroadcastTo(complement, shape)),
            engine.TensorMultiply(upperRows, engine.TensorBroadcastTo(fraction, shape)));
    }

    private readonly struct DescendingDoubleIndexComparer : IComparer<int>
    {
        private readonly double[] _values;
        public DescendingDoubleIndexComparer(double[] values) => _values = values;
        public int Compare(int x, int y)
        {
            double vx = _values[x];
            double vy = _values[y];
            if (vy > vx) return 1;
            if (vy < vx) return -1;
            return x.CompareTo(y);
        }
    }

    private readonly struct DescendingFloatIndexComparer : IComparer<int>
    {
        private readonly float[] _values;
        public DescendingFloatIndexComparer(float[] values) => _values = values;
        public int Compare(int x, int y)
        {
            float vx = _values[x];
            float vy = _values[y];
            if (vy > vx) return 1;
            if (vy < vx) return -1;
            return x.CompareTo(y);
        }
    }
}
