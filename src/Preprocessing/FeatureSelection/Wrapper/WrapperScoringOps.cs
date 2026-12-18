using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection.Wrapper;

/// <summary>
/// Whole-tensor default scorers shared by the wrapper feature selectors, generic in <typeparamref name="T"/>.
/// Scores are returned in <typeparamref name="T"/>; the scalar helpers below let the selectors' per-candidate search
/// loops compare and combine scores without element-wise numeric-operation calls.
/// </summary>
internal static class WrapperScoringOps
{
    private const double Epsilon = 1e-10;

    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>The given columns of <paramref name="data"/> as an [n, k] tensor.</summary>
    public static Tensor<T> Columns<T>(Matrix<T> data, int[] features)
    {
        if (CanUseDirectCpu<T>())
        {
            int n = data.Rows;
            int cols = data.Columns;
            int k = features.Length;
            var outArr = new T[checked(n * k)];
            var src = data.AsSpan();
            for (int j = 0; j < k; j++)
            {
                if ((uint)features[j] >= (uint)cols) goto Fallback;
            }

            for (int i = 0; i < n; i++)
            {
                int srcOff = i * cols;
                int dstOff = i * k;
                for (int j = 0; j < k; j++)
                {
                    outArr[dstOff + j] = src[srcOff + features[j]];
                }
            }

            return new Tensor<T>(outArr, new[] { n, k });
        }

    Fallback:
        return Tensor<T>.FromMatrix(PreprocessingTensorOps.SelectColumns(data, features));
    }

    /// <summary>
    /// |Pearson r| of each given column with <paramref name="target"/>, as [k]; 0 when the column's or the target's
    /// centred sum of squares is not above 1e-10.
    /// </summary>
    public static Tensor<T> AbsTargetCorrelations<T>(Matrix<T> data, Vector<T> target, int[] features) =>
        AiDotNetEngine.Current.TensorAbs(
            PreprocessingTensorOps.TargetCorrelations(Columns(data, features), Tensor<T>.FromVector(target), Epsilon));

    /// <summary>|Pearson r| of column <paramref name="feature"/> with the target (see <see cref="AbsTargetCorrelations{T}"/>).</summary>
    public static T AbsTargetCorrelation<T>(Matrix<T> data, Vector<T> target, int feature) =>
        AbsTargetCorrelations(data, target, new[] { feature }).GetFlat(0);

    /// <summary>
    /// |Pearson r| of column <paramref name="feature"/> with <paramref name="target"/>; 0 when
    /// <c>sqrt(sxx * syy)</c> is not above 1e-10.
    /// </summary>
    public static T AbsTargetCorrelationWithDenominatorGuard<T>(Matrix<T> data, Vector<T> target, int feature) =>
        AiDotNetEngine.Current.TensorAbs(PreprocessingTensorOps.CorrelationsWithDenominatorGuard(
            Columns(data, new[] { feature }), Tensor<T>.FromVector(target), Epsilon)).GetFlat(0);

    /// <summary>Mean of <see cref="AbsTargetCorrelations{T}"/> over the given (non-empty) columns.</summary>
    public static T MeanAbsTargetCorrelation<T>(Matrix<T> data, Vector<T> target, int[] features) =>
        AiDotNetEngine.Current.TensorMean(AbsTargetCorrelations(data, target, features));

    /// <summary>
    /// Pearson r between columns <paramref name="first"/> and <paramref name="second"/>; 0 when either centred sum
    /// of squares is not above 1e-10.
    /// </summary>
    public static T ColumnCorrelation<T>(Matrix<T> data, int first, int second) =>
        PreprocessingTensorOps.TargetCorrelations(
            Columns(data, new[] { first }), Tensor<T>.FromVector(data.GetColumn(second)), Epsilon).GetFlat(0);

    /// <summary>
    /// Pearson r between columns <paramref name="first"/> and <paramref name="second"/>; 0 when
    /// <c>sqrt(sxx * syy)</c> is not above 1e-10.
    /// </summary>
    public static T ColumnCorrelationWithDenominatorGuard<T>(Matrix<T> data, int first, int second) =>
        PreprocessingTensorOps.CorrelationsWithDenominatorGuard(
            Columns(data, new[] { first }), Tensor<T>.FromVector(data.GetColumn(second)), Epsilon).GetFlat(0);

    /// <summary>
    /// Mean |Pearson r| over the pairs (i &lt; j) of the given columns, a pair scoring 0 when either centred sum of
    /// squares is not above 1e-10; 0 when there are fewer than two columns.
    /// </summary>
    public static T MeanAbsPairCorrelation<T>(Matrix<T> data, int[] features)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int k = features.Length;
        if (k < 2)
            return ops.Zero;

        if (CanUseDirectCpuReal<T>() && data.Rows > 0)
        {
            if (TryMeanAbsPairCorrelationDirect(data, features, denominatorGuard: false, out T direct))
                return direct;
        }

        var engine = AiDotNetEngine.Current;
        var centered = FilterStatisticTensorOps.CenterColumns(Columns(data, features));
        var sumOfSquares = SelectorTensorOps.ColumnSumOfSquares(centered);
        var varying = engine.TensorGreaterThan(sumOfSquares, PreprocessingTensorOps.Tolerance<T>(Epsilon));
        var safe = engine.TensorWhere(varying, sumOfSquares, PreprocessingTensorOps.Filled(new[] { k }, ops.One));
        var products = engine.TensorMatMul(engine.TensorTranspose(centered), centered);
        // sqrt(a) sqrt(b) rather than sqrt(a b): the product of two sums of squares overflows Half long before either
        var root = engine.TensorSqrt(safe);
        var correlation = engine.TensorDivide(products, engine.TensorOuter(root, root));
        var counted = engine.TensorMultiply(engine.TensorOuter(varying, varying), SelectorTensorOps.StrictUpperMask<T>(k));
        // Selected, not multiplied by the 0/1 mask: a column holding a NaN fails the guard, as in the loop this
        // replaced (NaN > 1e-10 is false, so its pairs count 0), but 0 * NaN would put the NaN back into the sum
        T total = engine.TensorSum(SelectorTensorOps.ZeroUnless(counted, engine.TensorAbs(correlation)));
        return ops.Divide(total, ops.FromDouble(k * (k - 1) / 2));
    }

    private static bool TryMeanAbsPairCorrelationDirect<T>(Matrix<T> data, int[] features, bool denominatorGuard, out T result)
    {
        int n = data.Rows;
        int cols = data.Columns;
        int k = features.Length;
        for (int j = 0; j < k; j++)
        {
            if ((uint)features[j] >= (uint)cols)
            {
                result = MathHelper.GetNumericOperations<T>().Zero;
                return false;
            }
        }

        int pairs = k * (k - 1) / 2;
        if (typeof(T) == typeof(double))
        {
            double[] means = ArrayPool<double>.Shared.Rent(k);
            double[] roots = ArrayPool<double>.Shared.Rent(k);
            double[] centered = ArrayPool<double>.Shared.Rent(n * k);
            try
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                Array.Clear(means, 0, k);
                for (int i = 0; i < n; i++)
                {
                    int srcOff = i * cols;
                    for (int j = 0; j < k; j++) means[j] += Unsafe.Add(ref src, srcOff + features[j]);
                }

                for (int j = 0; j < k; j++) means[j] /= n;

                // Store column-major in centered [k, n] for cache-friendly pairwise dot products.
                for (int i = 0; i < n; i++)
                {
                    int srcOff = i * cols;
                    for (int j = 0; j < k; j++)
                    {
                        centered[j * n + i] = Unsafe.Add(ref src, srcOff + features[j]) - means[j];
                    }
                }

                for (int j = 0; j < k; j++)
                {
                    int off = j * n;
                    double ss = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = centered[off + i];
                        ss += d * d;
                    }

                    if (!denominatorGuard)
                    {
                        roots[j] = ss > Epsilon ? Math.Sqrt(ss) : -1.0;
                    }
                    else
                    {
                        roots[j] = ss >= 0.0 ? Math.Sqrt(ss) : -1.0;
                    }
                }

                double total = 0.0;
                for (int a = 0; a < k; a++)
                {
                    double ra = roots[a];
                    if (ra < 0.0) continue;
                    int offA = a * n;
                    for (int b = a + 1; b < k; b++)
                    {
                        double rb = roots[b];
                        if (rb < 0.0) continue;
                        double denom = ra * rb;
                        if (denominatorGuard && !(denom > Epsilon)) continue;
                        int offB = b * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++) dot += centered[offA + i] * centered[offB + i];
                        total += Math.Abs(dot / denom);
                    }
                }

                double avg = total / pairs;
                result = Unsafe.As<double, T>(ref avg);
                return true;
            }
            finally
            {
                ArrayPool<double>.Shared.Return(means);
                ArrayPool<double>.Shared.Return(roots);
                ArrayPool<double>.Shared.Return(centered);
            }
        }
        else
        {
            const float eps = (float)Epsilon;
            float[] means = ArrayPool<float>.Shared.Rent(k);
            float[] roots = ArrayPool<float>.Shared.Rent(k);
            float[] centered = ArrayPool<float>.Shared.Rent(n * k);
            try
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                Array.Clear(means, 0, k);
                for (int i = 0; i < n; i++)
                {
                    int srcOff = i * cols;
                    for (int j = 0; j < k; j++) means[j] += Unsafe.Add(ref src, srcOff + features[j]);
                }

                for (int j = 0; j < k; j++) means[j] /= n;

                for (int i = 0; i < n; i++)
                {
                    int srcOff = i * cols;
                    for (int j = 0; j < k; j++)
                    {
                        centered[j * n + i] = Unsafe.Add(ref src, srcOff + features[j]) - means[j];
                    }
                }

                for (int j = 0; j < k; j++)
                {
                    int off = j * n;
                    float ss = 0f;
                    for (int i = 0; i < n; i++)
                    {
                        float d = centered[off + i];
                        ss += d * d;
                    }

                    if (!denominatorGuard)
                    {
                        roots[j] = ss > eps ? (float)Math.Sqrt(ss) : -1f;
                    }
                    else
                    {
                        roots[j] = ss >= 0f ? (float)Math.Sqrt(ss) : -1f;
                    }
                }

                float total = 0f;
                for (int a = 0; a < k; a++)
                {
                    float ra = roots[a];
                    if (ra < 0f) continue;
                    int offA = a * n;
                    for (int b = a + 1; b < k; b++)
                    {
                        float rb = roots[b];
                        if (rb < 0f) continue;
                        float denom = ra * rb;
                        if (denominatorGuard && !(denom > eps)) continue;
                        int offB = b * n;
                        float dot = 0f;
                        for (int i = 0; i < n; i++) dot += centered[offA + i] * centered[offB + i];
                        total += Math.Abs(dot / denom);
                    }
                }

                float avg = total / pairs;
                result = Unsafe.As<float, T>(ref avg);
                return true;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(means);
                ArrayPool<float>.Shared.Return(roots);
                ArrayPool<float>.Shared.Return(centered);
            }
        }
    }

    /// <summary>
    /// Ordinary least-squares slopes of <paramref name="y"/> ([m]) on <paramref name="x"/> ([m, k]) with an
    /// intercept, like scikit-learn's <c>LinearRegression</c>: the minimum-norm solution on the centred data
    /// through the SVD, ignoring singular values not above 1e-10 times the largest. Returns the slopes [k] and, in
    /// <paramref name="xMean"/> ([1, k]) and <paramref name="yMean"/>, the means that give the intercept.
    /// </summary>
    public static Tensor<T> LeastSquaresSlopes<T>(Tensor<T> x, Tensor<T> y, out Tensor<T> xMean, out T yMean)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = x.Shape[0];
        int k = x.Shape[1];
        xMean = engine.ReduceMean(x, new[] { 0 }, true);
        yMean = engine.TensorMean(y);
        var xc = engine.TensorSubtract(x, xMean);
        var yc = engine.Reshape(engine.TensorSubtractScalar(y, yMean), new[] { m, 1 });

        var (u, s, vh) = PreprocessingTensorOps.Svd(xc, false);
        int rank = s.Length;
        var kept = engine.TensorGreaterThan(s, ops.Multiply(engine.TensorMaxValue(s), PreprocessingTensorOps.Tolerance<T>(Epsilon)));
        var safe = engine.TensorWhere(kept, s, PreprocessingTensorOps.Filled(new[] { rank }, ops.One));
        var inverse = engine.TensorMultiply(kept, engine.TensorReciprocal(safe));
        var projections = engine.Reshape(engine.TensorMatMul(engine.TensorTranspose(u), yc), new[] { rank });
        var scaled = engine.Reshape(engine.TensorMultiply(inverse, projections), new[] { rank, 1 });
        return engine.Reshape(engine.TensorMatMul(engine.TensorTranspose(vh), scaled), new[] { k });
    }

    /// <summary>
    /// Predictions <c>yMean + (x - xMean) slopes</c> ([m]) of a <see cref="LeastSquaresSlopes{T}"/> fit.
    /// </summary>
    public static Tensor<T> Predict<T>(Tensor<T> x, Tensor<T> slopes, Tensor<T> xMean, T yMean)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(slopes) && IsDense(xMean)
            && x.Rank == 2 && slopes.Length == x.Shape[1] && xMean.Length == x.Shape[1])
        {
            int mRows = x.Shape[0];
            int kCols = x.Shape[1];
            var outArr = new T[mRows];
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(slopes.AsSpan()));
                ref double xmRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xMean.AsSpan()));
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                double ym = Unsafe.As<T, double>(ref yMean);
                for (int i = 0; i < mRows; i++)
                {
                    int rowOff = i * kCols;
                    double dot = 0.0;
                    for (int j = 0; j < kCols; j++)
                    {
                        dot += (Unsafe.Add(ref xRef, rowOff + j) - Unsafe.Add(ref xmRef, j)) * Unsafe.Add(ref sRef, j);
                    }

                    Unsafe.Add(ref oRef, i) = dot + ym;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(slopes.AsSpan()));
                ref float xmRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xMean.AsSpan()));
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float ym = Unsafe.As<T, float>(ref yMean);
                for (int i = 0; i < mRows; i++)
                {
                    int rowOff = i * kCols;
                    float dot = 0f;
                    for (int j = 0; j < kCols; j++)
                    {
                        dot += (Unsafe.Add(ref xRef, rowOff + j) - Unsafe.Add(ref xmRef, j)) * Unsafe.Add(ref sRef, j);
                    }

                    Unsafe.Add(ref oRef, i) = dot + ym;
                }
            }

            return new Tensor<T>(outArr, new[] { mRows });
        }

        var engine = AiDotNetEngine.Current;
        int m = x.Shape[0];
        int k = x.Shape[1];
        var fitted = engine.TensorMatMul(engine.TensorSubtract(x, xMean), engine.Reshape(slopes, new[] { k, 1 }));
        return engine.TensorAddScalar(engine.Reshape(fitted, new[] { m }), yMean);
    }

    /// <summary>
    /// Coefficient of determination <c>1 - SS_res / SS_tot</c> of <paramref name="predictions"/> for
    /// <paramref name="y"/> (both [m]); 0 when <c>SS_tot</c> is not above 1e-10.
    /// </summary>
    public static T RSquared<T>(Tensor<T> y, Tensor<T> predictions)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(y) && IsDense(predictions) && y.Length == predictions.Length && y.Length > 0)
        {
            int n = y.Length;
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(predictions.AsSpan()));
                double mean = 0.0;
                for (int i = 0; i < n; i++) mean += Unsafe.Add(ref yRef, i);
                mean /= n;
                double ssRes = 0.0;
                double ssTot = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double yi = Unsafe.Add(ref yRef, i);
                    double r = yi - Unsafe.Add(ref pRef, i);
                    double t = yi - mean;
                    ssRes += r * r;
                    ssTot += t * t;
                }

                double r2 = ssTot > Epsilon ? 1.0 - (ssRes / ssTot) : 0.0;
                return Unsafe.As<double, T>(ref r2);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(predictions.AsSpan()));
                float mean = 0f;
                for (int i = 0; i < n; i++) mean += Unsafe.Add(ref yRef, i);
                mean /= n;
                float ssRes = 0f;
                float ssTot = 0f;
                for (int i = 0; i < n; i++)
                {
                    float yi = Unsafe.Add(ref yRef, i);
                    float r = yi - Unsafe.Add(ref pRef, i);
                    float t = yi - mean;
                    ssRes += r * r;
                    ssTot += t * t;
                }

                float r2 = ssTot > (float)Epsilon ? 1f - (ssRes / ssTot) : 0f;
                return Unsafe.As<float, T>(ref r2);
            }
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T ssResT = PreprocessingTensorOps.SumOfSquares(engine.TensorSubtract(y, predictions));
        T ssTotT = PreprocessingTensorOps.SumOfSquares(engine.TensorSubtractScalar(y, engine.TensorMean(y)));
        return ops.GreaterThan(ssTotT, PreprocessingTensorOps.Tolerance<T>(Epsilon))
            ? ops.Subtract(ops.One, ops.Divide(ssResT, ssTotT))
            : ops.Zero;
    }

    /// <summary>
    /// <paramref name="x"/> ([m] or [m, k]) without its rows <paramref name="start"/> .. <paramref name="end"/> - 1.
    /// </summary>
    public static Tensor<T> ExcludeRows<T>(Tensor<T> x, int start, int end)
    {
        if (CanUseDirectCpu<T>() && IsDense(x) && (x.Rank == 1 || x.Rank == 2)
            && start >= 0 && end >= start && end <= x.Shape[0])
        {
            int mRows = x.Shape[0];
            int kCols = x.Rank == 1 ? 1 : x.Shape[1];
            int outRows = mRows - (end - start);
            var outArr = new T[checked(outRows * kCols)];
            var src = x.AsSpan();
            var dst = outArr.AsSpan();
            if (start > 0) src.Slice(0, start * kCols).CopyTo(dst.Slice(0, start * kCols));
            if (end < mRows) src.Slice(end * kCols, (mRows - end) * kCols).CopyTo(dst.Slice(start * kCols));
            return x.Rank == 1 ? new Tensor<T>(outArr, new[] { outRows }) : new Tensor<T>(outArr, new[] { outRows, kCols });
        }

        var engine = AiDotNetEngine.Current;
        int m = x.Shape[0];
        var parts = new List<Tensor<T>>();
        if (start > 0)
            parts.Add(RowBlock(x, 0, start));
        if (end < m)
            parts.Add(RowBlock(x, end, m - end));
        return parts.Count == 1 ? parts[0] : engine.TensorConcatenate(parts.ToArray(), 0);
    }

    /// <summary>Rows <paramref name="start"/> .. <paramref name="start"/> + <paramref name="count"/> - 1 of an [m] or [m, k] tensor.</summary>
    public static Tensor<T> RowBlock<T>(Tensor<T> x, int start, int count)
    {
        if (CanUseDirectCpu<T>() && IsDense(x) && (x.Rank == 1 || x.Rank == 2)
            && start >= 0 && count >= 0 && start + count <= x.Shape[0])
        {
            int kCols = x.Rank == 1 ? 1 : x.Shape[1];
            var outArr = new T[checked(count * kCols)];
            if (count > 0 && kCols > 0)
            {
                x.AsSpan().Slice(start * kCols, count * kCols).CopyTo(outArr);
            }

            return x.Rank == 1 ? new Tensor<T>(outArr, new[] { count }) : new Tensor<T>(outArr, new[] { count, kCols });
        }

        return x.Rank == 1
            ? AiDotNetEngine.Current.TensorSlice(x, new[] { start }, new[] { count })
            : AiDotNetEngine.Current.TensorSlice(x, new[] { start, 0 }, new[] { count, x.Shape[1] });
    }

    /// <summary>
    /// In-sample R^2 of the least-squares fit (with intercept) of <paramref name="target"/> on the given columns,
    /// scikit-learn's <c>LinearRegression().fit(X, y).score(X, y)</c>.
    /// </summary>
    public static T LinearRegressionRSquared<T>(Matrix<T> data, Vector<T> target, int[] features)
    {
        var x = Columns(data, features);
        var y = Tensor<T>.FromVector(target);
        var slopes = LeastSquaresSlopes(x, y, out var xMean, out T yMean);
        return RSquared(y, Predict(x, slopes, xMean, yMean));
    }

    /// <summary>A double constant as <typeparamref name="T"/>.</summary>
    public static T Scalar<T>(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);

    /// <summary><c>a + b</c>.</summary>
    public static T Add<T>(T a, T b) => MathHelper.GetNumericOperations<T>().Add(a, b);

    /// <summary><c>a - b</c>.</summary>
    public static T Subtract<T>(T a, T b) => MathHelper.GetNumericOperations<T>().Subtract(a, b);

    /// <summary><c>a * b</c>.</summary>
    public static T Multiply<T>(T a, T b) => MathHelper.GetNumericOperations<T>().Multiply(a, b);

    /// <summary><c>a / b</c>.</summary>
    public static T Divide<T>(T a, T b) => MathHelper.GetNumericOperations<T>().Divide(a, b);

    /// <summary><c>e^x</c>.</summary>
    public static T Exp<T>(T x) => MathHelper.GetNumericOperations<T>().Exp(x);

    /// <summary>Whether <c>a &gt; b</c>.</summary>
    public static bool IsAbove<T>(T a, T b) => MathHelper.GetNumericOperations<T>().GreaterThan(a, b);

    /// <summary>Whether <c>a &gt;= b</c>.</summary>
    public static bool IsAtLeast<T>(T a, T b) => MathHelper.GetNumericOperations<T>().GreaterThanOrEquals(a, b);

    /// <summary>Whether <c>a &lt; b</c>.</summary>
    public static bool IsBelow<T>(T a, T b) => MathHelper.GetNumericOperations<T>().LessThan(a, b);

    /// <summary>The larger of <paramref name="a"/> and <paramref name="b"/> (<paramref name="a"/> on ties).</summary>
    public static T Max<T>(T a, T b) => IsAbove(b, a) ? b : a;

    /// <summary>
    /// The next <paramref name="count"/> values of <paramref name="random"/>.NextDouble(), in draw order. The
    /// metaheuristic selectors draw their random numbers through this, in the order master's scalar loops drew
    /// them, so a seeded run keeps reproducing the same search (a bulk engine draw seeded per vector would
    /// consume the generator differently).
    /// </summary>
    public static double[] NextDoubles(Random random, int count)
    {
        var draws = new double[count];
        for (int i = 0; i < count; i++)
            draws[i] = random.NextDouble();
        return draws;
    }

    /// <summary>
    /// The next <paramref name="count"/> draws of <paramref name="random"/>.NextDouble() (in draw order, see
    /// <see cref="NextDoubles"/>) as a 1-D tensor in T: the generator yields doubles, converted once as a whole.
    /// </summary>
    public static Tensor<T> Draws<T>(Random random, int count) => FromDraws<T>(NextDoubles(random, count));

    /// <summary>Uniform draws already taken from a generator, as a 1-D tensor in T (converted once as a whole).</summary>
    public static Tensor<T> FromDraws<T>(double[] draws)
    {
        if (CanUseDirectCpuReal<T>() && GradientTape<double>.Current is null)
        {
            int n = draws.Length;
            var outArr = new T[n];
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++) Unsafe.Add(ref dRef, i) = draws[i];
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++) Unsafe.Add(ref dRef, i) = (float)draws[i];
            }

            return new Tensor<T>(outArr, new[] { n });
        }

        return new Tensor<double>((double[])draws.Clone(), new[] { draws.Length }).Cast<T>();
    }

    /// <summary>
    /// Every <paramref name="stride"/>-th entry of a 1-D tensor starting at <paramref name="offset"/>
    /// (entries <c>offset, offset + stride, ...</c>), for draws interleaved per dimension.
    /// </summary>
    public static Tensor<T> Strided<T>(Tensor<T> values, int stride, int offset)
    {
        if (CanUseDirectCpu<T>() && IsDense(values) && stride > 0 && offset >= 0 && offset < stride)
        {
            int cnt = values.Length / stride;
            var outArr = new T[cnt];
            var src = values.AsSpan();
            for (int i = 0; i < cnt; i++) outArr[i] = src[i * stride + offset];
            return new Tensor<T>(outArr, new[] { cnt });
        }

        var engine = AiDotNetEngine.Current;
        int count = values.Length / stride;
        return engine.Reshape(engine.TensorSliceAxis(engine.Reshape(values, new[] { count, stride }), 1, offset), new[] { count });
    }

    /// <summary><c>scale x + offset</c> element-wise.</summary>
    public static Tensor<T> Affine<T>(Tensor<T> x, T scale, T offset)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x))
        {
            int n = x.Length;
            var outArr = new T[n];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                double sc = Unsafe.As<T, double>(ref scale);
                double off = Unsafe.As<T, double>(ref offset);
                for (int i = 0; i < n; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) * sc + off;
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float sc = Unsafe.As<T, float>(ref scale);
                float off = Unsafe.As<T, float>(ref offset);
                for (int i = 0; i < n; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) * sc + off;
            }

            return new Tensor<T>(outArr, x._shape);
        }

        var engine = AiDotNetEngine.Current;
        return engine.TensorAddScalar(engine.TensorMultiplyScalar(x, scale), offset);
    }

    /// <summary>A 1-D tensor holding <paramref name="values"/>.</summary>
    public static Tensor<T> FromList<T>(IReadOnlyList<T> values)
    {
        var arr = new T[values.Count];
        for (int i = 0; i < arr.Length; i++) arr[i] = values[i];
        return new Tensor<T>(arr, new[] { arr.Length });
    }

    /// <summary>
    /// A [length] vector holding <paramref name="values"/> at their keys and <paramref name="fill"/> elsewhere.
    /// </summary>
    public static Vector<T> ScoresVector<T>(int length, T fill, IReadOnlyDictionary<int, T> values)
    {
        if (CanUseDirectCpu<T>())
        {
            var arr = new T[length];
            arr.AsSpan().Fill(fill);
            foreach (var kv in values)
            {
                if ((uint)kv.Key >= (uint)length) goto Fallback;
                arr[kv.Key] = kv.Value;
            }

            return new Vector<T>(arr);
        }

    Fallback:
        var result = PreprocessingTensorOps.Filled(new[] { length }, fill);
        if (values.Count > 0)
        {
            var keys = values.Keys.ToArray();
            var entries = new Tensor<T>(keys.Select(key => values[key]).ToArray(), new[] { keys.Length });
            result = AiDotNetEngine.Current.TensorIndexCopy(result, 0, new Tensor<int>(keys, new[] { keys.Length }), entries);
        }

        return result.ToVector();
    }

    /// <summary>
    /// A [length] vector holding <paramref name="values"/> ([keys.Length]) at <paramref name="keys"/> and
    /// <paramref name="fill"/> elsewhere.
    /// </summary>
    public static Vector<T> ScoresVector<T>(int length, T fill, int[] keys, Tensor<T> values)
    {
        if (CanUseDirectCpu<T>() && IsDense(values) && values.Length == keys.Length)
        {
            var arr = new T[length];
            arr.AsSpan().Fill(fill);
            var vSpan = values.AsSpan();
            for (int i = 0; i < keys.Length; i++)
            {
                int idx = keys[i];
                if ((uint)idx >= (uint)length) goto Fallback;
                arr[idx] = vSpan[i];
            }

            return new Vector<T>(arr);
        }

    Fallback:
        var result = PreprocessingTensorOps.Filled(new[] { length }, fill);
        if (keys.Length > 0)
        {
            result = AiDotNetEngine.Current.TensorIndexCopy(result, 0,
                new Tensor<int>((int[])keys.Clone(), new[] { keys.Length }), values);
        }

        return result.ToVector();
    }

    /// <summary>The entries of a 1-D tensor at <paramref name="positions"/>, as [positions.Length].</summary>
    public static Tensor<T> Gather<T>(Tensor<T> values, int[] positions)
    {
        if (CanUseDirectCpu<T>() && IsDense(values) && values.Rank == 1)
        {
            int n = values.Shape[0];
            var outArr = new T[positions.Length];
            var src = values.AsSpan();
            for (int i = 0; i < positions.Length; i++)
            {
                int idx = positions[i];
                if ((uint)idx >= (uint)n) goto Fallback;
                outArr[i] = src[idx];
            }

            return new Tensor<T>(outArr, new[] { positions.Length });
        }

    Fallback:
        return AiDotNetEngine.Current.TensorIndexSelect(values, new Tensor<int>((int[])positions.Clone(), new[] { positions.Length }), 0);
    }

    /// <summary>
    /// Mean |Pearson r| over the pairs (i &lt; j) of the given columns, a pair scoring 0 when <c>sqrt(sxx * syy)</c> is
    /// not above 1e-10; 0 when there are fewer than two columns.
    /// </summary>
    public static T MeanAbsPairCorrelationWithDenominatorGuard<T>(Matrix<T> data, int[] features)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int k = features.Length;
        if (k < 2)
            return ops.Zero;

        if (CanUseDirectCpuReal<T>() && data.Rows > 0)
        {
            if (TryMeanAbsPairCorrelationDirect(data, features, denominatorGuard: true, out T direct))
                return direct;
        }

        var engine = AiDotNetEngine.Current;
        var centered = FilterStatisticTensorOps.CenterColumns(Columns(data, features));
        var sumOfSquares = SelectorTensorOps.ColumnSumOfSquares(centered);
        // sqrt(a) sqrt(b) rather than sqrt(a b): the product of two sums of squares overflows Half long before either
        var root = engine.TensorSqrt(sumOfSquares);
        var denominator = engine.TensorOuter(root, root);
        var valid = engine.TensorGreaterThan(denominator, PreprocessingTensorOps.Tolerance<T>(Epsilon));
        var safe = engine.TensorWhere(valid, denominator, PreprocessingTensorOps.Filled(new[] { k, k }, ops.One));
        var correlation = engine.TensorDivide(engine.TensorMatMul(engine.TensorTranspose(centered), centered), safe);
        var counted = engine.TensorMultiply(valid, SelectorTensorOps.StrictUpperMask<T>(k));
        // Selected, not multiplied by the mask: see MeanAbsPairCorrelation
        T total = engine.TensorSum(SelectorTensorOps.ZeroUnless(counted, engine.TensorAbs(correlation)));
        return ops.Divide(total, ops.FromDouble(k * (k - 1) / 2));
    }

    /// <summary>A [length] 0/1 tensor with ones at <paramref name="features"/> (counted once per occurrence).</summary>
    public static Tensor<T> Membership<T>(int[] features, int length)
    {
        if (features.Length == 0)
            return PreprocessingTensorOps.Filled(new[] { length }, MathHelper.GetNumericOperations<T>().Zero);

        if (CanUseDirectCpuReal<T>())
        {
            var outArr = new T[length];
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < features.Length; i++)
                {
                    int idx = features[i];
                    if ((uint)idx >= (uint)length) goto Fallback;
                    Unsafe.Add(ref dRef, idx) += 1.0;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < features.Length; i++)
                {
                    int idx = features[i];
                    if ((uint)idx >= (uint)length) goto Fallback;
                    Unsafe.Add(ref dRef, idx) += 1f;
                }
            }

            return new Tensor<T>(outArr, new[] { length });
        }

    Fallback:
        var engine = AiDotNetEngine.Current;
        var oneHot = engine.TensorOneHot<T>(new Tensor<int>((int[])features.Clone(), new[] { features.Length }), length);
        return engine.ReduceSum(oneHot, new[] { 0 }, false);
    }

    /// <summary>A [rows, length] 0/1 tensor whose row r marks <paramref name="subsets"/>[r].</summary>
    public static Tensor<T> MembershipRows<T>(IReadOnlyList<int[]> subsets, int length)
    {
        if (CanUseDirectCpuReal<T>() && subsets.Count > 0)
        {
            int rows = subsets.Count;
            var outArr = new T[checked(rows * length)];
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int r = 0; r < rows; r++)
                {
                    var sub = subsets[r];
                    int rowOff = r * length;
                    for (int i = 0; i < sub.Length; i++)
                    {
                        int idx = sub[i];
                        if ((uint)idx >= (uint)length) goto Fallback;
                        Unsafe.Add(ref dRef, rowOff + idx) += 1.0;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int r = 0; r < rows; r++)
                {
                    var sub = subsets[r];
                    int rowOff = r * length;
                    for (int i = 0; i < sub.Length; i++)
                    {
                        int idx = sub[i];
                        if ((uint)idx >= (uint)length) goto Fallback;
                        Unsafe.Add(ref dRef, rowOff + idx) += 1f;
                    }
                }
            }

            return new Tensor<T>(outArr, new[] { rows, length });
        }

    Fallback:
        return AiDotNetEngine.Current.TensorStack(subsets.Select(subset => Membership<T>(subset, length)).ToArray(), 0);
    }

    /// <summary>The positions of the true entries of a mask, ascending.</summary>
    public static int[] Positions(bool[] mask)
    {
        int count = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i]) count++;
        }

        if (count == 0) return Array.Empty<int>();
        var result = new int[count];
        int w = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i]) result[w++] = i;
        }

        return result;
    }

    /// <summary>
    /// Per feature, the sum of the scores of the subsets ([rows] <paramref name="scores"/>) that contain it, as
    /// [length]; a subset adds nothing to the features it leaves out.
    /// </summary>
    public static Tensor<T> ScoreSums<T>(IReadOnlyList<int[]> subsets, Tensor<T> scores, int length)
    {
        if (subsets.Count == 0)
            return PreprocessingTensorOps.Filled(new[] { length }, MathHelper.GetNumericOperations<T>().Zero);

        if (CanUseDirectCpuReal<T>() && IsDense(scores) && scores.Length == subsets.Count)
        {
            int rows = subsets.Count;
            var outArr = new T[length];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int r = 0; r < rows; r++)
                {
                    var sub = subsets[r];
                    double sc = Unsafe.Add(ref sRef, r);
                    for (int i = 0; i < sub.Length; i++)
                    {
                        int idx = sub[i];
                        if ((uint)idx >= (uint)length) goto Fallback;
                        Unsafe.Add(ref dRef, idx) += sc;
                    }
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int r = 0; r < rows; r++)
                {
                    var sub = subsets[r];
                    float sc = Unsafe.Add(ref sRef, r);
                    for (int i = 0; i < sub.Length; i++)
                    {
                        int idx = sub[i];
                        if ((uint)idx >= (uint)length) goto Fallback;
                        Unsafe.Add(ref dRef, idx) += sc;
                    }
                }
            }

            return new Tensor<T>(outArr, new[] { length });
        }

    Fallback:
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var membership = MembershipRows<T>(subsets, length);
        var shape = new[] { subsets.Count, length };
        var contributions = engine.TensorWhere(engine.TensorGreaterThan(membership, ops.Zero),
            engine.TensorMultiply(membership, engine.TensorBroadcastTo(engine.Reshape(scores, new[] { subsets.Count, 1 }), shape)),
            PreprocessingTensorOps.Filled(shape, ops.Zero));
        return engine.ReduceSum(contributions, new[] { 0 }, false);
    }
}
