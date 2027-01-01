using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection;

/// <summary>
/// Whole-array engine helpers shared by the filter feature selectors: column gathers, arg-min/arg-max picks,
/// class one-hot encodings, per-feature test statistics (ANOVA, simple regression, two-sample moments)
/// and the survival functions of the F, Student t, chi-squared and normal distributions.
/// </summary>
/// <remarks>
/// Every helper works on whole tensors through <see cref="AiDotNetEngine.Current"/>, generic in T. The
/// distribution functions follow scipy.stats (<c>f.sf</c>, <c>t.sf</c>, <c>chi2.sf</c>, <c>norm.sf</c>), which
/// is what scikit-learn's univariate scorers (<c>f_classif</c>, <c>f_regression</c>, <c>chi2</c>) use.
/// </remarks>
internal static class FilterStatisticTensorOps
{
    // Lentz's method replaces a vanishing denominator with this value (Numerical Recipes, betacf FPMIN).
    private const double ContinuedFractionFloor = 1e-30;

    // Upper bound on continued-fraction terms; the expansion needs O(sqrt(max(a, b))) terms, so this
    // covers degrees of freedom far beyond any realistic sample size.
    private const int ContinuedFractionMaxTerms = 10000;

    // Relative change below which a continued-fraction term no longer moves the result (raised to a few ulps
    // of T for low-precision types, where rounding noise alone keeps the term ratio that far from 1).
    private const double ContinuedFractionTolerance = 1e-14;

    private static readonly double[] LanczosCoefficients =
    {
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    };

    private static bool IsDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    private static double LogGammaScalar(double z)
    {
        if (double.IsNaN(z))
            return double.NaN;
        if (double.IsPositiveInfinity(z))
            return double.PositiveInfinity;
        if (z <= 0.0)
            return double.PositiveInfinity;
        if (z < 0.5)
            return Math.Log(Math.PI / Math.Sin(Math.PI * z)) - LogGammaScalar(1.0 - z);

        z -= 1.0;
        double x = LanczosCoefficients[0];
        for (int i = 1; i < LanczosCoefficients.Length; i++)
            x += LanczosCoefficients[i] / (z + i);
        double t = z + 7.5;
        return 0.5 * Math.Log(2.0 * Math.PI) + (z + 0.5) * Math.Log(t) - t + Math.Log(x);
    }

    private static double BetaCfScalar(double a, double b, double x)
    {
        double qab = a + b;
        double qap = a + 1.0;
        double qam = a - 1.0;
        double c = 1.0;
        double d = 1.0 - qab * x / qap;
        if (Math.Abs(d) < ContinuedFractionFloor)
            d = ContinuedFractionFloor;
        d = 1.0 / d;
        double h = d;
        for (int m = 1; m <= ContinuedFractionMaxTerms; m++)
        {
            double m2 = 2.0 * m;
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if (Math.Abs(d) < ContinuedFractionFloor)
                d = ContinuedFractionFloor;
            c = 1.0 + aa / c;
            if (Math.Abs(c) < ContinuedFractionFloor)
                c = ContinuedFractionFloor;
            d = 1.0 / d;
            h *= d * c;

            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if (Math.Abs(d) < ContinuedFractionFloor)
                d = ContinuedFractionFloor;
            c = 1.0 + aa / c;
            if (Math.Abs(c) < ContinuedFractionFloor)
                c = ContinuedFractionFloor;
            d = 1.0 / d;
            double delta = d * c;
            h *= delta;
            if (Math.Abs(delta - 1.0) <= ContinuedFractionTolerance)
                break;
        }

        return h;
    }

    private static double RegularizedIncompleteBetaScalar(double a, double b, double x, double oneMinusX)
    {
        if (double.IsNaN(a) || double.IsNaN(b) || double.IsNaN(x) || double.IsNaN(oneMinusX))
            return double.NaN;
        if (x <= 0.0)
            return 0.0;
        if (oneMinusX <= 0.0)
            return 1.0;

        bool direct = x < (a + 1.0) / (a + b + 2.0);
        double aa = direct ? a : b;
        double bb = direct ? b : a;
        double xx = direct ? x : oneMinusX;
        double yy = direct ? oneMinusX : x;
        double xlogy1 = aa == 0.0 ? 0.0 : aa * Math.Log(xx);
        double xlogy2 = bb == 0.0 ? 0.0 : bb * Math.Log(yy);
        double logFront = LogGammaScalar(aa + bb) - LogGammaScalar(aa) - LogGammaScalar(bb) + xlogy1 + xlogy2;
        double partial = Math.Exp(logFront) * BetaCfScalar(aa, bb, xx) / aa;
        return direct ? partial : 1.0 - partial;
    }

    /// <summary>The data matrix as an [n, p] tensor.</summary>
    public static Tensor<T> AsTensor<T>(Matrix<T> data) => Tensor<T>.FromMatrix(data);

    /// <summary>The vector as an [n] tensor.</summary>
    public static Tensor<T> AsTensor<T>(Vector<T> values) => Tensor<T>.FromVector(values);

    /// <summary>Gathers the given columns of <paramref name="data"/> into a new matrix, in the given order.</summary>
    public static Matrix<T> SelectColumns<T>(Matrix<T> data, int[] columns)
    {
        int rows = data.Rows;
        int outCols = columns.Length;
        if (outCols == 0 || rows == 0)
            return new Matrix<T>(rows, outCols);

        if (IsDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int srcCols = data.Columns;
            bool allInRange = true;
            for (int c = 0; c < outCols; c++)
            {
                if ((uint)columns[c] >= (uint)srcCols)
                {
                    allInRange = false;
                    break;
                }
            }

            if (allInRange)
            {
                var result = new Matrix<T>(rows, outCols);
                ref T src = ref MemoryMarshal.GetReference(data.AsSpan());
                ref T dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
                for (int r = 0; r < rows; r++)
                {
                    int srcRow = r * srcCols;
                    int dstRow = r * outCols;
                    for (int c = 0; c < outCols; c++)
                    {
                        Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + columns[c]);
                    }
                }
                return result;
            }
        }

        var indices = new Tensor<int>((int[])columns.Clone(), new[] { outCols });
        return AiDotNetEngine.Current.TensorIndexSelect(Tensor<T>.FromMatrix(data), indices, 1).ToMatrix();
    }

    /// <summary>A tensor of the given shape with every element set to <paramref name="value"/>.</summary>
    public static Tensor<T> Filled<T>(int[] shape, T value)
    {
        var result = new Tensor<T>(shape);
        AiDotNetEngine.Current.TensorFill(result, value);
        return result;
    }

    /// <summary>A tensor shaped like <paramref name="like"/> with every element set to <paramref name="value"/>.</summary>
    public static Tensor<T> FilledLike<T>(Tensor<T> like, T value) => Filled(like.Shape.ToArray(), value);

    /// <summary>
    /// The values with NaN replaced by the smallest representable value, so a NaN orders below every number the
    /// way <see cref="Comparer{T}.Default"/> orders a NaN double (LINQ <c>OrderBy</c> puts it first, <c>OrderByDescending</c> last).
    /// </summary>
    public static Tensor<T> NaNAsLowest<T>(Tensor<T> values)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorWhere(engine.TensorIsNan(values), FilledLike(values, MathHelper.GetNumericOperations<T>().MinValue), values);
    }

    /// <summary>The positions of the non-zero entries of a 0/1 mask, ascending.</summary>
    public static int[] MaskPositions<T>(Tensor<T> mask)
    {
        var engine = AiDotNetEngine.Current;
        var flat = mask.Rank == 1 ? mask : engine.Reshape(mask, new[] { mask.Length });
        return engine.TensorNonzero(flat).ToArray();
    }

    /// <summary>The index of the first (lowest-index) largest entry of a 1-D tensor; NaN never wins over a number.</summary>
    public static int FirstArgMax<T>(Tensor<T> values)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(values) && values.Length > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            int bestIdx = 0;
            bool found = false;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                double best = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (double.IsNaN(v))
                        continue;
                    if (!found || v > best)
                    {
                        best = v;
                        bestIdx = i;
                        found = true;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                float best = 0.0f;
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (float.IsNaN(v))
                        continue;
                    if (!found || v > best)
                    {
                        best = v;
                        bestIdx = i;
                        found = true;
                    }
                }
            }

            return bestIdx;
        }

        return PreprocessingTensorOps.StableOrder(values, descending: true)[0];
    }

    /// <summary>The index of the first (lowest-index) smallest entry of a 1-D tensor; NaN never wins over a number.</summary>
    public static int FirstArgMin<T>(Tensor<T> values)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(values) && values.Length > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            int bestIdx = 0;
            bool found = false;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                double best = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (double.IsNaN(v))
                        continue;
                    if (!found || v < best)
                    {
                        best = v;
                        bestIdx = i;
                        found = true;
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                float best = 0.0f;
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (float.IsNaN(v))
                        continue;
                    if (!found || v < best)
                    {
                        best = v;
                        bestIdx = i;
                        found = true;
                    }
                }
            }

            return bestIdx;
        }

        return PreprocessingTensorOps.StableOrder(values, descending: false)[0];
    }

    /// <summary>
    /// The common "significant features first" rule: when at least <paramref name="k"/> features have a p-value
    /// below <paramref name="alpha"/>, the <paramref name="k"/> of them with the smallest p-values (ties to the lower
    /// index); otherwise the <paramref name="k"/> features with the largest <paramref name="scores"/>. Returned in
    /// ascending index order.
    /// </summary>
    public static int[] SignificantOrTopK<T>(Tensor<T> pValues, T alpha, Tensor<T> scores, int k)
    {
        var engine = AiDotNetEngine.Current;
        var significant = engine.TensorLessThan(pValues, alpha);
        if (engine.TensorCountNonzero(significant) >= k)
        {
            var key = engine.TensorWhere(significant, pValues, FilledLike(pValues, MathHelper.GetNumericOperations<T>().MaxValue));
            return PreprocessingTensorOps.BottomKIndicesSorted(key, k);
        }

        return PreprocessingTensorOps.TopKIndicesSorted(scores, k);
    }

    /// <summary>
    /// The "candidates first" rule: when at least <paramref name="k"/> scores are at or above
    /// <paramref name="minimum"/>, the <paramref name="k"/> best of those candidates; otherwise the
    /// <paramref name="k"/> best scores overall (ties to the lower index). Returned in ascending index order.
    /// </summary>
    public static int[] CandidatesOrTopK<T>(Tensor<T> scores, T minimum, int k)
    {
        var engine = AiDotNetEngine.Current;
        var candidates = PreprocessingTensorOps.OneMinus(engine.TensorLessThan(NaNAsLowest(scores), minimum));
        if (engine.TensorCountNonzero(candidates) >= k)
            return PreprocessingTensorOps.TopKIndicesSorted(
                engine.TensorWhere(candidates, scores, FilledLike(scores, MathHelper.GetNumericOperations<T>().MinValue)), k);

        return PreprocessingTensorOps.TopKIndicesSorted(scores, k);
    }

    /// <summary>
    /// Integer class labels of a target, each value rounded to the nearest integer like <c>(int)Math.Round(value)</c>:
    /// returns, per row, the position of its class among the sorted distinct labels.
    /// </summary>
    public static int[] ClassIndex<T>(Vector<T> target, out int classCount)
    {
        var labels = AiDotNetEngine.Current.TensorRound(AsTensor(target)).Cast<int>().ToArray();
        var classes = labels.Distinct().OrderBy(c => c).ToArray();
        var classIndex = new int[labels.Length];
        for (int i = 0; i < labels.Length; i++)
            classIndex[i] = Array.BinarySearch(classes, labels[i]);
        classCount = classes.Length;
        return classIndex;
    }

    /// <summary>One-hot class membership [n, classCount] (0/1 in T) from per-row class positions.</summary>
    public static Tensor<T> ClassOneHot<T>(int[] classIndex, int classCount)
    {
        if (classIndex.Length == 0)
            return new Tensor<T>(new[] { 0, classCount });
        return AiDotNetEngine.Current.TensorOneHot<T>(
            new Tensor<int>((int[])classIndex.Clone(), new[] { classIndex.Length }), classCount);
    }

    /// <summary>Broadcasts a [p] row across <paramref name="rows"/> rows ([rows, p]).</summary>
    public static Tensor<T> RowBroadcast<T>(Tensor<T> row, int rows)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorBroadcastTo(engine.Reshape(row, new[] { 1, row.Length }), new[] { rows, row.Length });
    }

    /// <summary>Broadcasts an [n] column across <paramref name="columns"/> columns ([n, columns]).</summary>
    public static Tensor<T> ColumnBroadcast<T>(Tensor<T> column, int columns)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorBroadcastTo(engine.Reshape(column, new[] { column.Length, 1 }), new[] { column.Length, columns });
    }

    /// <summary>Column means of an [n, p] tensor ([p]).</summary>
    public static Tensor<T> ColumnMeans<T>(Tensor<T> x)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int p = x.Shape[1];
            var result = new Tensor<T>(new[] { p });
            if (p == 0 || n == 0)
                return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int off = i * p;
                    for (int j = 0; j < p; j++)
                        Unsafe.Add(ref dst, j) += Unsafe.Add(ref src, off + j);
                }

                double inv = 1.0 / n;
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) *= inv;
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int off = i * p;
                    for (int j = 0; j < p; j++)
                        Unsafe.Add(ref dst, j) += Unsafe.Add(ref src, off + j);
                }

                float inv = 1.0f / n;
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) *= inv;
            }

            return result;
        }

        return AiDotNetEngine.Current.ReduceMean(x, new[] { 0 }, false);
    }

    /// <summary>
    /// The <paramref name="q"/>-quantile of every column of an [n, p] tensor ([p]) with linear interpolation between
    /// the order statistics at position <c>q (n - 1)</c> (numpy.quantile's default); q = 0.5 is the median, the
    /// mean of the two middle values when n is even.
    /// </summary>
    public static Tensor<T> ColumnQuantile<T>(Tensor<T> x, double q) =>
        AiDotNetEngine.Current.TensorQuantile(x, q, 0, false, QuantileInterpolation.Linear);

    /// <summary>
    /// Column variances of an [n, p] tensor with divisor n (numpy.var, ddof = 0) ([p]). Half and BFloat16 are
    /// evaluated in float: the sum of squared deviations of [200, -200, 200, -200] is 160,000, past Half's 65504,
    /// although the variance 40,000 is representable.
    /// </summary>
    public static Tensor<T> ColumnPopulationVariance<T>(Tensor<T> x) =>
        PreprocessingTensorOps.IsNarrowFloat<T>()
            ? ColumnPopulationVariance(x.Cast<float>()).Cast<T>()
            : AiDotNetEngine.Current.TensorDivideScalar(
                ColumnSumOfSquaredDeviations(x), MathHelper.GetNumericOperations<T>().FromDouble(x.Shape[0]));

    // Upper bound on the elements of one block of the DFT basis built by ColumnDftPower.
    private const int DftBlockElements = 1 << 22;

    /// <summary>
    /// Squared DFT magnitudes <c>|sum_i x[i, j] exp(-2 pi i k i / n)|^2</c> of every column of an [n, p] tensor at the
    /// frequencies <c>k = 1 .. kCount</c> ([kCount, p]), evaluated as cos/sin basis matrix products built in blocks of
    /// frequencies so the basis never holds more than a few million elements.
    /// </summary>
    /// <remarks>
    /// The basis depends on n alone, so it is built in double and taken to T: the phase index <c>k i</c> (an exact
    /// integer in double, below 2^53) is reduced modulo n first, so the angle <c>2 pi ((k i) mod n) / n</c> stays in
    /// <c>[0, 2 pi)</c>. Formed in T, <c>k i</c> reached about n^2 / 2: past 65504 in Half once n passed about 360
    /// (cos and sin of infinity are NaN), and past 2^24 in float, where it is no longer exact.
    /// </remarks>
    public static Tensor<T> ColumnDftPower<T>(Tensor<T> x, int kCount)
    {
        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0];
        int p = x.Shape[1];
        if (kCount <= 0 || n == 0)
            return new Tensor<T>(new[] { Math.Max(kCount, 0), p });

        var sampleIndex = engine.Reshape(engine.TensorArange<double>(0, n, 1), new[] { 1, n });
        int block = Math.Max(1, Math.Min(kCount, DftBlockElements / n));
        var blocks = new List<Tensor<T>>();
        double angleScale = 2.0 * Math.PI / n;
        for (int start = 1; start <= kCount; start += block)
        {
            int count = Math.Min(block, kCount - start + 1);
            var frequency = engine.Reshape(engine.TensorArange<double>(start, start + count, 1), new[] { count, 1 });

            // angle[k, i] = 2 pi ((k i) mod n) / n, the residue r = k i - n trunc(k i / n) (k i and n are non-negative)
            var phase = engine.TensorMatMul(frequency, sampleIndex);
            var residue = engine.TensorSubtract(
                phase, engine.TensorMultiplyScalar(engine.TensorTrunc(engine.TensorDivideScalar(phase, (double)n)), (double)n));
            var angle = engine.TensorMultiplyScalar(residue, angleScale);
            var real = engine.TensorMatMul(engine.TensorCos(angle).Cast<T>(), x);
            var imaginary = engine.TensorMatMul(engine.TensorSin(angle).Cast<T>(), x);
            blocks.Add(engine.TensorAdd(engine.TensorSquare(real), engine.TensorSquare(imaginary)));
        }

        return blocks.Count == 1 ? blocks[0] : engine.TensorConcatenate(blocks.ToArray(), 0);
    }

    /// <summary>
    /// The number of positive frequencies below the Nyquist frequency for <paramref name="n"/> samples,
    /// <c>ceil(n / 2) - 1</c>: the bins <c>numpy.fft.rfft</c> returns after the DC term, without the Nyquist bin
    /// of an even length.
    /// </summary>
    public static int PositiveFrequencyCount(int n) => Math.Max(0, (n + 1) / 2 - 1);

    /// <summary>
    /// Every column of an [n, p] tensor (or every entry of an [n] tensor) minus its mean along the first axis.
    /// </summary>
    public static Tensor<T> CenterColumns<T>(Tensor<T> x)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int p = x.Shape[1];
            var result = new Tensor<T>(new[] { n, p });
            if (n == 0 || p == 0)
                return result;
            var meanBuf = ArrayPool<double>.Shared.Rent(p);
            try
            {
                Array.Clear(meanBuf, 0, p);
                double inv = 1.0 / n;
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * p;
                        for (int j = 0; j < p; j++)
                            meanBuf[j] += Unsafe.Add(ref src, off + j);
                    }

                    for (int j = 0; j < p; j++)
                        meanBuf[j] *= inv;
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * p;
                        for (int j = 0; j < p; j++)
                            Unsafe.Add(ref dst, off + j) = Unsafe.Add(ref src, off + j) - meanBuf[j];
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * p;
                        for (int j = 0; j < p; j++)
                            meanBuf[j] += Unsafe.Add(ref src, off + j);
                    }

                    for (int j = 0; j < p; j++)
                        meanBuf[j] *= inv;
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * p;
                        for (int j = 0; j < p; j++)
                            Unsafe.Add(ref dst, off + j) = Unsafe.Add(ref src, off + j) - (float)meanBuf[j];
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(meanBuf);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var means = engine.ReduceMean(x, new[] { 0 }, true);
        return engine.TensorSubtract(x, engine.TensorBroadcastTo(means, x.Shape.ToArray()));
    }

    /// <summary>Column sums of squared deviations from the column mean ([n, p] to [p]).</summary>
    public static Tensor<T> ColumnSumOfSquaredDeviations<T>(Tensor<T> x)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && x.Rank == 2
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Shape[0];
            int p = x.Shape[1];
            var result = new Tensor<T>(new[] { p });
            if (n == 0 || p == 0)
                return result;
            var meanBuf = ArrayPool<double>.Shared.Rent(p);
            try
            {
                Array.Clear(meanBuf, 0, p);
                double inv = 1.0 / n;
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * p;
                        for (int j = 0; j < p; j++)
                            meanBuf[j] += Unsafe.Add(ref src, off + j);
                    }

                    for (int j = 0; j < p; j++)
                        meanBuf[j] *= inv;
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double d = Unsafe.Add(ref src, off + j) - meanBuf[j];
                            Unsafe.Add(ref dst, j) += d * d;
                        }
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * p;
                        for (int j = 0; j < p; j++)
                            meanBuf[j] += Unsafe.Add(ref src, off + j);
                    }

                    for (int j = 0; j < p; j++)
                        meanBuf[j] *= inv;
                    for (int i = 0; i < n; i++)
                    {
                        int off = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            float d = Unsafe.Add(ref src, off + j) - (float)meanBuf[j];
                            Unsafe.Add(ref dst, j) += d * d;
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(meanBuf);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        return engine.ReduceSum(engine.TensorSquare(CenterColumns(x)), new[] { 0 }, false);
    }

    /// <summary>
    /// Centred cross sums of every column of <paramref name="x"/> ([n, p]) with <paramref name="y"/> ([n]):
    /// <c>Sxx = sum (x - x̄)^2</c> and <c>Sxy = sum (x - x̄)(y - ȳ)</c> per column, and <c>Syy = sum (y - ȳ)^2</c>.
    /// </summary>
    public static (Tensor<T> Sxx, Tensor<T> Sxy, T Syy) CenteredCrossSums<T>(Tensor<T> x, Tensor<T> y)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && IsDirectTensor(y) && x.Rank == 2 && y.Length == x.Shape[0]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int nRows = x.Shape[0];
            int pCols = x.Shape[1];
            var sxxT = new Tensor<T>(new[] { pCols });
            var sxyT = new Tensor<T>(new[] { pCols });
            if (nRows == 0)
                return (sxxT, sxyT, MathHelper.GetNumericOperations<T>().Zero);

            var buf = ArrayPool<double>.Shared.Rent(pCols * 3);
            try
            {
                Array.Clear(buf, 0, pCols * 3);
                double inv = 1.0 / nRows;
                double yMean = 0.0;
                double syyVal = 0.0;
                if (typeof(T) == typeof(double))
                {
                    ref double rx = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double ry = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                    for (int i = 0; i < nRows; i++)
                    {
                        yMean += Unsafe.Add(ref ry, i);
                        int off = i * pCols;
                        for (int j = 0; j < pCols; j++)
                            buf[j] += Unsafe.Add(ref rx, off + j);
                    }

                    yMean *= inv;
                    for (int j = 0; j < pCols; j++)
                        buf[j] *= inv;

                    int sxxOff = pCols;
                    int sxyOff = pCols * 2;
                    for (int i = 0; i < nRows; i++)
                    {
                        double dy = Unsafe.Add(ref ry, i) - yMean;
                        syyVal += dy * dy;
                        int off = i * pCols;
                        for (int j = 0; j < pCols; j++)
                        {
                            double dx = Unsafe.Add(ref rx, off + j) - buf[j];
                            buf[sxxOff + j] += dx * dx;
                            buf[sxyOff + j] += dx * dy;
                        }
                    }

                    if (pCols > 0)
                    {
                        ref double dsxx = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sxxT.AsWritableSpan()));
                        ref double dsxy = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sxyT.AsWritableSpan()));
                        for (int j = 0; j < pCols; j++)
                        {
                            Unsafe.Add(ref dsxx, j) = buf[sxxOff + j];
                            Unsafe.Add(ref dsxy, j) = buf[sxyOff + j];
                        }
                    }

                    return (sxxT, sxyT, Unsafe.As<double, T>(ref syyVal));
                }
                else
                {
                    ref float rx = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float ry = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                    for (int i = 0; i < nRows; i++)
                    {
                        yMean += Unsafe.Add(ref ry, i);
                        int off = i * pCols;
                        for (int j = 0; j < pCols; j++)
                            buf[j] += Unsafe.Add(ref rx, off + j);
                    }

                    yMean *= inv;
                    for (int j = 0; j < pCols; j++)
                        buf[j] *= inv;

                    int sxxOff = pCols;
                    int sxyOff = pCols * 2;
                    for (int i = 0; i < nRows; i++)
                    {
                        double dy = Unsafe.Add(ref ry, i) - yMean;
                        syyVal += dy * dy;
                        int off = i * pCols;
                        for (int j = 0; j < pCols; j++)
                        {
                            double dx = Unsafe.Add(ref rx, off + j) - buf[j];
                            buf[sxxOff + j] += dx * dx;
                            buf[sxyOff + j] += dx * dy;
                        }
                    }

                    if (pCols > 0)
                    {
                        ref float dsxx = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sxxT.AsWritableSpan()));
                        ref float dsxy = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sxyT.AsWritableSpan()));
                        for (int j = 0; j < pCols; j++)
                        {
                            Unsafe.Add(ref dsxx, j) = (float)buf[sxxOff + j];
                            Unsafe.Add(ref dsxy, j) = (float)buf[sxyOff + j];
                        }
                    }

                    float syyF = (float)syyVal;
                    return (sxxT, sxyT, Unsafe.As<float, T>(ref syyF));
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(buf);
            }
        }

        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0];
        int p = x.Shape[1];
        var xc = CenterColumns(x);
        var yc = engine.Reshape(engine.TensorSubtractScalar(y, engine.TensorMean(y)), new[] { n, 1 });
        var sxy = engine.Reshape(engine.TensorMatMul(engine.TensorTranspose(xc), yc), new[] { p });
        var sxx = engine.ReduceSum(engine.TensorSquare(xc), new[] { 0 }, false);
        return (sxx, sxy, TensorReductionHelper.SumOfSquares(engine, yc));
    }

    /// <summary>
    /// One-way ANOVA sums of squares of every column of <paramref name="x"/> ([n, p]) across the classes of
    /// <paramref name="classOneHot"/> ([n, k]): <c>SSB = sum_c n_c (mean_c - mean)^2</c> and
    /// <c>SSW = sum_i (x_i - mean_{class(i)})^2</c>, both [p].
    /// </summary>
    public static (Tensor<T> SsBetween, Tensor<T> SsWithin) AnovaSums<T>(Tensor<T> x, Tensor<T> classOneHot)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(x) && IsDirectTensor(classOneHot) && x.Rank == 2 && classOneHot.Rank == 2
            && x.Shape[0] == classOneHot.Shape[0]
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int nRows = x.Shape[0];
            int pCols = x.Shape[1];
            int kCls = classOneHot.Shape[1];
            var ssbT = new Tensor<T>(new[] { pCols });
            var sswT = new Tensor<T>(new[] { pCols });
            if (pCols == 0 || kCls == 0 || nRows == 0)
                return (ssbT, sswT);

            var clsCounts = ArrayPool<int>.Shared.Rent(kCls);
            var clsMeans = ArrayPool<double>.Shared.Rent((kCls + 1) * pCols);
            var rowCls = ArrayPool<int>.Shared.Rent(nRows);
            try
            {
                Array.Clear(clsCounts, 0, kCls);
                Array.Clear(clsMeans, 0, (kCls + 1) * pCols);
                int totalOff = kCls * pCols;
                bool isStrictOneHot = true;
                if (typeof(T) == typeof(double))
                {
                    ref double rx = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double roh = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(classOneHot.AsSpan()));
                    for (int i = 0; i < nRows; i++)
                    {
                        int ohOff = i * kCls;
                        int foundCls = -1;
                        for (int c = 0; c < kCls; c++)
                        {
                            double w = Unsafe.Add(ref roh, ohOff + c);
                            if (w != 0.0)
                            {
                                if (w == 1.0 && foundCls == -1) foundCls = c;
                                else { isStrictOneHot = false; break; }
                            }
                        }

                        if (!isStrictOneHot || foundCls < 0)
                        {
                            isStrictOneHot = false;
                            break;
                        }

                        rowCls[i] = foundCls;
                        clsCounts[foundCls]++;
                        int xOff = i * pCols;
                        int cOff = foundCls * pCols;
                        for (int j = 0; j < pCols; j++)
                        {
                            double v = Unsafe.Add(ref rx, xOff + j);
                            clsMeans[cOff + j] += v;
                            clsMeans[totalOff + j] += v;
                        }
                    }

                    if (isStrictOneHot)
                    {
                        double invN = 1.0 / nRows;
                        for (int j = 0; j < pCols; j++)
                            clsMeans[totalOff + j] *= invN;
                        for (int c = 0; c < kCls; c++)
                        {
                            int cnt = clsCounts[c];
                            if (cnt == 0) continue;
                            double invC = 1.0 / cnt;
                            int cOff = c * pCols;
                            for (int j = 0; j < pCols; j++)
                                clsMeans[cOff + j] *= invC;
                        }

                        ref double dssb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ssbT.AsWritableSpan()));
                        ref double dssw = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sswT.AsWritableSpan()));
                        for (int c = 0; c < kCls; c++)
                        {
                            double cnt = clsCounts[c];
                            int cOff = c * pCols;
                            for (int j = 0; j < pCols; j++)
                            {
                                double diff = clsMeans[cOff + j] - clsMeans[totalOff + j];
                                Unsafe.Add(ref dssb, j) += cnt * diff * diff;
                            }
                        }

                        for (int i = 0; i < nRows; i++)
                        {
                            int xOff = i * pCols;
                            int cOff = rowCls[i] * pCols;
                            for (int j = 0; j < pCols; j++)
                            {
                                double diff = Unsafe.Add(ref rx, xOff + j) - clsMeans[cOff + j];
                                Unsafe.Add(ref dssw, j) += diff * diff;
                            }
                        }

                        return (ssbT, sswT);
                    }
                }
                else
                {
                    ref float rx = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float roh = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(classOneHot.AsSpan()));
                    for (int i = 0; i < nRows; i++)
                    {
                        int ohOff = i * kCls;
                        int foundCls = -1;
                        for (int c = 0; c < kCls; c++)
                        {
                            float w = Unsafe.Add(ref roh, ohOff + c);
                            if (w != 0.0f)
                            {
                                if (w == 1.0f && foundCls == -1) foundCls = c;
                                else { isStrictOneHot = false; break; }
                            }
                        }

                        if (!isStrictOneHot || foundCls < 0)
                        {
                            isStrictOneHot = false;
                            break;
                        }

                        rowCls[i] = foundCls;
                        clsCounts[foundCls]++;
                        int xOff = i * pCols;
                        int cOff = foundCls * pCols;
                        for (int j = 0; j < pCols; j++)
                        {
                            double v = Unsafe.Add(ref rx, xOff + j);
                            clsMeans[cOff + j] += v;
                            clsMeans[totalOff + j] += v;
                        }
                    }

                    if (isStrictOneHot)
                    {
                        double invN = 1.0 / nRows;
                        for (int j = 0; j < pCols; j++)
                            clsMeans[totalOff + j] *= invN;
                        for (int c = 0; c < kCls; c++)
                        {
                            int cnt = clsCounts[c];
                            if (cnt == 0) continue;
                            double invC = 1.0 / cnt;
                            int cOff = c * pCols;
                            for (int j = 0; j < pCols; j++)
                                clsMeans[cOff + j] *= invC;
                        }

                        var acc = ArrayPool<double>.Shared.Rent(pCols * 2);
                        try
                        {
                            Array.Clear(acc, 0, pCols * 2);
                            for (int c = 0; c < kCls; c++)
                            {
                                double cnt = clsCounts[c];
                                int cOff = c * pCols;
                                for (int j = 0; j < pCols; j++)
                                {
                                    double diff = clsMeans[cOff + j] - clsMeans[totalOff + j];
                                    acc[j] += cnt * diff * diff;
                                }
                            }

                            for (int i = 0; i < nRows; i++)
                            {
                                int xOff = i * pCols;
                                int cOff = rowCls[i] * pCols;
                                for (int j = 0; j < pCols; j++)
                                {
                                    double diff = Unsafe.Add(ref rx, xOff + j) - clsMeans[cOff + j];
                                    acc[pCols + j] += diff * diff;
                                }
                            }

                            ref float dssb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ssbT.AsWritableSpan()));
                            ref float dssw = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sswT.AsWritableSpan()));
                            for (int j = 0; j < pCols; j++)
                            {
                                Unsafe.Add(ref dssb, j) = (float)acc[j];
                                Unsafe.Add(ref dssw, j) = (float)acc[pCols + j];
                            }
                        }
                        finally
                        {
                            ArrayPool<double>.Shared.Return(acc);
                        }

                        return (ssbT, sswT);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(clsCounts);
                ArrayPool<double>.Shared.Return(clsMeans);
                ArrayPool<int>.Shared.Return(rowCls);
            }
        }

        // Half and BFloat16 are evaluated in float: a class sum (3072 rows of 32 is 98,304) passes Half's 65504
        // before it is divided into the class mean
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            var (between, within) = AnovaSums(x.Cast<float>(), classOneHot.Cast<float>());
            return (between.Cast<T>(), within.Cast<T>());
        }

        var engine = AiDotNetEngine.Current;
        int p = x.Shape[1];
        int k = classOneHot.Shape[1];
        // Class sizes counted in int: 0/1 sums in a narrow T (Half) stop growing at 2048
        var counts = engine.ReduceSum(classOneHot.Cast<int>(), new[] { 0 }, false).Cast<T>();
        var classMeans = engine.TensorDivide(
            engine.TensorMatMul(engine.TensorTranspose(classOneHot), x), ColumnBroadcast(counts, p));
        var deviation = engine.TensorSubtract(classMeans, RowBroadcast(ColumnMeans(x), k));
        var ssBetween = engine.ReduceSum(
            engine.TensorMultiply(engine.TensorSquare(deviation), ColumnBroadcast(counts, p)), new[] { 0 }, false);
        var residual = engine.TensorSubtract(x, engine.TensorMatMul(classOneHot, classMeans));
        var ssWithin = engine.ReduceSum(engine.TensorSquare(residual), new[] { 0 }, false);
        return (ssBetween, ssWithin);
    }

    /// <summary>
    /// Mean and sum of squared deviations of every column over the rows selected by a 0/1 row mask
    /// (<paramref name="rowMask"/> [n], <paramref name="count"/> selected rows): both [p].
    /// </summary>
    public static (Tensor<T> Mean, Tensor<T> SumSquares) MaskedColumnMoments<T>(Tensor<T> x, Tensor<T> rowMask, int count)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        var maskRow = engine.Reshape(rowMask, new[] { 1, n });
        var mean = engine.TensorDivideScalar(
            engine.Reshape(engine.TensorMatMul(maskRow, x), new[] { p }), ops.FromDouble(count));
        var squared = engine.TensorSquare(engine.TensorSubtract(x, RowBroadcast(mean, n)));
        var sumSquares = engine.Reshape(engine.TensorMatMul(maskRow, squared), new[] { p });
        return (mean, sumSquares);
    }

    /// <summary>
    /// The regularized incomplete beta function <c>I_x(a, b)</c> element-wise (scipy.special.betainc), by the
    /// Numerical Recipes continued fraction evaluated with the modified Lentz method on every element at once,
    /// using the symmetry <c>I_x(a, b) = 1 - I_{1-x}(b, a)</c> where the fraction converges faster.
    /// <paramref name="oneMinusX"/> is <c>1 - x</c>, passed separately so callers that can form it without
    /// cancellation (an F or t statistic near 0 puts x within rounding of 1) keep full precision.
    /// </summary>
    public static Tensor<T> RegularizedIncompleteBeta<T>(Tensor<T> a, Tensor<T> b, Tensor<T> x, Tensor<T> oneMinusX)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(a) && IsDirectTensor(b) && IsDirectTensor(x) && IsDirectTensor(oneMinusX)
            && a.Length == x.Length && b.Length == x.Length && oneMinusX.Length == x.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = x.Length;
            var result = new Tensor<T>(x.Shape.ToArray());
            if (n == 0)
                return result;
            if (typeof(T) == typeof(double))
            {
                ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref double rx = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double ry = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(oneMinusX.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref dst, i) = RegularizedIncompleteBetaScalar(
                        Unsafe.Add(ref ra, i), Unsafe.Add(ref rb, i), Unsafe.Add(ref rx, i), Unsafe.Add(ref ry, i));
            }
            else
            {
                ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref float rx = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float ry = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(oneMinusX.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref dst, i) = (float)RegularizedIncompleteBetaScalar(
                        Unsafe.Add(ref ra, i), Unsafe.Add(ref rb, i), Unsafe.Add(ref rx, i), Unsafe.Add(ref ry, i));
            }

            return result;
        }

        // Half and BFloat16 are evaluated in float: the continued fraction forms products such as 501 * 1001 for
        // a = b = 500, past Half's 65504 (inf / inf = NaN), and Half rounds the 1e-30 Lentz floor to 0
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return RegularizedIncompleteBeta(a.Cast<float>(), b.Cast<float>(), x.Cast<float>(), oneMinusX.Cast<float>()).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T one = ops.One;

        // direct where x < (a + 1) / (a + b + 2), otherwise evaluate I_{1-x}(b, a)
        var split = engine.TensorDivide(
            engine.TensorAddScalar(a, one), engine.TensorAddScalar(engine.TensorAdd(a, b), ops.FromDouble(2)));
        var direct = engine.TensorLessThan(x, split);
        var aa = engine.TensorWhere(direct, a, b);
        var bb = engine.TensorWhere(direct, b, a);
        var xx = engine.TensorWhere(direct, x, oneMinusX);
        var yy = engine.TensorWhere(direct, oneMinusX, x);

        // front factor x^a (1-x)^b / (a B(a, b)), in logs
        var logFront = engine.TensorAdd(
            engine.TensorSubtract(
                engine.TensorSubtract(LogGamma(engine.TensorAdd(aa, bb)), LogGamma(aa)),
                LogGamma(bb)),
            engine.TensorAdd(engine.TensorXlogy(aa, xx), engine.TensorXlogy(bb, yy)));
        var partial = engine.TensorDivide(
            engine.TensorMultiply(engine.TensorExp(logFront), BetaContinuedFraction(aa, bb, xx)), aa);
        return engine.TensorWhere(direct, partial, PreprocessingTensorOps.OneMinus(partial));
    }

    // Numerical Recipes betacf, every element advanced together; stops once every element has converged.
    private static Tensor<T> BetaContinuedFraction<T>(Tensor<T> a, Tensor<T> b, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T one = ops.One;
        T tolerance = ops.FromDouble(Math.Max(ContinuedFractionTolerance, 16.0 * Math.Pow(2.0, -ops.PrecisionBits)));
        var floor = FilledLike(x, ops.FromDouble(ContinuedFractionFloor));

        var qab = engine.TensorAdd(a, b);
        var qap = engine.TensorAddScalar(a, one);
        var qam = engine.TensorSubtractScalar(a, one);
        var c = FilledLike(x, one);
        var d = AwayFromZero(PreprocessingTensorOps.OneMinus(engine.TensorDivide(engine.TensorMultiply(qab, x), qap)), floor);
        d = engine.TensorReciprocal(d);
        var h = d;
        var m = FilledLike(x, ops.Zero);

        for (int term = 0; term < ContinuedFractionMaxTerms; term++)
        {
            m = engine.TensorAddScalar(m, one);
            var m2 = engine.TensorAdd(m, m);

            // even step: m (b - m) x / ((a - 1 + 2m)(a + 2m))
            var even = engine.TensorDivide(
                engine.TensorMultiply(engine.TensorMultiply(m, engine.TensorSubtract(b, m)), x),
                engine.TensorMultiply(engine.TensorAdd(qam, m2), engine.TensorAdd(a, m2)));
            d = engine.TensorReciprocal(AwayFromZero(engine.TensorAddScalar(engine.TensorMultiply(even, d), one), floor));
            c = AwayFromZero(engine.TensorAddScalar(engine.TensorDivide(even, c), one), floor);
            h = engine.TensorMultiply(h, engine.TensorMultiply(d, c));

            // odd step: -(a + m)(a + b + m) x / ((a + 2m)(a + 1 + 2m))
            var odd = engine.TensorNegate(engine.TensorDivide(
                engine.TensorMultiply(engine.TensorMultiply(engine.TensorAdd(a, m), engine.TensorAdd(qab, m)), x),
                engine.TensorMultiply(engine.TensorAdd(a, m2), engine.TensorAdd(qap, m2))));
            d = engine.TensorReciprocal(AwayFromZero(engine.TensorAddScalar(engine.TensorMultiply(odd, d), one), floor));
            c = AwayFromZero(engine.TensorAddScalar(engine.TensorDivide(odd, c), one), floor);
            var delta = engine.TensorMultiply(d, c);
            h = engine.TensorMultiply(h, delta);

            var moving = engine.TensorGreaterThan(engine.TensorAbs(engine.TensorSubtractScalar(delta, one)), tolerance);
            if (engine.TensorCountNonzero(moving) == 0)
                break;
        }

        return h;
    }

    // Lentz guard: replaces entries whose magnitude is below the floor with the floor.
    private static Tensor<T> AwayFromZero<T>(Tensor<T> values, Tensor<T> floor)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorWhere(engine.TensorLessThan(engine.TensorAbs(values), floor), floor, values);
    }

    /// <summary>
    /// Upper-tail probability of the F distribution, <c>P(F(d1, d2) &gt; f)</c> (scipy.stats.f.sf), element-wise:
    /// <c>I_{d2 / (d2 + d1 f)}(d2 / 2, d1 / 2)</c>. An infinite statistic gives 0 and NaN stays NaN.
    /// </summary>
    public static Tensor<T> FSurvival<T>(Tensor<T> f, double d1, double d2)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(f)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = f.Length;
            var result = new Tensor<T>(f.Shape.ToArray());
            if (n == 0)
                return result;
            double a = d2 * 0.5;
            double b = d1 * 0.5;
            double scale = d1 / d2;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(f.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double fv = Unsafe.Add(ref src, i);
                    double sc = fv * scale;
                    double xv = 1.0 / (1.0 + sc);
                    double omx = 1.0 / (1.0 + (1.0 / sc));
                    Unsafe.Add(ref dst, i) = RegularizedIncompleteBetaScalar(a, b, xv, omx);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(f.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double fv = Unsafe.Add(ref src, i);
                    double sc = fv * scale;
                    double xv = 1.0 / (1.0 + sc);
                    double omx = 1.0 / (1.0 + (1.0 / sc));
                    Unsafe.Add(ref dst, i) = (float)RegularizedIncompleteBetaScalar(a, b, xv, omx);
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T one = ops.One;

        // x = d2 / (d2 + d1 f) = 1 / (1 + d1 f / d2) and 1 - x = 1 / (1 + d2 / (d1 f)): finite for f = 0 and f = inf
        var scaled = engine.TensorMultiplyScalar(f, ops.FromDouble(d1 / d2));
        var x = engine.TensorReciprocal(engine.TensorAddScalar(scaled, one));
        var oneMinusX = engine.TensorReciprocal(engine.TensorAddScalar(engine.TensorReciprocal(scaled), one));
        return RegularizedIncompleteBeta(
            FilledLike(f, ops.FromDouble(d2 / 2.0)), FilledLike(f, ops.FromDouble(d1 / 2.0)), x, oneMinusX);
    }

    /// <summary>
    /// Two-sided p-value of a Student t statistic, <c>2 P(T(df) &gt; |t|)</c> (2 * scipy.stats.t.sf(|t|, df)),
    /// element-wise with per-element degrees of freedom: <c>I_{df / (df + t^2)}(df / 2, 1 / 2)</c>.
    /// </summary>
    public static Tensor<T> StudentTTwoSided<T>(Tensor<T> t, Tensor<T> df)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(t) && IsDirectTensor(df) && t.Length == df.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = t.Length;
            var result = new Tensor<T>(t.Shape.ToArray());
            if (n == 0)
                return result;
            if (typeof(T) == typeof(double))
            {
                ref double rt = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(t.AsSpan()));
                ref double rdf = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(df.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double tv = Unsafe.Add(ref rt, i);
                    double dfv = Unsafe.Add(ref rdf, i);
                    double ratioVal = (tv * tv) / dfv;
                    double xv = 1.0 / (1.0 + ratioVal);
                    double omx = 1.0 / (1.0 + (1.0 / ratioVal));
                    Unsafe.Add(ref dst, i) = RegularizedIncompleteBetaScalar(dfv * 0.5, 0.5, xv, omx);
                }
            }
            else
            {
                ref float rt = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(t.AsSpan()));
                ref float rdf = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(df.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double tv = Unsafe.Add(ref rt, i);
                    double dfv = Unsafe.Add(ref rdf, i);
                    double ratioVal = (tv * tv) / dfv;
                    double xv = 1.0 / (1.0 + ratioVal);
                    double omx = 1.0 / (1.0 + (1.0 / ratioVal));
                    Unsafe.Add(ref dst, i) = (float)RegularizedIncompleteBetaScalar(dfv * 0.5, 0.5, xv, omx);
                }
            }

            return result;
        }

        // t^2 passes Half's 65504 at |t| = 256, which zeroes the beta argument; the widening must happen before the
        // square, since widening inside RegularizedIncompleteBeta cannot recover the lost ratio.
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return StudentTTwoSided(t.Cast<float>(), df.Cast<float>()).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T one = ops.One;

        // x = df / (df + t^2) = 1 / (1 + t^2 / df) and 1 - x = 1 / (1 + df / t^2): finite for t = 0 and |t| = inf
        var ratio = engine.TensorDivide(engine.TensorSquare(t), df);
        var x = engine.TensorReciprocal(engine.TensorAddScalar(ratio, one));
        var oneMinusX = engine.TensorReciprocal(engine.TensorAddScalar(engine.TensorReciprocal(ratio), one));
        return RegularizedIncompleteBeta(
            engine.TensorMultiplyScalar(df, ops.FromDouble(0.5)), FilledLike(t, ops.FromDouble(0.5)), x, oneMinusX);
    }

    /// <summary>Two-sided p-value of a Student t statistic with a common number of degrees of freedom.</summary>
    public static Tensor<T> StudentTTwoSided<T>(Tensor<T> t, double df) =>
        StudentTTwoSided(t, FilledLike(t, MathHelper.GetNumericOperations<T>().FromDouble(df)));

    /// <summary>
    /// Upper-tail probability of the chi-squared distribution, <c>P(chi2(df) &gt; x)</c> (scipy.stats.chi2.sf),
    /// element-wise: the regularized upper incomplete gamma <c>Q(df / 2, x / 2)</c>. With no degrees of freedom
    /// (a one-class target or a single bin) there is nothing to test, and every p-value is 1: Q(0, x) is NaN.
    /// </summary>
    public static Tensor<T> ChiSquareSurvival<T>(Tensor<T> x, double df)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        if (!(df > 0))
            return FilledLike(x, ops.One);

        T half = ops.FromDouble(0.5);
        return engine.TensorIgammac(FilledLike(x, ops.FromDouble(df / 2.0)), engine.TensorMultiplyScalar(x, half));
    }

    /// <summary>
    /// <c>ln Gamma(x)</c> for positive x, element-wise. The engine's <c>TensorLgamma</c> takes the logarithm of
    /// Gamma(x), which overflows where Gamma does (x above 9.6 in Half, 35.04 in float, 171.6 in double) and returns
    /// infinity: ln C(200, 100) for Kernel SHAP's weights in float, or ln n! for Fisher's exact test past 171 rows.
    /// Past those points the Stirling series
    /// <c>(x - 1/2) ln x - x + ln(2 pi) / 2 + 1/(12 x) - 1/(360 x^3) + 1/(1260 x^5)</c> is used instead; its first
    /// omitted term, 1/(1680 x^7), is below 1.3e-10 at x = 9, 1e-14 at x = 35 and 1e-18 at x = 171, under the
    /// precision of the type each limit belongs to.
    /// </summary>
    public static Tensor<T> LogGamma<T>(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T limit = ops.FromDouble(
            PreprocessingTensorOps.IsNarrowFloat<T>() ? 9.0 : typeof(T) == typeof(float) ? 35.0 : 171.0);
        var large = engine.TensorGreaterThan(x, limit);
        if (engine.TensorCountNonzero(large) == 0)
            return engine.TensorLgamma(x);

        // the series is evaluated at the limit where the engine op is kept, so it never sees a small argument
        var z = engine.TensorWhere(large, x, FilledLike(x, limit));
        var inverse = engine.TensorReciprocal(z);
        var inverseSquare = engine.TensorSquare(inverse);
        // 1/(12 z) - 1/(360 z^3) + 1/(1260 z^5) = (1/z) (1/12 - (1/z^2) (1/360 - (1/z^2) / 1260))
        var inner = engine.TensorAddScalar(
            engine.TensorNegate(engine.TensorMultiplyScalar(inverseSquare, ops.FromDouble(1.0 / 1260.0))), ops.FromDouble(1.0 / 360.0));
        var correction = engine.TensorMultiply(
            inverse,
            engine.TensorAddScalar(engine.TensorNegate(engine.TensorMultiply(inverseSquare, inner)), ops.FromDouble(1.0 / 12.0)));
        var series = engine.TensorAdd(
            engine.TensorAddScalar(
                engine.TensorSubtract(
                    engine.TensorMultiply(engine.TensorAddScalar(z, ops.FromDouble(-0.5)), engine.TensorLog(z)), z),
                ops.FromDouble(0.5 * Math.Log(2.0 * Math.PI))),
            correction);
        return engine.TensorWhere(large, series, engine.TensorLgamma(x));
    }

    /// <summary>Upper-tail probability of the standard normal, <c>P(Z &gt; z) = erfc(z / sqrt 2) / 2</c> (scipy.stats.norm.sf).</summary>
    public static Tensor<T> NormalSurvival<T>(Tensor<T> z)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        return engine.TensorMultiplyScalar(
            engine.TensorErfc(engine.TensorMultiplyScalar(z, ops.FromDouble(1.0 / Math.Sqrt(2.0)))), ops.FromDouble(0.5));
    }

    /// <summary>Two-sided p-value of a standard normal statistic, <c>2 P(Z &gt; |z|) = erfc(|z| / sqrt 2)</c>.</summary>
    public static Tensor<T> NormalTwoSided<T>(Tensor<T> z)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        return engine.TensorErfc(engine.TensorMultiplyScalar(engine.TensorAbs(z), ops.FromDouble(1.0 / Math.Sqrt(2.0))));
    }

    /// <summary>
    /// A variance ratio (F or similar statistic) that stays meaningful when the error term vanishes:
    /// <c>numerator / denominator</c> where the denominator is above <paramref name="epsilon"/>; otherwise
    /// +infinity where the numerator is above <paramref name="epsilon"/> (the effect is exact, as scikit-learn's
    /// <c>f_classif</c> reports it) and 0 where both vanish (a constant feature carries no signal).
    /// </summary>
    public static Tensor<T> SeparationAwareRatio<T>(Tensor<T> numerator, Tensor<T> denominator, double epsilon)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(numerator) && IsDirectTensor(denominator) && numerator.Length == denominator.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = numerator.Length;
            var result = new Tensor<T>(numerator.Shape.ToArray());
            if (n == 0)
                return result;
            if (typeof(T) == typeof(double))
            {
                ref double rn = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(numerator.AsSpan()));
                ref double rd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(denominator.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double nv = Unsafe.Add(ref rn, i);
                    double dv = Unsafe.Add(ref rd, i);
                    Unsafe.Add(ref dst, i) = dv > epsilon ? nv / dv : (nv > epsilon ? double.PositiveInfinity : 0.0);
                }
            }
            else
            {
                float epsF = (float)epsilon;
                ref float rn = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(numerator.AsSpan()));
                ref float rd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(denominator.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float nv = Unsafe.Add(ref rn, i);
                    float dv = Unsafe.Add(ref rd, i);
                    Unsafe.Add(ref dst, i) = dv > epsF ? nv / dv : (nv > epsF ? float.PositiveInfinity : 0.0f);
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T eps = ops.FromDouble(epsilon);
        var separated = engine.TensorWhere(
            engine.TensorGreaterThan(numerator, eps),
            FilledLike(numerator, ops.FromDouble(double.PositiveInfinity)),
            FilledLike(numerator, ops.Zero));
        return engine.TensorWhere(
            engine.TensorGreaterThan(denominator, eps), GuardedDivide(numerator, denominator, epsilon, ops.Zero), separated);
    }

    /// <summary>
    /// <see cref="SeparationAwareRatio{T}"/> of a signed numerator: <c>numerator / denominator</c>, or
    /// <c>sign(numerator) * infinity</c> when the denominator vanishes but the numerator does not (a t statistic
    /// of two groups that do not overlap at all), or 0 when both vanish.
    /// </summary>
    public static Tensor<T> SignedSeparationAwareRatio<T>(Tensor<T> numerator, Tensor<T> denominator, double epsilon)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorMultiply(
            engine.TensorSign(numerator), SeparationAwareRatio(engine.TensorAbs(numerator), denominator, epsilon));
    }

    /// <summary>
    /// The rows of a target below <paramref name="threshold"/> as a 0/1 [n] mask (the "class 0" rows of a binary
    /// target), with its row count in <paramref name="count"/>.
    /// </summary>
    public static Tensor<T> BelowMask<T>(Vector<T> target, double threshold, out int count)
    {
        var engine = AiDotNetEngine.Current;
        var mask = engine.TensorLessThan(AsTensor(target), MathHelper.GetNumericOperations<T>().FromDouble(threshold));
        count = engine.TensorCountNonzero(mask);
        return mask;
    }

    /// <summary>
    /// <c>numerator / denominator</c> where the denominator is above <paramref name="epsilon"/>, otherwise
    /// <paramref name="fallback"/>.
    /// </summary>
    public static Tensor<T> GuardedDivide<T>(Tensor<T> numerator, Tensor<T> denominator, double epsilon, T fallback)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(numerator) && IsDirectTensor(denominator) && numerator.Length == denominator.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = numerator.Length;
            var result = new Tensor<T>(numerator.Shape.ToArray());
            if (n == 0)
                return result;
            if (typeof(T) == typeof(double))
            {
                double fb = Unsafe.As<T, double>(ref fallback);
                ref double rn = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(numerator.AsSpan()));
                ref double rd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(denominator.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double dv = Unsafe.Add(ref rd, i);
                    Unsafe.Add(ref dst, i) = dv > epsilon ? Unsafe.Add(ref rn, i) / dv : fb;
                }
            }
            else
            {
                float epsF = (float)epsilon;
                float fb = Unsafe.As<T, float>(ref fallback);
                ref float rn = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(numerator.AsSpan()));
                ref float rd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(denominator.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float dv = Unsafe.Add(ref rd, i);
                    Unsafe.Add(ref dst, i) = dv > epsF ? Unsafe.Add(ref rn, i) / dv : fb;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var safe = engine.TensorGreaterThan(denominator, ops.FromDouble(epsilon));
        var safeDenominator = engine.TensorWhere(safe, denominator, FilledLike(denominator, ops.One));
        return engine.TensorWhere(safe, engine.TensorDivide(numerator, safeDenominator), FilledLike(numerator, fallback));
    }
}
