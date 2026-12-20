using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;

/// <summary>
/// Welch's t-test for binary classification with unequal variances.
/// </summary>
/// <remarks>
/// <para>
/// Welch's t-test is an adaptation of Student's t-test that doesn't assume equal
/// variances between groups. It uses the Welch-Satterthwaite approximation for
/// degrees of freedom.
/// </para>
/// <para><b>For Beginners:</b> Regular t-test assumes both classes have similar
/// spread (variance). If one class has much more variation than the other, Welch's
/// t-test gives more accurate results. It's generally safer to use when you're
/// unsure about variance equality.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WelchTTest<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _pValueThreshold;

    private Vector<T>? _tStatistics;
    private Vector<T>? _pValues;
    private Vector<T>? _degreesOfFreedom;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? TStatistics => _tStatistics;
    public Vector<T>? PValues => _pValues;
    public Vector<T>? DegreesOfFreedom => _degreesOfFreedom;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WelchTTest(
        int nFeaturesToSelect = 10,
        double pValueThreshold = 0.05,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _pValueThreshold = pValueThreshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "WelchTTest requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        var engine = Engine;

        if (n > 0 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        // Separate samples by class (binary)
        var class0 = FilterStatisticTensorOps.BelowMask(target, 0.5, out int n0);
        var class1 = PreprocessingTensorOps.OneMinus(class0);
        int n1 = n - n0;

        if (n0 < 2 || n1 < 2)
            throw new ArgumentException("Both classes must have at least 2 samples for Welch's t-test.");

        // Means and sums of squared deviations of every feature within each class
        var x = FilterStatisticTensorOps.AsTensor(data);
        var (mean0, ss0) = FilterStatisticTensorOps.MaskedColumnMoments(x, class0, n0);
        var (mean1, ss1) = FilterStatisticTensorOps.MaskedColumnMoments(x, class1, n1);

        // Welch's t-statistic: s2_c = var_c / n_c = ss_c / ((n_c - 1) n_c); classes that do not overlap give +-inf
        var s20 = engine.TensorDivideScalar(ss0, NumOps.FromDouble((n0 - 1.0) * n0));
        var s21 = engine.TensorDivideScalar(ss1, NumOps.FromDouble((n1 - 1.0) * n1));
        var sum = engine.TensorAdd(s20, s21);
        var tStatistics = FilterStatisticTensorOps.SignedSeparationAwareRatio(
            engine.TensorSubtract(mean0, mean1), engine.TensorSqrt(sum), 1e-10);
        _tStatistics = tStatistics.ToVector();

        // Welch-Satterthwaite degrees of freedom (s2_0 + s2_1)^2 / (s2_0^2 / (n0 - 1) + s2_1^2 / (n1 - 1)),
        // 1 when both classes are constant
        var denominator = engine.TensorAdd(
            engine.TensorDivideScalar(engine.TensorSquare(s20), NumOps.FromDouble(n0 - 1)),
            engine.TensorDivideScalar(engine.TensorSquare(s21), NumOps.FromDouble(n1 - 1)));
        var degreesOfFreedom = FilterStatisticTensorOps.GuardedDivide(engine.TensorSquare(sum), denominator, 0.0, NumOps.One);
        _degreesOfFreedom = degreesOfFreedom.ToVector();

        // Two-tailed p-value from the t-distribution (scipy.stats.ttest_ind(equal_var=False))
        var pValues = FilterStatisticTensorOps.StudentTTwoSided(tStatistics, engine.TensorMax(degreesOfFreedom, NumOps.One));
        _pValues = pValues.ToVector();

        // Select significant features or top by |t|
        _selectedIndices = FilterStatisticTensorOps.SignificantOrTopK(
            pValues, NumOps.FromDouble(_pValueThreshold), engine.TensorAbs(tStatistics), _nFeaturesToSelect);

        IsFitted = true;
    }

    /// <inheritdoc />
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WelchTTest has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        byte[] isGroup0 = ArrayPool<byte>.Shared.Rent(n);
        double[] mean0 = ArrayPool<double>.Shared.Rent(p);
        double[] mean1 = ArrayPool<double>.Shared.Rent(p);
        double[] ss0 = ArrayPool<double>.Shared.Rent(p);
        double[] ss1 = ArrayPool<double>.Shared.Rent(p);
        double[] tStats = ArrayPool<double>.Shared.Rent(p);
        double[] absT = ArrayPool<double>.Shared.Rent(p);
        double[] pVals = ArrayPool<double>.Shared.Rent(p);
        double[] dfs = ArrayPool<double>.Shared.Rent(p);

        try
        {
            int n0 = 0;
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) < 0.5) { isGroup0[i] = 1; n0++; }
                    else isGroup0[i] = 0;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) < 0.5f) { isGroup0[i] = 1; n0++; }
                    else isGroup0[i] = 0;
                }
            }

            int n1 = n - n0;
            if (n0 < 2 || n1 < 2)
                throw new ArgumentException("Both classes must have at least 2 samples for Welch's t-test.");

            Array.Clear(mean0, 0, p);
            Array.Clear(mean1, 0, p);
            Array.Clear(ss0, 0, p);
            Array.Clear(ss1, 0, p);

            var dataSpan = data.AsSpan();
            double invN0 = 1.0 / n0;
            double invN1 = 1.0 / n1;
            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetSum = isGroup0[i] != 0 ? mean0 : mean1;
                    for (int f = 0; f < p; f++)
                        targetSum[f] += Unsafe.Add(ref dRef, rowOff + f);
                }
                for (int f = 0; f < p; f++)
                {
                    mean0[f] *= invN0;
                    mean1[f] *= invN1;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    if (isGroup0[i] != 0)
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean0[f];
                            ss0[f] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean1[f];
                            ss1[f] += diff * diff;
                        }
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetSum = isGroup0[i] != 0 ? mean0 : mean1;
                    for (int f = 0; f < p; f++)
                        targetSum[f] += Unsafe.Add(ref dRef, rowOff + f);
                }
                for (int f = 0; f < p; f++)
                {
                    mean0[f] *= invN0;
                    mean1[f] *= invN1;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    if (isGroup0[i] != 0)
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean0[f];
                            ss0[f] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean1[f];
                            ss1[f] += diff * diff;
                        }
                    }
                }
            }

            double invDen0 = 1.0 / ((n0 - 1.0) * n0);
            double invDen1 = 1.0 / ((n1 - 1.0) * n1);
            double invDf0 = 1.0 / (n0 - 1.0);
            double invDf1 = 1.0 / (n1 - 1.0);
            int sigCount = 0;

            for (int f = 0; f < p; f++)
            {
                double s20 = ss0[f] * invDen0;
                double s21 = ss1[f] * invDen1;
                double sum = s20 + s21;
                double se = Math.Sqrt(sum);
                double diff = mean0[f] - mean1[f];
                double t;
                if (se > 1e-10)
                    t = diff / se;
                else if (Math.Abs(diff) > 1e-10)
                    t = diff > 0.0 ? double.PositiveInfinity : double.NegativeInfinity;
                else
                    t = 0.0;

                double den = (s20 * s20) * invDf0 + (s21 * s21) * invDf1;
                double df = den > 0.0 ? (sum * sum) / den : 1.0;
                double pVal = StudentTTwoSidedScalar(t, df > 1.0 ? df : 1.0);

                tStats[f] = t;
                absT[f] = Math.Abs(t);
                dfs[f] = df;
                pVals[f] = pVal;
                if (pVal < _pValueThreshold) sigCount++;
            }

            var tVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            var dfVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tVec.AsWritableSpan()));
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                ref double dfRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dfVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref tRef, f) = tStats[f];
                    Unsafe.Add(ref pRef, f) = pVals[f];
                    Unsafe.Add(ref dfRef, f) = dfs[f];
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tVec.AsWritableSpan()));
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                ref float dfRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dfVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref tRef, f) = (float)tStats[f];
                    Unsafe.Add(ref pRef, f) = (float)pVals[f];
                    Unsafe.Add(ref dfRef, f) = (float)dfs[f];
                }
            }

            _tStatistics = tVec;
            _pValues = pVec;
            _degreesOfFreedom = dfVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            if (sigCount >= k)
            {
                for (int f = 0; f < p; f++)
                    if (!(pVals[f] < _pValueThreshold)) pVals[f] = double.MaxValue;
                _selectedIndices = SelectBottomKIndicesSorted(pVals, p, k);
            }
            else
            {
                _selectedIndices = SelectTopKIndicesSorted(absT, p, k);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(isGroup0);
            ArrayPool<double>.Shared.Return(mean0);
            ArrayPool<double>.Shared.Return(mean1);
            ArrayPool<double>.Shared.Return(ss0);
            ArrayPool<double>.Shared.Return(ss1);
            ArrayPool<double>.Shared.Return(tStats);
            ArrayPool<double>.Shared.Return(absT);
            ArrayPool<double>.Shared.Return(pVals);
            ArrayPool<double>.Shared.Return(dfs);
        }
    }

    private static double StudentTTwoSidedScalar(double t, double df)
    {
        if (double.IsNaN(t) || double.IsNaN(df)) return double.NaN;
        if (double.IsInfinity(t)) return 0.0;
        if (t == 0.0) return 1.0;
        double ratio = (t * t) / df;
        double x = 1.0 / (1.0 + ratio);
        double oneMinusX = 1.0 / (1.0 + 1.0 / ratio);
        return RegularizedIncompleteBetaScalar(df * 0.5, 0.5, x, oneMinusX);
    }

    private static double RegularizedIncompleteBetaScalar(double a, double b, double x, double oneMinusX)
    {
        if (x <= 0.0) return 0.0;
        if (x >= 1.0) return 1.0;
        double bt = Math.Exp(LogGammaScalar(a + b) - LogGammaScalar(a) - LogGammaScalar(b) + a * Math.Log(x) + b * Math.Log(oneMinusX));
        if (x < (a + 1.0) / (a + b + 2.0))
            return bt * BetaContinuedFraction(a, b, x) / a;
        return 1.0 - bt * BetaContinuedFraction(b, a, oneMinusX) / b;
    }

    private static double BetaContinuedFraction(double a, double b, double x)
    {
        const double fpMin = 1e-30;
        const double eps = 3e-15;
        double qab = a + b;
        double qap = a + 1.0;
        double qam = a - 1.0;
        double c = 1.0;
        double d = 1.0 - qab * x / qap;
        if (Math.Abs(d) < fpMin) d = fpMin;
        d = 1.0 / d;
        double h = d;
        for (int m = 1; m <= 200; m++)
        {
            int m2 = 2 * m;
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if (Math.Abs(d) < fpMin) d = fpMin;
            c = 1.0 + aa / c;
            if (Math.Abs(c) < fpMin) c = fpMin;
            d = 1.0 / d;
            h *= d * c;
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if (Math.Abs(d) < fpMin) d = fpMin;
            c = 1.0 + aa / c;
            if (Math.Abs(c) < fpMin) c = fpMin;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (Math.Abs(del - 1.0) < eps) break;
        }
        return h;
    }

    private static double LogGammaScalar(double x)
    {
        double z = x - 1.0;
        double ser = 0.99999999999980993
            + 676.5203681218851 / (z + 1.0)
            - 1259.1392167224028 / (z + 2.0)
            + 771.32342877765313 / (z + 3.0)
            - 176.61502916214059 / (z + 4.0)
            + 12.507343278686905 / (z + 5.0)
            - 0.13857109526572012 / (z + 6.0)
            + 9.9843695780195716e-6 / (z + 7.0)
            + 1.5056327351493116e-7 / (z + 8.0);
        double t = z + 7.5;
        return 0.5 * Math.Log(2.0 * Math.PI) + (z + 0.5) * Math.Log(t) - t + Math.Log(ser);
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static int[] SelectBottomKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[a].CompareTo(scores[b]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(selectedIndices),
                    $"Selected column index {selectedIndices[c]} is out of range for matrix with {srcCols} columns.");
        }
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("WelchTTest does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WelchTTest has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
