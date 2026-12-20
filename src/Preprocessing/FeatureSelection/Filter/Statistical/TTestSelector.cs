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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical;

/// <summary>
/// T-Test based feature selection for binary classification.
/// </summary>
/// <remarks>
/// <para>
/// Uses independent samples t-test to measure how well each feature separates
/// two classes. Features with higher t-statistics have significantly different
/// means between classes.
/// </para>
/// <para><b>For Beginners:</b> The t-test asks "are the average values of this
/// feature significantly different between the two groups?" A high t-statistic
/// means the feature's values are very different for each class, making it useful
/// for telling them apart.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TTestSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _tStatistics;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? TStatistics => _tStatistics;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TTestSelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "TTestSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var class0 = FilterStatisticTensorOps.BelowMask(target, 0.5, out int n0);
        var class1 = PreprocessingTensorOps.OneMinus(class0);
        int n1 = n - n0;

        if (n0 < 2 || n1 < 2)
        {
            _tStatistics = new Vector<T>(p);
            _pValues = new Vector<T>(p);
            _selectedIndices = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
            IsFitted = true;
            return;
        }

        // Class means and variances of every feature
        var x = FilterStatisticTensorOps.AsTensor(data);
        var (mean0, ss0) = FilterStatisticTensorOps.MaskedColumnMoments(x, class0, n0);
        var (mean1, ss1) = FilterStatisticTensorOps.MaskedColumnMoments(x, class1, n1);
        var s20 = engine.TensorDivideScalar(ss0, NumOps.FromDouble((n0 - 1.0) * n0));
        var s21 = engine.TensorDivideScalar(ss1, NumOps.FromDouble((n1 - 1.0) * n1));
        var sum = engine.TensorAdd(s20, s21);

        // |t| with the unpooled standard error sqrt(var0 / n0 + var1 / n1); classes that do not overlap give inf
        var tStatistics = FilterStatisticTensorOps.SeparationAwareRatio(
            engine.TensorAbs(engine.TensorSubtract(mean0, mean1)), engine.TensorSqrt(sum), 1e-10);
        _tStatistics = tStatistics.ToVector();

        // Two-sided p-value of that (Welch) statistic from the t-distribution with Welch-Satterthwaite degrees of
        // freedom (scipy.stats.ttest_ind(equal_var=False)), n0 + n1 - 2 when both classes are constant
        var den = engine.TensorAdd(
            engine.TensorDivideScalar(engine.TensorSquare(s20), NumOps.FromDouble(n0 - 1)),
            engine.TensorDivideScalar(engine.TensorSquare(s21), NumOps.FromDouble(n1 - 1)));
        var degreesOfFreedom = FilterStatisticTensorOps.GuardedDivide(
            engine.TensorSquare(sum), den, 0.0, NumOps.FromDouble(n0 + n1 - 2));
        _pValues = FilterStatisticTensorOps.StudentTTwoSided(tStatistics, degreesOfFreedom).ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(tStatistics, Math.Min(_nFeaturesToSelect, p));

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
            throw new InvalidOperationException("TTestSelector has not been fitted.");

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
        double[] pVals = ArrayPool<double>.Shared.Rent(p);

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
            {
                _tStatistics = new Vector<T>(p);
                _pValues = new Vector<T>(p);
                int kDef = Math.Min(_nFeaturesToSelect, p);
                var idx = new int[kDef];
                for (int i = 0; i < kDef; i++) idx[i] = i;
                _selectedIndices = idx;
                return;
            }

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
            double fallbackDf = n0 + n1 - 2.0;

            for (int f = 0; f < p; f++)
            {
                double s20 = ss0[f] * invDen0;
                double s21 = ss1[f] * invDen1;
                double sum = s20 + s21;
                double se = Math.Sqrt(sum);
                double absDiff = Math.Abs(mean0[f] - mean1[f]);
                double t;
                if (se > 1e-10)
                    t = absDiff / se;
                else if (absDiff > 1e-10)
                    t = double.PositiveInfinity;
                else
                    t = 0.0;

                double den = (s20 * s20) * invDf0 + (s21 * s21) * invDf1;
                double df = den > 0.0 ? (sum * sum) / den : fallbackDf;

                tStats[f] = t;
                pVals[f] = StudentTTwoSidedScalar(t, df);
            }

            var tVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tVec.AsWritableSpan()));
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref tRef, f) = tStats[f];
                    Unsafe.Add(ref pRef, f) = pVals[f];
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tVec.AsWritableSpan()));
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref tRef, f) = (float)tStats[f];
                    Unsafe.Add(ref pRef, f) = (float)pVals[f];
                }
            }

            _tStatistics = tVec;
            _pValues = pVec;
            _selectedIndices = SelectTopKIndicesSorted(tStats, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(isGroup0);
            ArrayPool<double>.Shared.Return(mean0);
            ArrayPool<double>.Shared.Return(mean1);
            ArrayPool<double>.Shared.Return(ss0);
            ArrayPool<double>.Shared.Return(ss1);
            ArrayPool<double>.Shared.Return(tStats);
            ArrayPool<double>.Shared.Return(pVals);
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
        throw new NotSupportedException("TTestSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TTestSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
