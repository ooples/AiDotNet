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
/// ANOVA (Analysis of Variance) F-test for feature selection in classification problems.
/// </summary>
/// <remarks>
/// <para>
/// ANOVA F-test compares the variance between groups (classes) to the variance within groups.
/// A high F-statistic indicates that the feature discriminates well between classes.
/// This is equivalent to f_classif in scikit-learn.
/// </para>
/// <para><b>For Beginners:</b> ANOVA asks: "Is the difference between class means large
/// compared to the scatter within each class?" If class means are very different but
/// values within each class are similar, the feature is good at separating classes.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ANOVA<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _fStatistics;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FStatistics => _fStatistics;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ANOVA(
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
            "ANOVA requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Group samples by class
        var classIndex = FilterStatisticTensorOps.ClassIndex(target, out int k);
        int dfBetween = k - 1;
        int dfWithin = n - k;

        // SS_between = sum n_c (class_mean - overall_mean)^2, SS_within = sum (x - class_mean)^2, per feature
        var (ssBetween, ssWithin) = FilterStatisticTensorOps.AnovaSums(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.ClassOneHot<T>(classIndex, k));
        var msBetween = engine.TensorDivideScalar(ssBetween, NumOps.FromDouble(Math.Max(1, dfBetween)));
        var msWithin = engine.TensorDivideScalar(ssWithin, NumOps.FromDouble(Math.Max(1, dfWithin)));

        // F = MS_between / MS_within; with no within-class scatter a feature whose class means differ
        // separates the classes perfectly (F = +inf, as scikit-learn's f_classif reports), a constant one scores 0
        var fStatistics = FilterStatisticTensorOps.SeparationAwareRatio(msBetween, msWithin, 1e-10);
        _fStatistics = fStatistics.ToVector();

        // p = P(F(k - 1, n - k) > F), the F-distribution survival function (scipy.stats.f.sf)
        _pValues = dfBetween > 0 && dfWithin > 0
            ? FilterStatisticTensorOps.FSurvival(fStatistics, dfBetween, dfWithin).ToVector()
            : FilterStatisticTensorOps.FilledLike(fStatistics, NumOps.One).ToVector();

        // Select top features by F-statistic
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(fStatistics, Math.Min(_nFeaturesToSelect, p));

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
            throw new InvalidOperationException("ANOVA has not been fitted.");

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
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] sortedLabels = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        int[]? classCounts = null;
        double[]? classMeans = null;
        double[] overallMean = ArrayPool<double>.Shared.Rent(p);
        double[] ssBetween = ArrayPool<double>.Shared.Rent(p);
        double[] ssWithin = ArrayPool<double>.Shared.Rent(p);
        double[] fStats = ArrayPool<double>.Shared.Rent(p);
        double[] pVals = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    rawLabels[i] = lbl;
                    sortedLabels[i] = lbl;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    rawLabels[i] = lbl;
                    sortedLabels[i] = lbl;
                }
            }

            Array.Sort(sortedLabels, 0, n);
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || sortedLabels[i] != sortedLabels[i - 1])
                    sortedLabels[k++] = sortedLabels[i];
            }

            classCounts = ArrayPool<int>.Shared.Rent(k);
            Array.Clear(classCounts, 0, k);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(sortedLabels, 0, k, rawLabels[i]);
                classIndex[i] = c;
                classCounts[c]++;
            }

            classMeans = ArrayPool<double>.Shared.Rent(k * p);
            Array.Clear(classMeans, 0, k * p);
            Array.Clear(overallMean, 0, p);
            Array.Clear(ssBetween, 0, p);
            Array.Clear(ssWithin, 0, p);

            var dataSpan = data.AsSpan();
            double invN = 1.0 / n;
            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    for (int f = 0; f < p; f++)
                    {
                        double v = Unsafe.Add(ref dRef, rowOff + f);
                        overallMean[f] += v;
                        classMeans[cOff + f] += v;
                    }
                }
                for (int f = 0; f < p; f++) overallMean[f] *= invN;
                for (int c = 0; c < k; c++)
                {
                    double invCc = 1.0 / classCounts[c];
                    int cOff = c * p;
                    for (int f = 0; f < p; f++) classMeans[cOff + f] *= invCc;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    for (int f = 0; f < p; f++)
                    {
                        double diff = Unsafe.Add(ref dRef, rowOff + f) - classMeans[cOff + f];
                        ssWithin[f] += diff * diff;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    for (int f = 0; f < p; f++)
                    {
                        double v = Unsafe.Add(ref dRef, rowOff + f);
                        overallMean[f] += v;
                        classMeans[cOff + f] += v;
                    }
                }
                for (int f = 0; f < p; f++) overallMean[f] *= invN;
                for (int c = 0; c < k; c++)
                {
                    double invCc = 1.0 / classCounts[c];
                    int cOff = c * p;
                    for (int f = 0; f < p; f++) classMeans[cOff + f] *= invCc;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    for (int f = 0; f < p; f++)
                    {
                        double diff = Unsafe.Add(ref dRef, rowOff + f) - classMeans[cOff + f];
                        ssWithin[f] += diff * diff;
                    }
                }
            }

            for (int c = 0; c < k; c++)
            {
                int cc = classCounts[c];
                int cOff = c * p;
                for (int f = 0; f < p; f++)
                {
                    double diff = classMeans[cOff + f] - overallMean[f];
                    ssBetween[f] += cc * diff * diff;
                }
            }

            int dfBetween = k - 1;
            int dfWithin = n - k;
            double invDfBetween = 1.0 / Math.Max(1, dfBetween);
            double invDfWithin = 1.0 / Math.Max(1, dfWithin);
            bool validDf = dfBetween > 0 && dfWithin > 0;

            for (int f = 0; f < p; f++)
            {
                double msBetween = ssBetween[f] * invDfBetween;
                double msWithin = ssWithin[f] * invDfWithin;
                double fStat;
                if (msWithin > 1e-10)
                    fStat = msBetween / msWithin;
                else if (msBetween > 1e-10)
                    fStat = double.PositiveInfinity;
                else
                    fStat = 0.0;

                fStats[f] = fStat;
                pVals[f] = validDf ? FSurvivalScalar(fStat, dfBetween, dfWithin) : 1.0;
            }

            var fVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double fRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref fRef, f) = fStats[f];
                    Unsafe.Add(ref pRef, f) = pVals[f];
                }
            }
            else
            {
                ref float fRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref fRef, f) = (float)fStats[f];
                    Unsafe.Add(ref pRef, f) = (float)pVals[f];
                }
            }

            _fStatistics = fVec;
            _pValues = pVec;
            _selectedIndices = SelectTopKIndicesSorted(fStats, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<int>.Shared.Return(classIndex);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (classMeans is not null) ArrayPool<double>.Shared.Return(classMeans);
            ArrayPool<double>.Shared.Return(overallMean);
            ArrayPool<double>.Shared.Return(ssBetween);
            ArrayPool<double>.Shared.Return(ssWithin);
            ArrayPool<double>.Shared.Return(fStats);
            ArrayPool<double>.Shared.Return(pVals);
        }
    }

    private static double FSurvivalScalar(double f, double d1, double d2)
    {
        if (double.IsNaN(f)) return double.NaN;
        if (double.IsPositiveInfinity(f)) return 0.0;
        if (f <= 0.0) return 1.0;
        double scaled = f * (d1 / d2);
        double x = 1.0 / (1.0 + scaled);
        double oneMinusX = 1.0 / (1.0 + 1.0 / scaled);
        return RegularizedIncompleteBetaScalar(d2 * 0.5, d1 * 0.5, x, oneMinusX);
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
        throw new NotSupportedException("ANOVA does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ANOVA has not been fitted.");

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
