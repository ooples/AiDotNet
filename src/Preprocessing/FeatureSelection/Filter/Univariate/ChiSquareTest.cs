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
/// Chi-square test for feature selection in classification with categorical features.
/// </summary>
/// <remarks>
/// <para>
/// Uses the chi-square test of independence to measure the association between
/// features and target classes. Features with high chi-square values show strong
/// dependence on the target and are selected.
/// </para>
/// <para><b>For Beginners:</b> Chi-square tests whether a feature's values are
/// distributed differently across classes. If feature values are independent of
/// the class (evenly distributed), they can't help predict the class. High
/// chi-square scores indicate strong association with the target.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ChiSquareTest<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _pValueThreshold;
    private readonly int _nBins;

    private Vector<T>? _chiSquareStats;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? ChiSquareStats => _chiSquareStats;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ChiSquareTest(
        int nFeaturesToSelect = 10,
        double pValueThreshold = 0.05,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _pValueThreshold = pValueThreshold;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ChiSquareTest requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            IsFitted = true;
            return;
        }

        var classIndex = FilterStatisticTensorOps.ClassIndex(target, out int nClasses);
        var observed = FeatureScoringTensorOps.JointCounts(
            FeatureScoringTensorOps.ScaledBins(FilterStatisticTensorOps.AsTensor(data), _nBins), _nBins,
            FilterStatisticTensorOps.ClassOneHot<T>(classIndex, nClasses));
        var chiSquare = FeatureScoringTensorOps.ContingencyChiSquare(observed);
        var pValues = FilterStatisticTensorOps.ChiSquareSurvival(chiSquare, (_nBins - 1) * (nClasses - 1));
        _chiSquareStats = chiSquare.ToVector();
        _pValues = pValues.ToVector();
        _selectedIndices = FilterStatisticTensorOps.SignificantOrTopK(
            pValues, NumOps.FromDouble(_pValueThreshold), chiSquare, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int bins = _nBins;
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;

        int[] yLabels = ArrayPool<int>.Shared.Rent(n);
        int[] ySorted = ArrayPool<int>.Shared.Rent(n);
        int[] yClass = ArrayPool<int>.Shared.Rent(n);
        int[] binCounts = ArrayPool<int>.Shared.Rent(bins);
        double[] chiArr = ArrayPool<double>.Shared.Rent(p);
        double[] pArr = ArrayPool<double>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);
        int[]? classCounts = null;
        int[]? observed = null;

        try
        {
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    yLabels[i] = lbl;
                    ySorted[i] = lbl;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    yLabels[i] = lbl;
                    ySorted[i] = lbl;
                }
            }

            Array.Sort(ySorted, 0, n);
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || ySorted[i] != ySorted[i - 1])
                    ySorted[k++] = ySorted[i];
            }

            classCounts = ArrayPool<int>.Shared.Rent(k);
            Array.Clear(classCounts, 0, k);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(ySorted, 0, k, yLabels[i]);
                yClass[i] = c;
                classCounts[c]++;
            }

            double df = (bins - 1) * (k - 1);
            double halfDf = df * 0.5;
            int bkSize = bins * k;
            observed = ArrayPool<int>.Shared.Rent(bkSize);
            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());

            for (int j = 0; j < p; j++)
            {
                double minVal = double.PositiveInfinity;
                double maxVal = double.NegativeInfinity;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                }

                double range = maxVal - minVal;
                bool hasRange = range > 1e-10;
                Array.Clear(binCounts, 0, bins);
                Array.Clear(observed, 0, bkSize);

                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        int b = 0;
                        if (hasRange)
                        {
                            double pos = (Unsafe.Add(ref xRef, i * p + j) - minVal) / range * bins;
                            b = (int)Math.Truncate(pos);
                            if (b < 0) b = 0;
                            else if (b >= bins) b = bins - 1;
                        }
                        binCounts[b]++;
                        observed[b * k + yClass[i]]++;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        int b = 0;
                        if (hasRange)
                        {
                            double pos = (Unsafe.Add(ref xRef, i * p + j) - minVal) / range * bins;
                            b = (int)Math.Truncate(pos);
                            if (b < 0) b = 0;
                            else if (b >= bins) b = bins - 1;
                        }
                        binCounts[b]++;
                        observed[b * k + yClass[i]]++;
                    }
                }

                double chi2 = 0.0;
                for (int b = 0; b < bins; b++)
                {
                    int bc = binCounts[b];
                    if (bc <= 0) continue;
                    int bOff = b * k;
                    for (int c = 0; c < k; c++)
                    {
                        int cc = classCounts[c];
                        if (cc <= 0) continue;
                        double exp = (double)bc * cc * invN;
                        double diff = observed[bOff + c] - exp;
                        chi2 += (diff * diff) / exp;
                    }
                }

                chiArr[j] = chi2;
                pArr[j] = df > 0.0 ? RegularizedUpperGammaScalar(halfDf, chi2 * 0.5) : 1.0;
            }

            var chiVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double cDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(chiVec.AsWritableSpan()));
                ref double pDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref cDst, j) = chiArr[j];
                    Unsafe.Add(ref pDst, j) = pArr[j];
                }
            }
            else
            {
                ref float cDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(chiVec.AsWritableSpan()));
                ref float pDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref cDst, j) = (float)chiArr[j];
                    Unsafe.Add(ref pDst, j) = (float)pArr[j];
                }
            }
            _chiSquareStats = chiVec;
            _pValues = pVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            double alpha = isDouble ? _pValueThreshold : (float)_pValueThreshold;
            int sigCount = 0;
            for (int j = 0; j < p; j++)
            {
                double pv = isDouble ? pArr[j] : (float)pArr[j];
                if (pv < alpha)
                    featOrder[sigCount++] = j;
            }

            if (sigCount >= topK)
            {
                for (int a = 1; a < sigCount; a++)
                {
                    int key = featOrder[a];
                    double keyVal = isDouble ? pArr[key] : (float)pArr[key];
                    int b = a - 1;
                    while (b >= 0)
                    {
                        int cur = featOrder[b];
                        double curVal = isDouble ? pArr[cur] : (float)pArr[cur];
                        if (keyVal < curVal || (keyVal == curVal && key < cur))
                        {
                            featOrder[b + 1] = cur;
                            b--;
                        }
                        else
                        {
                            break;
                        }
                    }
                    featOrder[b + 1] = key;
                }
            }
            else
            {
                for (int j = 0; j < p; j++)
                    featOrder[j] = j;
                for (int a = 1; a < p; a++)
                {
                    int key = featOrder[a];
                    double keyVal = isDouble ? chiArr[key] : (float)chiArr[key];
                    int b = a - 1;
                    while (b >= 0)
                    {
                        int cur = featOrder[b];
                        double curVal = isDouble ? chiArr[cur] : (float)chiArr[cur];
                        bool move = double.IsNaN(curVal)
                            ? !double.IsNaN(keyVal)
                            : (!double.IsNaN(keyVal) && (keyVal > curVal || (keyVal == curVal && key < cur)));
                        if (!move) break;
                        featOrder[b + 1] = cur;
                        b--;
                    }
                    featOrder[b + 1] = key;
                }
            }

            var selected = new int[topK];
            Array.Copy(featOrder, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            if (observed is not null) ArrayPool<int>.Shared.Return(observed);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(featOrder);
            ArrayPool<double>.Shared.Return(pArr);
            ArrayPool<double>.Shared.Return(chiArr);
            ArrayPool<int>.Shared.Return(binCounts);
            ArrayPool<int>.Shared.Return(yClass);
            ArrayPool<int>.Shared.Return(ySorted);
            ArrayPool<int>.Shared.Return(yLabels);
        }
    }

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

    private static double LogGammaScalar(double z)
    {
        double[] c = LanczosCoefficients;
        double x = z - 1.0;
        double sum = c[0];
        for (int i = 1; i < c.Length; i++)
            sum += c[i] / (x + i);

        double t = x + 7.5;
        return 0.5 * Math.Log(2.0 * Math.PI) + (x + 0.5) * Math.Log(t) - t + Math.Log(sum);
    }

    private static double RegularizedUpperGammaScalar(double a, double x)
    {
        if (double.IsNaN(x) || double.IsNaN(a))
            return double.NaN;
        if (x <= 0.0)
            return 1.0;
        if (double.IsPositiveInfinity(x))
            return 0.0;

        double lgA = LogGammaScalar(a);
        if (x < a + 1.0)
        {
            double ap = a;
            double term = 1.0 / a;
            double sum = term;
            for (int iter = 1; iter <= 1000; iter++)
            {
                ap += 1.0;
                term *= x / ap;
                sum += term;
                if (Math.Abs(term) <= Math.Abs(sum) * 1e-15)
                    break;
            }
            double pVal = sum * Math.Exp(-x + a * Math.Log(x) - lgA);
            double qVal = 1.0 - pVal;
            return qVal < 0.0 ? 0.0 : (qVal > 1.0 ? 1.0 : qVal);
        }
        else
        {
            const double fpMin = 1e-300;
            double b = x + 1.0 - a;
            double c = 1.0 / fpMin;
            double d = 1.0 / b;
            double h = d;
            for (int i = 1; i <= 1000; i++)
            {
                double an = -i * (i - a);
                b += 2.0;
                d = an * d + b;
                if (Math.Abs(d) < fpMin) d = fpMin;
                c = b + an / c;
                if (Math.Abs(c) < fpMin) c = fpMin;
                d = 1.0 / d;
                double delta = d * c;
                h *= delta;
                if (Math.Abs(delta - 1.0) < 1e-15)
                    break;
            }
            double qVal = Math.Exp(-x + a * Math.Log(x) - lgA) * h;
            return qVal < 0.0 ? 0.0 : (qVal > 1.0 ? 1.0 : qVal);
        }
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
            throw new InvalidOperationException("ChiSquareTest has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int cols = data.Columns;
            int outCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, outCols);
            if (rows > 0 && outCols > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
            }
            return result;
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ChiSquareTest does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ChiSquareTest has not been fitted.");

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
