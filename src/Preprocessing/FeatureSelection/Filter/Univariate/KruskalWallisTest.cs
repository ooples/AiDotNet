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
/// Kruskal-Wallis H test for non-parametric feature selection.
/// </summary>
/// <remarks>
/// <para>
/// A non-parametric alternative to one-way ANOVA that doesn't assume normal
/// distributions. Tests whether samples from different groups originate from
/// the same distribution based on ranks.
/// </para>
/// <para><b>For Beginners:</b> Unlike ANOVA which assumes data follows a normal
/// bell curve, Kruskal-Wallis works with any data distribution. It converts
/// values to ranks and tests whether the ranks differ between groups. This is
/// more robust when your data has outliers or non-normal distributions.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KruskalWallisTest<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _pValueThreshold;

    private Vector<T>? _hStatistics;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? HStatistics => _hStatistics;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KruskalWallisTest(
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
            "KruskalWallisTest requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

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

        // Kruskal-Wallis H of every feature across the (integer) classes, tie-corrected, with chi-squared
        // p-values (scipy.stats.kruskal, which needs at least two groups: one class makes H = 0 and p = 1 for every
        // feature, a selection that carries no information)
        var classIndex = FilterStatisticTensorOps.ClassIndex(target, out int classCount);
        if (classCount < 2)
            throw new ArgumentException("KruskalWallisTest requires at least 2 classes.", nameof(target));

        _nInputFeatures = p;
        var (h, pValues) = FeatureScoringTensorOps.KruskalWallis(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.ClassOneHot<T>(classIndex, classCount));
        _hStatistics = h.ToVector();
        _pValues = pValues.ToVector();

        // The significant features with the smallest p-values when there are enough, otherwise the largest H
        _selectedIndices = FilterStatisticTensorOps.SignificantOrTopK(
            pValues, NumOps.FromDouble(_pValueThreshold), h, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int[] yLabels = ArrayPool<int>.Shared.Rent(n);
        int[] ySorted = ArrayPool<int>.Shared.Rent(n);
        int[] classIdx = ArrayPool<int>.Shared.Rent(n);
        double[] colVals = ArrayPool<double>.Shared.Rent(n);
        int[] rowOrder = ArrayPool<int>.Shared.Rent(n);
        double[] hArr = ArrayPool<double>.Shared.Rent(p);
        double[] pArr = ArrayPool<double>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);
        int[]? classCounts = null;
        double[]? rankSums = null;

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

            if (k < 2)
                throw new ArgumentException("KruskalWallisTest requires at least 2 classes.", nameof(target));

            _nInputFeatures = p;
            classCounts = ArrayPool<int>.Shared.Rent(k);
            rankSums = ArrayPool<double>.Shared.Rent(k);
            Array.Clear(classCounts, 0, k);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(ySorted, 0, k, yLabels[i]);
                classIdx[i] = c;
                classCounts[c]++;
            }

            double nd = n;
            double hScale = 12.0 / (nd * (nd + 1.0));
            double hShift = 3.0 * (nd + 1.0);
            double tieDenom = nd * nd * nd - nd;
            double halfDf = (k - 1) * 0.5;

            if (n < 2)
            {
                for (int j = 0; j < p; j++)
                {
                    hArr[j] = 0.0;
                    pArr[j] = 1.0;
                }
            }
            else
            {
                ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
                for (int j = 0; j < p; j++)
                {
                    if (isDouble)
                    {
                        ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            colVals[i] = Unsafe.Add(ref xRef, i * p + j);
                            rowOrder[i] = i;
                        }
                    }
                    else
                    {
                        ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            colVals[i] = Unsafe.Add(ref xRef, i * p + j);
                            rowOrder[i] = i;
                        }
                    }

                    Array.Sort(colVals, rowOrder, 0, n);
                    Array.Clear(rankSums, 0, k);
                    double tieCubeSum = 0.0;
                    int idx = 0;
                    while (idx < n)
                    {
                        int end = idx + 1;
                        double v = colVals[idx];
                        while (end < n && colVals[end] == v)
                            end++;

                        int t = end - idx;
                        if (t > 1)
                            tieCubeSum += (double)t * t * t - t;

                        double avgRank = 0.5 * (idx + end + 1);
                        for (int m = idx; m < end; m++)
                            rankSums[classIdx[rowOrder[m]]] += avgRank;

                        idx = end;
                    }

                    double weighted = 0.0;
                    for (int c = 0; c < k; c++)
                    {
                        double rs = rankSums[c];
                        weighted += (rs * rs) / classCounts[c];
                    }

                    double hVal = hScale * weighted - hShift;
                    double correction = 1.0 - tieCubeSum / tieDenom;
                    hVal = correction > 0.0 ? (hVal / correction) : 0.0;
                    if (hVal < 0.0)
                        hVal = 0.0;

                    hArr[j] = hVal;
                    pArr[j] = RegularizedUpperGammaScalar(halfDf, hVal * 0.5);
                }
            }

            var hVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double hDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(hVec.AsWritableSpan()));
                ref double pDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref hDst, j) = hArr[j];
                    Unsafe.Add(ref pDst, j) = pArr[j];
                }
            }
            else
            {
                ref float hDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(hVec.AsWritableSpan()));
                ref float pDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref hDst, j) = (float)hArr[j];
                    Unsafe.Add(ref pDst, j) = (float)pArr[j];
                }
            }
            _hStatistics = hVec;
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
                // Ascending by p-value, ties to lower index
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
                // Descending by H statistic, ties to lower index, NaN lowest
                for (int j = 0; j < p; j++)
                    featOrder[j] = j;
                for (int a = 1; a < p; a++)
                {
                    int key = featOrder[a];
                    double keyVal = isDouble ? hArr[key] : (float)hArr[key];
                    int b = a - 1;
                    while (b >= 0)
                    {
                        int cur = featOrder[b];
                        double curVal = isDouble ? hArr[cur] : (float)hArr[cur];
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
            if (rankSums is not null) ArrayPool<double>.Shared.Return(rankSums);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(featOrder);
            ArrayPool<double>.Shared.Return(pArr);
            ArrayPool<double>.Shared.Return(hArr);
            ArrayPool<int>.Shared.Return(rowOrder);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(classIdx);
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
        // Lanczos approximation (g = 7, n = 9), accurate to ~1e-15 for z > 0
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
            // Series representation for P(a, x), return 1 - P(a, x)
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
            // Modified Lentz continued fraction for Q(a, x)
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
            throw new InvalidOperationException("KruskalWallisTest has not been fitted.");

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
        throw new NotSupportedException("KruskalWallisTest does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KruskalWallisTest has not been fitted.");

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
