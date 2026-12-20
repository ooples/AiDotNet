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
/// Wilcoxon Signed-Rank test for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// The Wilcoxon Signed-Rank test is a non-parametric test for paired samples.
/// It tests whether the median difference between pairs of observations is zero,
/// useful for before/after comparisons or matched samples.
/// </para>
/// <para><b>For Beginners:</b> When you have paired data (like measurements from
/// the same subjects at different times), this test checks if there's a consistent
/// difference. It doesn't assume normal distributions, making it more robust than
/// paired t-tests for real-world data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WilcoxonSignedRank<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;

    private Vector<T>? _wStatistics;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public Vector<T>? WStatistics => _wStatistics;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WilcoxonSignedRank(
        int nFeaturesToSelect = 10,
        double alpha = 0.05,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "WilcoxonSignedRank requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var engine = Engine;

        // Signed-rank test of each feature against the target: differences within 1e-10 of 0 are dropped, the rest
        // ranked by magnitude (ties averaged), W = min(W+, W-), tie-corrected normal p-value (scipy.stats.wilcoxon)
        var (w, pValues, nonZero) = FeatureScoringTensorOps.WilcoxonSignedRank(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.AsTensor(target), 1e-10);

        // fewer than 2 non-zero differences: no evidence (W = 0, p = 1)
        var enough = engine.TensorGreaterThan(nonZero, NumOps.FromDouble(2 - 0.5));
        w = FeatureScoringTensorOps.KeepOrFill(w, enough, NumOps.Zero);
        pValues = FeatureScoringTensorOps.KeepOrFill(pValues, enough, NumOps.One);
        _wStatistics = w.ToVector();
        _pValues = pValues.ToVector();

        // Select features with smallest p-values
        _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(pValues, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invSqrt2 = 1.0 / Math.Sqrt(2.0);

        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] mags = ArrayPool<double>.Shared.Rent(n);
        sbyte[] signs = ArrayPool<sbyte>.Shared.Rent(n);
        double[] wArr = ArrayPool<double>.Shared.Rent(p);
        double[] pArr = ArrayPool<double>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);

        try
        {
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                    yVals[i] = Unsafe.Add(ref yRef, i);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                    yVals[i] = Unsafe.Add(ref yRef, i);
            }

            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            for (int j = 0; j < p; j++)
            {
                int m = 0;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double diff = Unsafe.Add(ref xRef, i * p + j) - yVals[i];
                        if (diff > 1e-10)
                        {
                            mags[m] = diff;
                            signs[m] = 1;
                            m++;
                        }
                        else if (diff < -1e-10)
                        {
                            mags[m] = -diff;
                            signs[m] = -1;
                            m++;
                        }
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double diff = Unsafe.Add(ref xRef, i * p + j) - yVals[i];
                        if (diff > 1e-10)
                        {
                            mags[m] = diff;
                            signs[m] = 1;
                            m++;
                        }
                        else if (diff < -1e-10)
                        {
                            mags[m] = -diff;
                            signs[m] = -1;
                            m++;
                        }
                    }
                }

                if (m < 2)
                {
                    wArr[j] = 0.0;
                    pArr[j] = 1.0;
                    continue;
                }

                Array.Sort(mags, signs, 0, m);
                double wPlus = 0.0;
                double wMinus = 0.0;
                double tieCubeSum = 0.0;
                int idx = 0;
                while (idx < m)
                {
                    int end = idx + 1;
                    double v = mags[idx];
                    while (end < m && mags[end] == v)
                        end++;

                    int t = end - idx;
                    if (t > 1)
                        tieCubeSum += (double)t * t * t - t;

                    double avgRank = 0.5 * (idx + end + 1);
                    for (int r = idx; r < end; r++)
                    {
                        if (signs[r] > 0) wPlus += avgRank;
                        else wMinus += avgRank;
                    }

                    idx = end;
                }

                double w = wPlus < wMinus ? wPlus : wMinus;
                double md = m;
                double mean = md * (md + 1.0) * 0.25;
                double variance = md * (md + 1.0) * (2.0 * md + 1.0) / 24.0 - tieCubeSum / 48.0;

                wArr[j] = w;
                if (variance > 0.0)
                {
                    double z = (w - mean) / Math.Sqrt(variance);
                    pArr[j] = ErfcScalar(Math.Abs(z) * invSqrt2);
                }
                else
                {
                    pArr[j] = 1.0;
                }
            }

            var wVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double wDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wVec.AsWritableSpan()));
                ref double pDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref wDst, j) = wArr[j];
                    Unsafe.Add(ref pDst, j) = pArr[j];
                }
            }
            else
            {
                ref float wDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wVec.AsWritableSpan()));
                ref float pDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref wDst, j) = (float)wArr[j];
                    Unsafe.Add(ref pDst, j) = (float)pArr[j];
                }
            }
            _wStatistics = wVec;
            _pValues = pVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++)
                featOrder[j] = j;
            Array.Sort(featOrder, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                double v1 = isDouble ? pArr[i1] : (float)pArr[i1];
                double v2 = isDouble ? pArr[i2] : (float)pArr[i2];
                bool n1 = double.IsNaN(v1);
                bool n2 = double.IsNaN(v2);
                if (n1 != n2) return n1 ? 1 : -1;
                if (!n1)
                {
                    int cmp = v1.CompareTo(v2);
                    if (cmp != 0) return cmp;
                }
                return i1.CompareTo(i2);
            }));

            var selected = new int[topK];
            Array.Copy(featOrder, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(featOrder);
            ArrayPool<double>.Shared.Return(pArr);
            ArrayPool<double>.Shared.Return(wArr);
            ArrayPool<sbyte>.Shared.Return(signs);
            ArrayPool<double>.Shared.Return(mags);
            ArrayPool<double>.Shared.Return(yVals);
        }
    }

    private static double ErfcScalar(double x)
    {
        if (double.IsNaN(x))
            return double.NaN;
        if (x == 0.0)
            return 1.0;

        double ax = Math.Abs(x);
        double res;
        if (ax < 2.0)
        {
            double x2 = ax * ax;
            double term = ax;
            double sum = term;
            for (int k = 1; k <= 100; k++)
            {
                term *= -x2 / k;
                double add = term / (2 * k + 1);
                sum += add;
                if (Math.Abs(add) <= Math.Abs(sum) * 1e-16)
                    break;
            }
            double erfVal = 2.0 / Math.Sqrt(Math.PI) * sum;
            res = 1.0 - erfVal;
        }
        else
        {
            const double fpMin = 1e-300;
            double x2 = ax * ax;
            double b = x2 + 0.5;
            double c = 1.0 / fpMin;
            double d = 1.0 / b;
            double h = d;
            for (int i = 1; i <= 500; i++)
            {
                double an = -i * (i - 0.5);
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
            res = Math.Exp(-x2) * ax / Math.Sqrt(Math.PI) * h;
        }

        if (x < 0.0)
            return 2.0 - res;
        return res < 0.0 ? 0.0 : (res > 1.0 ? 1.0 : res);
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
            throw new InvalidOperationException("WilcoxonSignedRank has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int cols = data.Columns;
            int outCols = _selectedIndices.Length;
            for (int c = 0; c < outCols; c++)
            {
                if ((uint)_selectedIndices[c] >= (uint)cols)
                    throw new ArgumentOutOfRangeException(nameof(data),
                        $"Selected column index {_selectedIndices[c]} is out of range for matrix with {cols} columns.");
            }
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
        throw new NotSupportedException("WilcoxonSignedRank does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WilcoxonSignedRank has not been fitted.");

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
