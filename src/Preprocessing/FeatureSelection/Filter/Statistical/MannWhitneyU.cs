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
/// Mann-Whitney U test for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// The Mann-Whitney U test is a non-parametric test that compares the distributions
/// of a feature between two groups. It doesn't assume normality, making it robust
/// for real-world data with outliers or skewed distributions.
/// </para>
/// <para><b>For Beginners:</b> This test asks: "Do the values of this feature tend to
/// be higher in one group than another?" Unlike t-tests, it doesn't require the data
/// to follow a bell curve. It's great for data that's skewed or has outliers.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MannWhitneyU<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;

    private Vector<T>? _uStatistics;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public Vector<T>? UStatistics => _uStatistics;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MannWhitneyU(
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
            "MannWhitneyU requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Split into two groups based on target (binary classification): group 0 is target < 0.5
        var group0 = FilterStatisticTensorOps.BelowMask(target, 0.5, out int n0);
        int n1 = data.Rows - n0;

        if (n0 < 1 || n1 < 1)
        {
            // Fallback if only one class
            _uStatistics = new Vector<T>(p);
            _pValues = FilterStatisticTensorOps.Filled(new[] { p }, NumOps.One).ToVector();
            _selectedIndices = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
            IsFitted = true;
            return;
        }

        // U statistic and tie-corrected normal p-value (scipy.stats.mannwhitneyu, asymptotic, continuity corrected)
        var (u, pValues) = FeatureScoringTensorOps.MannWhitney(FilterStatisticTensorOps.AsTensor(data), group0, n0, n1);
        _uStatistics = u.ToVector();
        _pValues = pValues.ToVector();

        // Select features with smallest p-values
        _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(pValues, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        bool[] isGroup0 = ArrayPool<bool>.Shared.Rent(n);
        double[] colVals = ArrayPool<double>.Shared.Rent(n);
        int[] rowOrder = ArrayPool<int>.Shared.Rent(n);
        double[] uArr = ArrayPool<double>.Shared.Rent(p);
        double[] pArr = ArrayPool<double>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);

        try
        {
            int n0 = 0;
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    bool g0 = Unsafe.Add(ref yRef, i) < 0.5;
                    isGroup0[i] = g0;
                    if (g0) n0++;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    bool g0 = Unsafe.Add(ref yRef, i) < 0.5f;
                    isGroup0[i] = g0;
                    if (g0) n0++;
                }
            }

            int n1 = n - n0;
            if (n0 < 1 || n1 < 1)
            {
                _uStatistics = new Vector<T>(p);
                var onesVec = new Vector<T>(p);
                onesVec.AsWritableSpan().Fill(NumOps.One);
                _pValues = onesVec;
                int tk = Math.Min(_nFeaturesToSelect, p);
                var fallback = new int[tk];
                for (int i = 0; i < tk; i++) fallback[i] = i;
                _selectedIndices = fallback;
                return;
            }

            double nd = n;
            double product = (double)n0 * n1;
            double u0Offset = (double)n0 * (n0 + 1) * 0.5;
            double varScale = product / 12.0;
            double tieDiv = nd * (nd - 1.0);
            double invSqrt2 = 1.0 / Math.Sqrt(2.0);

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
                double rankSum0 = 0.0;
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
                    {
                        if (isGroup0[rowOrder[m]])
                            rankSum0 += avgRank;
                    }

                    idx = end;
                }

                double u0 = rankSum0 - u0Offset;
                double u1 = product - u0;
                double uMin = u0 < u1 ? u0 : u1;
                double uMax = u0 > u1 ? u0 : u1;
                double variance = varScale * ((nd + 1.0) - tieCubeSum / tieDiv);

                uArr[j] = uMin;
                if (variance > 0.0)
                {
                    double dist = uMax - product * 0.5 - 0.5;
                    double z = dist > 0.0 ? dist / Math.Sqrt(variance) : 0.0;
                    double pVal = ErfcScalar(z * invSqrt2);
                    pArr[j] = pVal > 1.0 ? 1.0 : pVal;
                }
                else
                {
                    pArr[j] = 1.0;
                }
            }

            var uVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double uDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(uVec.AsWritableSpan()));
                ref double pDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref uDst, j) = uArr[j];
                    Unsafe.Add(ref pDst, j) = pArr[j];
                }
            }
            else
            {
                ref float uDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(uVec.AsWritableSpan()));
                ref float pDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref uDst, j) = (float)uArr[j];
                    Unsafe.Add(ref pDst, j) = (float)pArr[j];
                }
            }
            _uStatistics = uVec;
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
            ArrayPool<double>.Shared.Return(uArr);
            ArrayPool<int>.Shared.Return(rowOrder);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<bool>.Shared.Return(isGroup0);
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
            // Lentz continued fraction for Q(1/2, x^2) = erfc(x)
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
            throw new InvalidOperationException("MannWhitneyU has not been fitted.");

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
        throw new NotSupportedException("MannWhitneyU does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MannWhitneyU has not been fitted.");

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
