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
/// Wilcoxon Signed-Rank test for paired non-parametric feature selection.
/// </summary>
/// <remarks>
/// <para>
/// The Wilcoxon Signed-Rank test compares paired samples without assuming normality.
/// Useful when comparing features across matched/paired observations.
/// </para>
/// <para><b>For Beginners:</b> This test works with paired data (before/after, matched pairs).
/// It ranks the absolute differences and compares positive vs negative ranks.
/// Good for non-normal paired comparisons.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WilcoxonSignedRank<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _wStatistics;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? WStatistics => _wStatistics;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WilcoxonSignedRank(int nFeaturesToSelect = 10, int[]? columnIndices = null)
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
            "WilcoxonSignedRank requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var engine = Engine;

        // Signed-rank test of each feature against the target: differences within 1e-10 of 0 are dropped, the rest
        // ranked by magnitude (ties averaged), W = min(W+, W-), tie-corrected normal p-value (scipy.stats.wilcoxon)
        var (w, pValues, nonZero) = FeatureScoringTensorOps.WilcoxonSignedRank(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.AsTensor(target), 1e-10);

        // fewer than 1 non-zero differences: no evidence (W = 0, p = 1)
        var enough = engine.TensorGreaterThan(nonZero, NumOps.FromDouble(1 - 0.5));
        w = FeatureScoringTensorOps.KeepOrFill(w, enough, NumOps.Zero);
        pValues = FeatureScoringTensorOps.KeepOrFill(pValues, enough, NumOps.One);
        _wStatistics = w.ToVector();
        _pValues = pValues.ToVector();

        // Select features with smallest p-values
        _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(pValues, Math.Min(_nFeaturesToSelect, p));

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
            throw new InvalidOperationException("WilcoxonSignedRank has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (p == 0)
        {
            _wStatistics = new Vector<T>(0);
            _pValues = new Vector<T>(0);
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        double[] yArr = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        double[] absDiff = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        sbyte[] signs = ArrayPool<sbyte>.Shared.Rent(Math.Max(1, n));
        int[] idx = ArrayPool<int>.Shared.Rent(Math.Max(1, n));
        double[] wArr = ArrayPool<double>.Shared.Rent(p);
        double[] pArr = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            if (isDouble)
            {
                ReadOnlySpan<double> ySpan = Unsafe.As<Vector<double>>(target).AsSpan();
                for (int i = 0; i < n; i++) yArr[i] = ySpan[i];
            }
            else
            {
                ReadOnlySpan<float> ySpan = Unsafe.As<Vector<float>>(target).AsSpan();
                for (int i = 0; i < n; i++) yArr[i] = ySpan[i];
            }

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            const double ZeroTol = 1e-10;
            double invSqrt2 = 1.0 / Math.Sqrt(2.0);

            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                int m = 0;
                for (int i = 0; i < n; i++)
                {
                    double xv = isDouble
                        ? Unsafe.Add(ref xRefD, i * p + j)
                        : Unsafe.Add(ref xRefF, i * p + j);
                    double diff = xv - yArr[i];
                    double ad = Math.Abs(diff);
                    if (ad > ZeroTol)
                    {
                        absDiff[m] = ad;
                        signs[m] = diff > 0.0 ? (sbyte)1 : (sbyte)-1;
                        idx[m] = m;
                        m++;
                    }
                }

                if (m < 1)
                {
                    wArr[j] = 0.0;
                    pArr[j] = 1.0;
                    continue;
                }

                Array.Sort(absDiff, idx, 0, m);

                double wPlus = 0.0;
                double wMinus = 0.0;
                double tieCorrection = 0.0;
                int pos = 0;
                while (pos < m)
                {
                    int end = pos + 1;
                    double baseVal = absDiff[pos];
                    while (end < m && absDiff[end] == baseVal)
                        end++;
                    int count = end - pos;
                    double avgRank = 0.5 * (pos + 1 + end);
                    if (count > 1)
                    {
                        double t = count;
                        tieCorrection += t * (t * t - 1.0);
                    }
                    for (int k = pos; k < end; k++)
                    {
                        if (signs[idx[k]] > 0) wPlus += avgRank;
                        else wMinus += avgRank;
                    }
                    pos = end;
                }

                double w = wPlus < wMinus ? wPlus : wMinus;
                double md = m;
                double mean = md * (md + 1.0) * 0.25;
                double variance = md * (md + 1.0) * (2.0 * md + 1.0) / 24.0 - tieCorrection / 48.0;
                double pVal;
                if (variance > 0.0)
                {
                    double z = (w - mean) / Math.Sqrt(variance);
                    pVal = ErfcScalar(Math.Abs(z) * invSqrt2);
                }
                else
                {
                    pVal = 1.0;
                }

                wArr[j] = w;
                pArr[j] = pVal;
            }

            var wVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> wDst = Unsafe.As<Vector<double>>(wVec).AsWritableSpan();
                Span<double> pDst = Unsafe.As<Vector<double>>(pVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    wDst[j] = wArr[j];
                    pDst[j] = pArr[j];
                }
            }
            else
            {
                Span<float> wDst = Unsafe.As<Vector<float>>(wVec).AsWritableSpan();
                Span<float> pDst = Unsafe.As<Vector<float>>(pVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    wDst[j] = (float)wArr[j];
                    pDst[j] = (float)pArr[j];
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = pArr[i1].CompareTo(pArr[i2]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++)
                selected[k] = order[k];
            Array.Sort(selected);

            _wStatistics = wVec;
            _pValues = pVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yArr);
            ArrayPool<double>.Shared.Return(absDiff);
            ArrayPool<sbyte>.Shared.Return(signs);
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(wArr);
            ArrayPool<double>.Shared.Return(pArr);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static double ErfcScalar(double x)
    {
        if (x < 0.0)
            return 2.0 - ErfcScalar(-x);
        if (x == 0.0)
            return 1.0;
        if (x > 27.0)
            return 0.0;

        const double InvSqrtPi = 0.56418958354775628694807945156077;
        double x2 = x * x;
        if (x < 1.5)
        {
            // Power series for erf(x) = (2/sqrt(pi)) * sum_{k=0}^inf (-1)^k * x^(2k+1) / (k! * (2k+1))
            double term = x;
            double sum = x;
            for (int k = 1; k < 64; k++)
            {
                term *= -x2 / k;
                double delta = term / (2 * k + 1);
                sum += delta;
                if (Math.Abs(delta) <= Math.Abs(sum) * 1e-16)
                    break;
            }
            double res = 1.0 - 2.0 * InvSqrtPi * sum;
            return res < 0.0 ? 0.0 : res;
        }

        // Continued fraction (modified Lentz) for erfc(x) = (exp(-x^2)/sqrt(pi)) * (1 / (x + 0.5/(x + 1/(x + 1.5/(x + ...)))))
        const double Tiny = 1e-30;
        double c = 1.0 / Tiny;
        double d = 1.0 / x;
        double f = d;
        for (int k = 1; k < 100; k++)
        {
            double a = 0.5 * k;
            d = x + a * d;
            if (Math.Abs(d) < Tiny) d = Tiny;
            c = x + a / c;
            if (Math.Abs(c) < Tiny) c = Tiny;
            d = 1.0 / d;
            double delta = c * d;
            f *= delta;
            if (Math.Abs(delta - 1.0) <= 1e-15)
                break;
        }

        return InvSqrtPi * Math.Exp(-x2) * f;
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        for (int c = 0; c < k; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)p)
                throw new ArgumentOutOfRangeException(nameof(selectedIndices),
                    $"Selected column index {selectedIndices[c]} is out of range for matrix with {p} columns.");
        }
        var result = new Matrix<T>(n, k);
        if (n == 0 || k == 0)
            return result;

        if (typeof(T) == typeof(double))
        {
            ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
            Span<double> dst = Unsafe.As<Matrix<double>>(result).AsWritableSpan();
            ref double srcRef = ref MemoryMarshal.GetReference(src);
            ref double dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }
        else
        {
            ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
            Span<float> dst = Unsafe.As<Matrix<float>>(result).AsWritableSpan();
            ref float srcRef = ref MemoryMarshal.GetReference(src);
            ref float dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }

        return result;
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
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
