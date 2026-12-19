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
/// F-Regression for feature selection based on linear relationship with continuous target.
/// </summary>
/// <remarks>
/// <para>
/// Computes the F-statistic for a univariate linear regression between each feature and
/// the continuous target. Features with higher F-statistics have stronger linear
/// relationships with the target.
/// </para>
/// <para><b>For Beginners:</b> For regression problems (predicting continuous values),
/// we need to know which features have a linear relationship with what we're predicting.
/// F-regression fits a simple line between each feature and the target, then measures
/// how well that line explains the variation in the target.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FRegression<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _pValueThreshold;

    private Vector<T>? _fStatistics;
    private Vector<T>? _pValues;
    private Vector<T>? _rSquaredValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FStatistics => _fStatistics;
    public Vector<T>? PValues => _pValues;
    public Vector<T>? RSquaredValues => _rSquaredValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FRegression(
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
            "FRegression requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Centred sums of every feature with the target (ssTotal = total sum of squares of the target)
        var (sxx, sxy, ssTotal) = FilterStatisticTensorOps.CenteredCrossSums(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.AsTensor(target));

        // Slope beta1 = Sxy / Sxx (0 for a constant feature)
        var beta1 = FilterStatisticTensorOps.GuardedDivide(sxy, sxx, 1e-10, NumOps.Zero);

        // Residual sum of squares sum (y - ybar - beta1 (x - xbar))^2 = Syy - 2 beta1 Sxy + beta1^2 Sxx
        var ssTotalTensor = FilterStatisticTensorOps.FilledLike(sxx, ssTotal);
        var ssResidual = engine.TensorMax(
            engine.TensorAdd(
                engine.TensorSubtract(ssTotalTensor, engine.TensorMultiplyScalar(engine.TensorMultiply(beta1, sxy), NumOps.FromDouble(2))),
                engine.TensorMultiply(engine.TensorSquare(beta1), sxx)),
            NumOps.Zero);

        // Regression sum of squares
        var ssRegression = engine.TensorSubtract(ssTotalTensor, ssResidual);

        // R-squared
        _rSquaredValues = NumOps.GreaterThan(ssTotal, NumOps.FromDouble(1e-10))
            ? engine.TensorMax(engine.TensorDivideScalar(ssRegression, ssTotal), NumOps.Zero).ToVector()
            : FilterStatisticTensorOps.FilledLike(sxx, NumOps.Zero).ToVector();

        // F-statistic: F = (SSR/1) / (SSE/(n-2)); a perfect linear fit leaves no residual and gets F = +inf
        int dfResidual = Math.Max(1, n - 2);
        var msResidual = engine.TensorDivideScalar(ssResidual, NumOps.FromDouble(dfResidual));
        var fStatistics = FilterStatisticTensorOps.SeparationAwareRatio(ssRegression, msResidual, 1e-10);
        _fStatistics = fStatistics.ToVector();

        // P-value from the F-distribution (1, n-2 degrees of freedom), scipy.stats.f.sf
        var pValues = FilterStatisticTensorOps.FSurvival(fStatistics, 1, dfResidual);
        _pValues = pValues.ToVector();

        // Select significant features or top by F-statistic
        _selectedIndices = FilterStatisticTensorOps.SignificantOrTopK(
            pValues, NumOps.FromDouble(_pValueThreshold), fStatistics, _nFeaturesToSelect);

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
            throw new InvalidOperationException("FRegression has not been fitted.");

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
        double[] meanX = ArrayPool<double>.Shared.Rent(p);
        double[] sxx = ArrayPool<double>.Shared.Rent(p);
        double[] sxy = ArrayPool<double>.Shared.Rent(p);
        double[] r2Vals = ArrayPool<double>.Shared.Rent(p);
        double[] fStats = ArrayPool<double>.Shared.Rent(p);
        double[] pVals = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(meanX, 0, p);
            Array.Clear(sxx, 0, p);
            Array.Clear(sxy, 0, p);

            double invN = 1.0 / n;
            double meanY = 0.0;
            double ssTotal = 0.0;
            var dataSpan = data.AsSpan();
            var ySpan = target.AsSpan();

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    meanY += Unsafe.Add(ref yRef, i);
                    int rowOff = i * p;
                    for (int f = 0; f < p; f++)
                        meanX[f] += Unsafe.Add(ref dRef, rowOff + f);
                }
                meanY *= invN;
                for (int f = 0; f < p; f++) meanX[f] *= invN;

                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref yRef, i) - meanY;
                    ssTotal += dy * dy;
                    int rowOff = i * p;
                    for (int f = 0; f < p; f++)
                    {
                        double dx = Unsafe.Add(ref dRef, rowOff + f) - meanX[f];
                        sxx[f] += dx * dx;
                        sxy[f] += dx * dy;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    meanY += Unsafe.Add(ref yRef, i);
                    int rowOff = i * p;
                    for (int f = 0; f < p; f++)
                        meanX[f] += Unsafe.Add(ref dRef, rowOff + f);
                }
                meanY *= invN;
                for (int f = 0; f < p; f++) meanX[f] *= invN;

                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref yRef, i) - meanY;
                    ssTotal += dy * dy;
                    int rowOff = i * p;
                    for (int f = 0; f < p; f++)
                    {
                        double dx = Unsafe.Add(ref dRef, rowOff + f) - meanX[f];
                        sxx[f] += dx * dx;
                        sxy[f] += dx * dy;
                    }
                }
            }

            int dfResidual = Math.Max(1, n - 2);
            double invDfRes = 1.0 / dfResidual;
            bool hasSsTotal = ssTotal > 1e-10;
            double invSsTotal = hasSsTotal ? 1.0 / ssTotal : 0.0;
            int sigCount = 0;

            for (int f = 0; f < p; f++)
            {
                double beta1 = sxx[f] > 1e-10 ? sxy[f] / sxx[f] : 0.0;
                double ssRes = ssTotal - 2.0 * beta1 * sxy[f] + beta1 * beta1 * sxx[f];
                if (ssRes < 0.0) ssRes = 0.0;
                double ssReg = ssTotal - ssRes;
                double r2 = hasSsTotal ? Math.Max(0.0, ssReg * invSsTotal) : 0.0;
                double msRes = ssRes * invDfRes;
                double fStat;
                if (msRes > 1e-10)
                    fStat = ssReg / msRes;
                else if (ssReg > 1e-10)
                    fStat = double.PositiveInfinity;
                else
                    fStat = 0.0;

                double pVal = FSurvivalScalar(fStat, dfResidual);
                r2Vals[f] = r2;
                fStats[f] = fStat;
                pVals[f] = pVal;
                if (pVal < _pValueThreshold) sigCount++;
            }

            var r2Vec = new Vector<T>(p);
            var fVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (typeof(T) == typeof(double))
            {
                ref double r2Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r2Vec.AsWritableSpan()));
                ref double fRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref r2Ref, f) = r2Vals[f];
                    Unsafe.Add(ref fRef, f) = fStats[f];
                    Unsafe.Add(ref pRef, f) = pVals[f];
                }
            }
            else
            {
                ref float r2Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r2Vec.AsWritableSpan()));
                ref float fRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref r2Ref, f) = (float)r2Vals[f];
                    Unsafe.Add(ref fRef, f) = (float)fStats[f];
                    Unsafe.Add(ref pRef, f) = (float)pVals[f];
                }
            }

            _rSquaredValues = r2Vec;
            _fStatistics = fVec;
            _pValues = pVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            if (sigCount >= k)
            {
                for (int f = 0; f < p; f++)
                {
                    if (!(pVals[f] < _pValueThreshold))
                        pVals[f] = double.MaxValue;
                }
                _selectedIndices = SelectBottomKIndicesSorted(pVals, p, k);
            }
            else
            {
                _selectedIndices = SelectTopKIndicesSorted(fStats, p, k);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(meanX);
            ArrayPool<double>.Shared.Return(sxx);
            ArrayPool<double>.Shared.Return(sxy);
            ArrayPool<double>.Shared.Return(r2Vals);
            ArrayPool<double>.Shared.Return(fStats);
            ArrayPool<double>.Shared.Return(pVals);
        }
    }

    private static double FSurvivalScalar(double f, double d2)
    {
        if (double.IsNaN(f)) return double.NaN;
        if (double.IsPositiveInfinity(f)) return 0.0;
        if (f <= 0.0) return 1.0;
        double scaled = f / d2;
        double x = 1.0 / (1.0 + scaled);
        double oneMinusX = 1.0 / (1.0 + 1.0 / scaled);
        return RegularizedIncompleteBetaScalar(d2 * 0.5, 0.5, x, oneMinusX);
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
        throw new NotSupportedException("FRegression does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FRegression has not been fitted.");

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
