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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Regression;

/// <summary>
/// F-statistic based feature selection for regression.
/// </summary>
/// <remarks>
/// <para>
/// F-Regression computes the F-statistic between each feature and the target,
/// which measures the linear dependency between them. Features with higher
/// F-scores have stronger linear relationships with the target.
/// </para>
/// <para><b>For Beginners:</b> The F-test checks how well each feature can predict
/// the target using a simple line (linear relationship). Features that follow
/// a straighter line with the target get higher scores. Good for finding features
/// that have clear linear patterns with your outcome.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FRegression<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _fScores;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FScores => _fScores;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FRegression(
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

        // Centred sums of every feature with the target (sst = total sum of squares of the target)
        var (sxx, sxy, sst) = FilterStatisticTensorOps.CenteredCrossSums(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.AsTensor(target));
        T epsilon = NumOps.FromDouble(1e-10);
        var zeros = FilterStatisticTensorOps.FilledLike(sxx, NumOps.Zero);

        // A constant feature or target carries no signal: F = 0, p = 1
        var informative = NumOps.LessThan(sst, epsilon)
            ? zeros
            : PreprocessingTensorOps.OneMinus(engine.TensorLessThan(sxx, epsilon));

        // Regression sum of squares SSR = beta^2 Sxx = Sxy^2 / Sxx, error sum of squares SSE = SST - SSR
        var ssr = FilterStatisticTensorOps.GuardedDivide(engine.TensorSquare(sxy), sxx, 0.0, NumOps.Zero);
        var sse = engine.TensorSubtract(FilterStatisticTensorOps.FilledLike(sxx, sst), ssr);

        // F-statistic: (SSR/1) / (SSE/(n-2)); a perfect linear fit leaves no error and gets F = +inf
        var fScores = n > 2
            ? engine.TensorWhere(
                informative,
                FilterStatisticTensorOps.SeparationAwareRatio(ssr, engine.TensorDivideScalar(sse, NumOps.FromDouble(n - 2)), 1e-10),
                zeros)
            : zeros;
        _fScores = fScores.ToVector();

        // p = P(F(1, n - 2) > F) from the F distribution (scipy.stats.f.sf)
        _pValues = n > 2
            ? FilterStatisticTensorOps.FSurvival(fScores, 1, n - 2).ToVector()
            : FilterStatisticTensorOps.FilledLike(fScores, NumOps.One).ToVector();

        // Select top features by F-score
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(fScores, Math.Min(_nFeaturesToSelect, p));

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
        double[] fScores = ArrayPool<double>.Shared.Rent(p);
        double[] pVals = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(meanX, 0, p);
            Array.Clear(sxx, 0, p);
            Array.Clear(sxy, 0, p);

            double invN = 1.0 / n;
            double meanY = 0.0;
            double sst = 0.0;
            var dataSpan = data.AsSpan();
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);

            if (isDouble)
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
                    sst += dy * dy;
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
                    sst += dy * dy;
                    int rowOff = i * p;
                    for (int f = 0; f < p; f++)
                    {
                        double dx = Unsafe.Add(ref dRef, rowOff + f) - meanX[f];
                        sxx[f] += dx * dx;
                        sxy[f] += dx * dy;
                    }
                }
            }

            if (n <= 2 || sst < 1e-10)
            {
                Array.Clear(fScores, 0, p);
                for (int f = 0; f < p; f++) pVals[f] = 1.0;
            }
            else
            {
                int dfRes = n - 2;
                double invDfRes = 1.0 / dfRes;
                for (int f = 0; f < p; f++)
                {
                    if (sxx[f] < 1e-10)
                    {
                        fScores[f] = 0.0;
                        pVals[f] = 1.0;
                    }
                    else
                    {
                        double ssr = (sxy[f] * sxy[f]) / sxx[f];
                        double sse = sst - ssr;
                        double msErr = sse * invDfRes;
                        double fStat;
                        if (msErr > 1e-10)
                            fStat = ssr / msErr;
                        else if (ssr > 1e-10)
                            fStat = double.PositiveInfinity;
                        else
                            fStat = 0.0;
                        fScores[f] = fStat;
                        pVals[f] = FSurvivalScalar(fStat, dfRes);
                    }
                }
            }

            var fVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double fRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref fRef, f) = fScores[f];
                    Unsafe.Add(ref pRef, f) = pVals[f];
                }
            }
            else
            {
                ref float fRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref fRef, f) = (float)fScores[f];
                    Unsafe.Add(ref pRef, f) = (float)pVals[f];
                }
            }

            _fScores = fVec;
            _pValues = pVec;
            _selectedIndices = SelectTopKIndicesSorted(fScores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(meanX);
            ArrayPool<double>.Shared.Return(sxx);
            ArrayPool<double>.Shared.Return(sxy);
            ArrayPool<double>.Shared.Return(fScores);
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
        if (x >= 1.0)
            return oneMinusX > 0.0 && oneMinusX < 1.0 ? 1.0 - RegularizedIncompleteBetaScalar(b, a, oneMinusX, 1.0) : 1.0;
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
                throw new ArgumentOutOfRangeException(nameof(selectedIndices), $"Column index {selectedIndices[c]} is out of range [0, {srcCols}).");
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
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
