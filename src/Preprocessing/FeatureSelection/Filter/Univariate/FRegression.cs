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

                r2Vals[f] = r2;
                fStats[f] = fStat;
            }

            var r2Vec = new Vector<T>(p);
            var fVec = new Vector<T>(p);
            if (typeof(T) == typeof(double))
            {
                ref double r2Ref = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r2Vec.AsWritableSpan()));
                ref double fRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref r2Ref, f) = r2Vals[f];
                    Unsafe.Add(ref fRef, f) = fStats[f];
                }
            }
            else
            {
                ref float r2Ref = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r2Vec.AsWritableSpan()));
                ref float fRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref r2Ref, f) = (float)r2Vals[f];
                    Unsafe.Add(ref fRef, f) = (float)fStats[f];
                }
            }

            // p-values, significance and ranking through the reference helpers (direct CPU for float/double), from
            // the published T statistics: float input compares float p-values with the float-converted threshold
            // and ranks float values, so ties at float precision keep the lower index as on the tensor path
            var fStatistics = Tensor<T>.FromVector(fVec);
            var pValues = FilterStatisticTensorOps.FSurvival(fStatistics, 1, dfResidual);
            _rSquaredValues = r2Vec;
            _fStatistics = fVec;
            _pValues = pValues.ToVector();
            _selectedIndices = FilterStatisticTensorOps.SignificantOrTopK(
                pValues, NumOps.FromDouble(_pValueThreshold), fStatistics, _nFeaturesToSelect);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(meanX);
            ArrayPool<double>.Shared.Return(sxx);
            ArrayPool<double>.Shared.Return(sxy);
            ArrayPool<double>.Shared.Return(r2Vals);
            ArrayPool<double>.Shared.Return(fStats);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        FilterFastPathOps.ValidateSelectedColumns(selectedIndices, srcCols);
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
