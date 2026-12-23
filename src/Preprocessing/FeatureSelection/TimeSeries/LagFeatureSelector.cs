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

namespace AiDotNet.Preprocessing.FeatureSelection.TimeSeries;

/// <summary>
/// Lag-based Feature Selection for Time Series.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their lagged correlations with the target,
/// identifying features that have predictive power at different time lags.
/// </para>
/// <para><b>For Beginners:</b> In time series, past values often predict future
/// values. This selector finds features whose past values (lags) are strongly
/// correlated with the target, helping you identify which features are most
/// useful for forecasting.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LagFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _maxLag;

    private Vector<T>? _bestLagCorrelations;
    private int[]? _bestLags;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int MaxLag => _maxLag;
    public Vector<T>? BestLagCorrelations => _bestLagCorrelations;
    public int[]? BestLags => _bestLags;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LagFeatureSelector(
        int nFeaturesToSelect = 10,
        int maxLag = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (maxLag < 1)
            throw new ArgumentException("Max lag must be at least 1.", nameof(maxLag));

        _nFeaturesToSelect = nFeaturesToSelect;
        _maxLag = maxLag;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "LagFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var x = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        var bestCorr = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        // (lags kept as int: stored in a narrow T such as Half, a lag past 2048 rounds to a neighbouring lag)
        var bestLag = new Tensor<int>(new[] { p });

        // Correlation of x at time t with y at time t + lag; keep the first lag with the largest |r|
        for (int lag = 0; lag <= Math.Min(_maxLag, n - 10); lag++)
        {
            var corr = ComputeLaggedCorrelation(x, y, lag, n);
            var better = Engine.TensorGreaterThan(Engine.TensorAbs(corr), Engine.TensorAbs(bestCorr));
            bestCorr = Engine.TensorWhere(better, corr, bestCorr);
            bestLag = Engine.TensorWhere(better.Cast<int>(), PreprocessingTensorOps.Filled(new[] { p }, lag), bestLag);
        }

        var scores = Engine.TensorAbs(bestCorr);
        _bestLagCorrelations = scores.ToVector();
        _bestLags = bestLag.AsSpan().ToArray();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = isDouble ? 1e-10 : (double)1e-10f;

        var xCols = ArrayPool<double>.Shared.Rent(p * n);
        var yFull = ArrayPool<double>.Shared.Rent(n);
        var bestAbsCorr = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        var bestLags = new int[p];
        try
        {
            Array.Clear(bestAbsCorr, 0, p);
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();

            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yFull[i] = Unsafe.Add(ref ySpan, i);
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int i = 0; i < n; i++)
                        xCols[colOff + i] = Unsafe.Add(ref dSpan, i * p + j);
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yFull[i] = Unsafe.Add(ref ySpan, i);
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int i = 0; i < n; i++)
                        xCols[colOff + i] = Unsafe.Add(ref dSpan, i * p + j);
                }
            }

            int maxLagLim = Math.Min(_maxLag, n - 10);
            for (int lag = 0; lag <= maxLagLim; lag++)
            {
                int effN = n - lag;
                if (effN < 2) continue;
                double invEff = 1.0 / effN;

                double yMean = 0.0;
                for (int i = 0; i < effN; i++) yMean += yFull[lag + i];
                yMean *= invEff;

                double syy = 0.0;
                for (int i = 0; i < effN; i++)
                {
                    double dy = yFull[lag + i] - yMean;
                    syy += dy * dy;
                }
                if (syy <= eps) continue;

                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    double xMean = 0.0;
                    for (int i = 0; i < effN; i++) xMean += xCols[colOff + i];
                    xMean *= invEff;

                    double sxx = 0.0, sxy = 0.0;
                    for (int i = 0; i < effN; i++)
                    {
                        double dx = xCols[colOff + i] - xMean;
                        double dy = yFull[lag + i] - yMean;
                        sxx += dx * dx;
                        sxy += dx * dy;
                    }
                    if (sxx > eps)
                    {
                        double absR = Math.Abs(sxy / Math.Sqrt(sxx * syy));
                        if (absR > bestAbsCorr[j])
                        {
                            bestAbsCorr[j] = absR;
                            bestLags[j] = lag;
                        }
                    }
                }
            }

            var scoreVec = new Vector<T>(p);
            var svSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svD, j) = bestAbsCorr[j];
            }
            else
            {
                ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svF, j) = (float)bestAbsCorr[j];
            }
            _bestLagCorrelations = scoreVec;
            _bestLags = bestLags;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = bestAbsCorr[b].CompareTo(bestAbsCorr[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(idxBuf, 0, selected, 0, k);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yFull);
            ArrayPool<double>.Shared.Return(bestAbsCorr);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    /// <summary>
    /// Pearson r of every feature at time t with the target at time t + lag over the overlapping rows, 0 below two
    /// rows or for a constant feature or target.
    /// </summary>
    private Tensor<T> ComputeLaggedCorrelation(Tensor<T> x, Tensor<T> y, int lag, int n)
    {
        int effectiveN = n - lag;
        int p = x.Shape[1];
        if (effectiveN < 2) return PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);

        return PreprocessingTensorOps.TargetCorrelations(
            Engine.TensorSlice(x, new[] { 0, 0 }, new[] { effectiveN, p }),
            Engine.TensorSlice(y, new[] { lag }, new[] { effectiveN }));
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
            throw new InvalidOperationException("LagFeatureSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("LagFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LagFeatureSelector has not been fitted.");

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
