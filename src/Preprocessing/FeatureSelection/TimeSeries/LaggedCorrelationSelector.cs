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
/// Lagged correlation selector for time series feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Computes cross-correlation between features and target at various lags
/// to find features that predict future target values.
/// </para>
/// <para><b>For Beginners:</b> This finds features whose current values
/// predict future values of the target. A feature might correlate with
/// the target 3 time steps later, making it useful for forecasting.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LaggedCorrelationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _minLag;
    private readonly int _maxLag;

    private Vector<T>? _correlationScores;
    private int[]? _bestLags;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? CorrelationScores => _correlationScores;
    public int[]? BestLags => _bestLags;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LaggedCorrelationSelector(
        int nFeaturesToSelect = 10,
        int minLag = 0,
        int maxLag = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (minLag < 0)
            throw new ArgumentException("Min lag must be non-negative.", nameof(minLag));
        if (maxLag < minLag)
            throw new ArgumentException("Max lag must be >= min lag.", nameof(maxLag));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minLag = minLag;
        _maxLag = maxLag;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "LaggedCorrelationSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        int maxLag = Math.Min(_maxLag, n / 3);

        var x = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        var maxCorr = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        // (lags kept as int: stored in a narrow T such as Half, a lag past 2048 rounds to a neighbouring lag)
        var bestLag = new Tensor<int>(new[] { p });

        for (int lag = _minLag; lag <= maxLag; lag++)
        {
            // Correlate x[0:n-lag] with y[lag:n] (0 for a constant feature or target)
            int nValid = n - lag;
            if (nValid < 3) continue;

            var corr = Engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(
                Engine.TensorSlice(x, new[] { 0, 0 }, new[] { nValid, p }),
                Engine.TensorSlice(y, new[] { lag }, new[] { nValid })));
            var better = Engine.TensorGreaterThan(corr, maxCorr);
            maxCorr = Engine.TensorWhere(better, corr, maxCorr);
            bestLag = Engine.TensorWhere(better.Cast<int>(), PreprocessingTensorOps.Filled(new[] { p }, lag), bestLag);
        }

        _correlationScores = maxCorr.ToVector();
        _bestLags = bestLag.AsSpan().ToArray();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(maxCorr, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int maxLag = Math.Min(_maxLag, n / 3);
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] xCol = ArrayPool<double>.Shared.Rent(n);
        double[] maxCorr = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(maxCorr, 0, p);
            var bestLags = new int[p];

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yVals[i] = Unsafe.Add(ref yRef, i);

                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        xCol[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }

                    double bestC = 0.0;
                    int bestL = 0;
                    for (int lag = _minLag; lag <= maxLag; lag++)
                    {
                        int nValid = n - lag;
                        if (nValid < 3)
                            continue;

                        double sumX = 0.0;
                        double sumY = 0.0;
                        for (int i = 0; i < nValid; i++)
                        {
                            sumX += xCol[i];
                            sumY += yVals[i + lag];
                        }

                        double invNv = 1.0 / nValid;
                        double meanX = sumX * invNv;
                        double meanY = sumY * invNv;

                        double sxx = 0.0;
                        double syy = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < nValid; i++)
                        {
                            double dx = xCol[i] - meanX;
                            double dy = yVals[i + lag] - meanY;
                            sxx += dx * dx;
                            syy += dy * dy;
                            sxy += dx * dy;
                        }

                        double denom = Math.Sqrt(sxx * syy);
                        double c = denom > 1e-10 ? Math.Abs(sxy / denom) : 0.0;
                        if (c > bestC)
                        {
                            bestC = c;
                            bestL = lag;
                        }
                    }

                    maxCorr[j] = bestC;
                    bestLags[j] = bestL;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yVals[i] = Unsafe.Add(ref yRef, i);

                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        xCol[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }

                    double bestC = 0.0;
                    int bestL = 0;
                    for (int lag = _minLag; lag <= maxLag; lag++)
                    {
                        int nValid = n - lag;
                        if (nValid < 3)
                            continue;

                        double sumX = 0.0;
                        double sumY = 0.0;
                        for (int i = 0; i < nValid; i++)
                        {
                            sumX += xCol[i];
                            sumY += yVals[i + lag];
                        }

                        double invNv = 1.0 / nValid;
                        double meanX = sumX * invNv;
                        double meanY = sumY * invNv;

                        double sxx = 0.0;
                        double syy = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < nValid; i++)
                        {
                            double dx = xCol[i] - meanX;
                            double dy = yVals[i + lag] - meanY;
                            sxx += dx * dx;
                            syy += dy * dy;
                            sxy += dx * dy;
                        }

                        double denom = Math.Sqrt(sxx * syy);
                        double c = denom > 1e-10 ? Math.Abs(sxy / denom) : 0.0;
                        if (c > bestC)
                        {
                            bestC = c;
                            bestL = lag;
                        }
                    }

                    maxCorr[j] = bestC;
                    bestLags[j] = bestL;
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dstRef, j) = maxCorr[j];
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dstRef, j) = (float)maxCorr[j];
            }

            _correlationScores = scoreVec;
            _bestLags = bestLags;
            _selectedIndices = SelectTopKIndicesSorted(maxCorr, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(xCol);
            ArrayPool<double>.Shared.Return(maxCorr);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        if (k <= 0)
            return [];

        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heap = new int[k];
        for (int i = 0; i < k; i++)
            heap[i] = i;

        for (int i = (k >> 1) - 1; i >= 0; i--)
            SiftDownWorst(heap, scores, k, i);

        for (int j = k; j < p; j++)
        {
            if (IsBetter(scores[j], j, scores[heap[0]], heap[0]))
            {
                heap[0] = j;
                SiftDownWorst(heap, scores, k, 0);
            }
        }

        Array.Sort(heap);
        return heap;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetter(double scoreA, int idxA, double scoreB, int idxB)
    {
        if (double.IsNaN(scoreA))
            return double.IsNaN(scoreB) && idxA < idxB;
        if (double.IsNaN(scoreB))
            return true;
        return scoreA > scoreB || (scoreA == scoreB && idxA < idxB);
    }

    private static void SiftDownWorst(int[] heap, double[] scores, int size, int pos)
    {
        int item = heap[pos];
        double itemScore = scores[item];
        int half = size >> 1;

        while (pos < half)
        {
            int child = (pos << 1) + 1;
            int right = child + 1;
            if (right < size && IsBetter(scores[heap[child]], heap[child], scores[heap[right]], heap[right]))
                child = right;

            if (IsBetter(scores[heap[child]], heap[child], itemScore, item))
                break;

            heap[pos] = heap[child];
            pos = child;
        }

        heap[pos] = item;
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
            throw new InvalidOperationException("LaggedCorrelationSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            if (rows == 0 || dstCols == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            int[] cols = _selectedIndices;

            for (int i = 0; i < rows; i++)
            {
                int srcRow = i * srcCols;
                int dstRow = i * dstCols;
                for (int j = 0; j < dstCols; j++)
                    dstSpan[dstRow + j] = srcSpan[srcRow + cols[j]];
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("LaggedCorrelationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LaggedCorrelationSelector has not been fitted.");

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
