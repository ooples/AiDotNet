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
/// Autocorrelation-based feature selection for time series data.
/// </summary>
/// <remarks>
/// <para>
/// Autocorrelation measures how a feature correlates with itself at different time lags.
/// Features with strong autocorrelation patterns often contain predictable structure
/// that can be useful for time series forecasting.
/// </para>
/// <para><b>For Beginners:</b> Autocorrelation asks: "How similar is today's value
/// to yesterday's, the day before, etc.?" Features with high autocorrelation have
/// patterns that repeat or persist over time, making them potentially valuable for
/// predicting future values.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class AutocorrelationFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _maxLag;
    private readonly double _minAutocorrelation;

    private Vector<T>? _autocorrelationScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int MaxLag => _maxLag;
    public Vector<T>? AutocorrelationScores => _autocorrelationScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public AutocorrelationFS(
        int nFeaturesToSelect = 10,
        int maxLag = 10,
        double minAutocorrelation = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (maxLag < 1)
            throw new ArgumentException("Max lag must be at least 1.", nameof(maxLag));

        _nFeaturesToSelect = nFeaturesToSelect;
        _maxLag = maxLag;
        _minAutocorrelation = minAutocorrelation;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCoreCpuDirect(data, n, p);
            return;
        }

        // Centre every column and compute its population variance
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var variance = SelectorTensorOps.ColumnMeanOfSquares(centered, n);
        var varying = PreprocessingTensorOps.AtLeast(variance, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var safeVariance = Engine.TensorWhere(varying, variance, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));

        // Compute |autocorrelation| (lag covariance over n - lag, divided by the variance) for each lag and take max
        var maxAutocorr = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        int effectiveMaxLag = Math.Min(_maxLag, n - 1);
        for (int lag = 1; lag <= effectiveMaxLag; lag++)
        {
            var covariance = SelectorTensorOps.LagMeans(centered, lag);
            maxAutocorr = Engine.TensorMax(maxAutocorr, Engine.TensorAbs(Engine.TensorDivide(covariance, safeVariance)));
        }

        var scores = SelectorTensorOps.ZeroUnless(varying, maxAutocorr);
        _autocorrelationScores = scores.ToVector();

        // Filter by minimum autocorrelation and select top features
        _selectedIndices = PreprocessingTensorOps.TopKAtLeastSorted(
            scores, NumOps.FromDouble(_minAutocorrelation), _nFeaturesToSelect);

        if (_selectedIndices.Length == 0 && p > 0)
        {
            // If no features pass threshold, take the top feature
            _selectedIndices = new[] { PreprocessingTensorOps.FirstArgMax(scores) };
        }
        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        var dataSpan = data.AsSpan();
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] eligible = ArrayPool<int>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            int effectiveMaxLag = Math.Min(_maxLag, n - 1);
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    double sum = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colBuf[i] = v;
                        sum += v;
                        idx += p;
                    }

                    double mean = sum * invN;
                    double sumSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = colBuf[i] - mean;
                        colBuf[i] = d;
                        sumSq += d * d;
                    }

                    double variance = sumSq * invN;
                    double best = 0.0;
                    if (variance >= 1e-10)
                    {
                        double invVar = 1.0 / variance;
                        for (int lag = 1; lag <= effectiveMaxLag; lag++)
                        {
                            int len = n - lag;
                            double lagSum = 0.0;
                            for (int i = 0; i < len; i++)
                                lagSum += colBuf[i] * colBuf[i + lag];
                            double ac = Math.Abs((lagSum / len) * invVar);
                            if (ac > best)
                                best = ac;
                        }
                    }

                    scores[j] = best;
                    Unsafe.Add(ref dstRef, j) = best;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    double sum = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colBuf[i] = v;
                        sum += v;
                        idx += p;
                    }

                    double mean = sum * invN;
                    double sumSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = colBuf[i] - mean;
                        colBuf[i] = d;
                        sumSq += d * d;
                    }

                    double variance = sumSq * invN;
                    double best = 0.0;
                    if (variance >= 1e-10)
                    {
                        double invVar = 1.0 / variance;
                        for (int lag = 1; lag <= effectiveMaxLag; lag++)
                        {
                            int len = n - lag;
                            double lagSum = 0.0;
                            for (int i = 0; i < len; i++)
                                lagSum += colBuf[i] * colBuf[i + lag];
                            double ac = Math.Abs((lagSum / len) * invVar);
                            if (ac > best)
                                best = ac;
                        }
                    }

                    scores[j] = best;
                    Unsafe.Add(ref dstRef, j) = (float)best;
                }
            }

            _autocorrelationScores = scoreVec;

            int eligCount = 0;
            for (int j = 0; j < p; j++)
            {
                if (scores[j] >= _minAutocorrelation)
                    eligible[eligCount++] = j;
            }

            if (eligCount == 0)
            {
                int topIdx = 0;
                double topVal = scores[0];
                for (int j = 1; j < p; j++)
                {
                    if (scores[j] > topVal)
                    {
                        topVal = scores[j];
                        topIdx = j;
                    }
                }
                _selectedIndices = new[] { topIdx };
            }
            else
            {
                int k = Math.Min(_nFeaturesToSelect, eligCount);
                _selectedIndices = SelectTopKEligibleIndicesSorted(scores, eligible, eligCount, k);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(eligible);
        }
    }

    private static int[] SelectTopKEligibleIndicesSorted(double[] scores, int[] eligible, int count, int k)
    {
        if (k <= 0)
            return [];

        if (k >= count)
        {
            var all = new int[count];
            Array.Copy(eligible, 0, all, 0, count);
            return all;
        }

        var heap = new int[k];
        for (int i = 0; i < k; i++)
            heap[i] = eligible[i];

        for (int i = (k >> 1) - 1; i >= 0; i--)
            SiftDownWorst(heap, scores, k, i);

        for (int pos = k; pos < count; pos++)
        {
            int idx = eligible[pos];
            if (IsBetter(scores[idx], idx, scores[heap[0]], heap[0]))
            {
                heap[0] = idx;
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
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("AutocorrelationFS has not been fitted.");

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
        throw new NotSupportedException("AutocorrelationFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("AutocorrelationFS has not been fitted.");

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
