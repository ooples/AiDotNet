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

namespace AiDotNet.Preprocessing.FeatureSelection.Statistical;

/// <summary>
/// Spearman Rank Correlation Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their Spearman rank correlation with the target,
/// which measures monotonic relationships without assuming linearity.
/// </para>
/// <para><b>For Beginners:</b> Spearman correlation uses ranks instead of actual
/// values. It converts each variable to ranks (1st, 2nd, 3rd, etc.) and then
/// computes the correlation of those ranks. This makes it robust to outliers
/// and able to detect non-linear but monotonic (always increasing or decreasing)
/// relationships.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SpearmanCorrelationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _correlationScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? CorrelationScores => _correlationScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SpearmanCorrelationSelector(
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
            "SpearmanCorrelationSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // |Spearman rho| = |Pearson correlation of the average ranks| (scipy.stats.spearmanr)
        var xRanks = SelectorTensorOps.AverageRanks(Tensor<T>.FromMatrix(data));
        var yRanks = SelectorTensorOps.AverageRanks(Engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }));
        var scores = Engine.TensorAbs(SelectorTensorOps.PearsonWithColumn(xRanks, yRanks));
        _correlationScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] keys = ArrayPool<double>.Shared.Rent(n);
        int[] order = ArrayPool<int>.Shared.Rent(n);
        double[] yCenteredRanks = ArrayPool<double>.Shared.Rent(n);
        double[] xRanks = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double rankMean = 0.5 * (n + 1);
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    keys[i] = Unsafe.Add(ref yRef, i);
                    order[i] = i;
                }
                ComputeAverageRanks(keys, order, n, yCenteredRanks);

                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = yCenteredRanks[i] - rankMean;
                    yCenteredRanks[i] = dy;
                    syy += dy * dy;
                }
                bool yValid = syy > 1e-10;

                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    if (!yValid)
                    {
                        scores[j] = 0.0;
                        Unsafe.Add(ref dstRef, j) = 0.0;
                        continue;
                    }

                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        keys[i] = Unsafe.Add(ref xRef, idx);
                        order[i] = i;
                        idx += p;
                    }

                    ComputeAverageRanks(keys, order, n, xRanks);
                    double sxx = 0.0;
                    double sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = xRanks[i] - rankMean;
                        sxx += dx * dx;
                        sxy += dx * yCenteredRanks[i];
                    }

                    double s = sxx > 1e-10 ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                    scores[j] = s;
                    Unsafe.Add(ref dstRef, j) = s;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    keys[i] = Unsafe.Add(ref yRef, i);
                    order[i] = i;
                }
                ComputeAverageRanks(keys, order, n, yCenteredRanks);

                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = yCenteredRanks[i] - rankMean;
                    yCenteredRanks[i] = dy;
                    syy += dy * dy;
                }
                bool yValid = syy > 1e-10;

                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    if (!yValid)
                    {
                        scores[j] = 0.0;
                        Unsafe.Add(ref dstRef, j) = 0.0f;
                        continue;
                    }

                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        keys[i] = Unsafe.Add(ref xRef, idx);
                        order[i] = i;
                        idx += p;
                    }

                    ComputeAverageRanks(keys, order, n, xRanks);
                    double sxx = 0.0;
                    double sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = xRanks[i] - rankMean;
                        sxx += dx * dx;
                        sxy += dx * yCenteredRanks[i];
                    }

                    double s = sxx > 1e-10 ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                    scores[j] = s;
                    Unsafe.Add(ref dstRef, j) = (float)s;
                }
            }

            _correlationScores = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(keys);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(yCenteredRanks);
            ArrayPool<double>.Shared.Return(xRanks);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static void ComputeAverageRanks(double[] keys, int[] order, int n, double[] ranks)
    {
        Array.Sort(keys, order, 0, n);
        int i = 0;
        while (i < n)
        {
            int end = i + 1;
            double v = keys[i];
            while (end < n && keys[end] == v)
                end++;

            double avgRank = 1.0 + 0.5 * (i + end - 1);
            for (int k = i; k < end; k++)
                ranks[order[k]] = avgRank;

            i = end;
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
            throw new InvalidOperationException("SpearmanCorrelationSelector has not been fitted.");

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
        throw new NotSupportedException("SpearmanCorrelationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SpearmanCorrelationSelector has not been fitted.");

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
