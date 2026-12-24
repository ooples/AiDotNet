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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Redundancy;

/// <summary>
/// Correlation Cluster based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features by clustering correlated features together and selecting
/// the best representative from each cluster.
/// </para>
/// <para><b>For Beginners:</b> Features that are highly correlated form natural
/// groups. Instead of keeping all similar features, this selector picks one
/// representative from each group, reducing redundancy while keeping diversity.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CorrelationClusterSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _correlationThreshold;

    private Vector<T>? _clusterRepresentativeScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double CorrelationThreshold => _correlationThreshold;
    public Vector<T>? ClusterRepresentativeScores => _clusterRepresentativeScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CorrelationClusterSelector(
        int nFeaturesToSelect = 10,
        double correlationThreshold = 0.8,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _correlationThreshold = correlationThreshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "CorrelationClusterSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);

        // Relevance |corr(feature, target)| and the feature-feature |correlation| matrix
        var relevance = engine.TensorAbs(engine.Reshape(
            FeatureSelectionTensorOps.ColumnCorrelations(x, engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 })), new[] { p }));
        var correlation = engine.TensorAbs(FeatureSelectionTensorOps.ColumnCorrelations(x, x));
        T threshold = NumOps.FromDouble(_correlationThreshold);

        // Agglomerative clustering in order of relevance (most relevant first): each feature not yet in a
        // cluster leads a new one and absorbs every unassigned feature correlated with it at the threshold or
        // more. A leader is the most relevant member of its cluster, so the leaders, in that order, are the
        // cluster representatives.
        var order = PreprocessingTensorOps.StableOrder(relevance, descending: true);
        var assigned = new Tensor<T>(new[] { p });
        var representatives = new List<int>();
        int position = 0;
        while (representatives.Count < _nFeaturesToSelect)
        {
            var taken = assigned.Cast<int>().AsSpan().ToArray();
            while (position < order.Length && taken[order[position]] != 0)
                position++;
            if (position >= order.Length)
                break;

            int leader = order[position];
            representatives.Add(leader);
            var absorbed = PreprocessingTensorOps.OneMinus(engine.TensorLessThan(
                engine.Reshape(engine.TensorSlice(correlation, new[] { leader, 0 }, new[] { 1, p }), new[] { p }), threshold));
            assigned = engine.TensorMax(engine.TensorMax(assigned, absorbed), FeatureSelectionTensorOps.OneHot<T>(leader, p));
        }

        var isRepresentative = new Tensor<T>(new[] { p });
        foreach (int leader in representatives)
            isRepresentative = engine.TensorAdd(isRepresentative, FeatureSelectionTensorOps.OneHot<T>(leader, p));
        _clusterRepresentativeScores = engine.TensorMultiply(isRepresentative, relevance).ToVector();
        _selectedIndices = representatives.OrderBy(index => index).ToArray();

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] xUnitCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] xNorms = ArrayPool<double>.Shared.Rent(p);
        double[] relevance = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        bool[] assigned = ArrayPool<bool>.Shared.Rent(p);
        int[] repsBuf = ArrayPool<int>.Shared.Rent(Math.Min(_nFeaturesToSelect, p));

        try
        {
            double invN = 1.0 / n;
            double yMean = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yMean += Unsafe.Add(ref yRef, i);
                yMean *= invN;

                double ySumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref yRef, i) - yMean;
                    yCentered[i] = dy;
                    ySumSq += dy * dy;
                }
                double yNorm = Math.Sqrt(ySumSq);
                double invYNorm = yNorm > 0.0 ? 1.0 / yNorm : 0.0;
                for (int i = 0; i < n; i++)
                    yCentered[i] *= invYNorm;

                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        mean += Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }
                    mean *= invN;

                    int colBase = j * n;
                    double sumSq = 0.0;
                    double dotY = 0.0;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref xRef, idx) - mean;
                        xUnitCols[colBase + i] = dx;
                        sumSq += dx * dx;
                        dotY += dx * yCentered[i];
                        idx += p;
                    }

                    double norm = Math.Sqrt(sumSq);
                    xNorms[j] = norm;
                    if (norm > 0.0)
                    {
                        double invNorm = 1.0 / norm;
                        for (int i = 0; i < n; i++)
                            xUnitCols[colBase + i] *= invNorm;
                    }

                    relevance[j] = (norm * yNorm > 1e-10) ? Math.Abs(dotY / norm) : 0.0;
                    order[j] = j;
                    assigned[j] = false;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yMean += Unsafe.Add(ref yRef, i);
                yMean *= invN;

                double ySumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref yRef, i) - yMean;
                    yCentered[i] = dy;
                    ySumSq += dy * dy;
                }
                double yNorm = Math.Sqrt(ySumSq);
                double invYNorm = yNorm > 0.0 ? 1.0 / yNorm : 0.0;
                for (int i = 0; i < n; i++)
                    yCentered[i] *= invYNorm;

                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        mean += Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }
                    mean *= invN;

                    int colBase = j * n;
                    double sumSq = 0.0;
                    double dotY = 0.0;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref xRef, idx) - mean;
                        xUnitCols[colBase + i] = dx;
                        sumSq += dx * dx;
                        dotY += dx * yCentered[i];
                        idx += p;
                    }

                    double norm = Math.Sqrt(sumSq);
                    xNorms[j] = norm;
                    if (norm > 0.0)
                    {
                        double invNorm = 1.0 / norm;
                        for (int i = 0; i < n; i++)
                            xUnitCols[colBase + i] *= invNorm;
                    }

                    relevance[j] = (norm * yNorm > 1e-10) ? Math.Abs(dotY / norm) : 0.0;
                    order[j] = j;
                    assigned[j] = false;
                }
            }

            // Stable descending order by relevance (ties by lowest index) via insertion/heapsort
            SortIndicesByScoreDesc(order, relevance, p);

            int maxSelect = Math.Min(_nFeaturesToSelect, p);
            int repCount = 0;
            int position = 0;
            double thresh = _correlationThreshold;

            while (repCount < maxSelect)
            {
                while (position < p && assigned[order[position]])
                    position++;
                if (position >= p)
                    break;

                int leader = order[position];
                repsBuf[repCount++] = leader;
                assigned[leader] = true;

                if (repCount < maxSelect)
                {
                    double leaderNorm = xNorms[leader];
                    int leaderBase = leader * n;
                    for (int j = 0; j < p; j++)
                    {
                        if (assigned[j])
                            continue;

                        double c = 0.0;
                        if (leaderNorm * xNorms[j] > 1e-10)
                        {
                            int jBase = j * n;
                            double dot = 0.0;
                            for (int i = 0; i < n; i++)
                                dot += xUnitCols[leaderBase + i] * xUnitCols[jBase + i];
                            c = Math.Abs(dot);
                        }

                        if (c >= thresh)
                            assigned[j] = true;
                    }
                }
            }

            var repScores = new Vector<T>(p);
            var repSpan = repScores.AsWritableSpan();
            repSpan.Clear();

            var selectedArr = new int[repCount];
            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(repSpan));
                for (int i = 0; i < repCount; i++)
                {
                    int leader = repsBuf[i];
                    selectedArr[i] = leader;
                    Unsafe.Add(ref dstRef, leader) = relevance[leader];
                }
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(repSpan));
                for (int i = 0; i < repCount; i++)
                {
                    int leader = repsBuf[i];
                    selectedArr[i] = leader;
                    Unsafe.Add(ref dstRef, leader) = (float)relevance[leader];
                }
            }

            Array.Sort(selectedArr);
            _clusterRepresentativeScores = repScores;
            _selectedIndices = selectedArr;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(xUnitCols);
            ArrayPool<double>.Shared.Return(xNorms);
            ArrayPool<double>.Shared.Return(relevance);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<bool>.Shared.Return(assigned);
            ArrayPool<int>.Shared.Return(repsBuf);
        }
    }

    private static void SortIndicesByScoreDesc(int[] indices, double[] scores, int count)
    {
        // Build max-heap where root is the WORST (smallest score, or largest index on ties) so pop puts worst at end
        for (int i = (count >> 1) - 1; i >= 0; i--)
            SiftDownWorst(indices, scores, count, i);

        for (int end = count - 1; end > 0; end--)
        {
            int tmp = indices[0];
            indices[0] = indices[end];
            indices[end] = tmp;
            SiftDownWorst(indices, scores, end, 0);
        }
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
            throw new InvalidOperationException("CorrelationClusterSelector has not been fitted.");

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
        throw new NotSupportedException("CorrelationClusterSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CorrelationClusterSelector has not been fitted.");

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
