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
/// Kendall's Tau Correlation Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their Kendall's tau rank correlation with the target,
/// which is robust to outliers and non-linear monotonic relationships.
/// </para>
/// <para><b>For Beginners:</b> Kendall's tau measures how well the ordering of one
/// variable matches the ordering of another. It counts pairs where both variables
/// agree on which item is "larger" vs pairs where they disagree. It's robust to
/// outliers because it only uses ranks, not actual values.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KendallTauSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _tauScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? TauScores => _tauScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KendallTauSelector(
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
            "KendallTauSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // |tau-b| as scipy.stats.kendalltau: pairs tied in both variables count as ties in each
        var scores = Engine.TensorAbs(SelectorTensorOps.KendallTau(
            Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target), tauB: true));
        _tauScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] yBuf = ArrayPool<double>.Shared.Rent(n);
        double[] xBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yBuf[i] = Unsafe.Add(ref yRef, i);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yBuf[i] = Unsafe.Add(ref yRef, i);
            }

            long untiedY = 0;
            for (int i = 0; i < n; i++)
            {
                double yi = yBuf[i];
                for (int k = i + 1; k < n; k++)
                {
                    if (Math.Abs(yi - yBuf[k]) >= 1e-10)
                        untiedY++;
                }
            }

            var tauVec = new Vector<T>(p);
            var tauSpan = tauVec.AsWritableSpan();

            if (untiedY == 0)
            {
                Array.Clear(scores, 0, p);
                tauSpan.Clear();
            }
            else if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tauSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        xBuf[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }

                    long untiedX = 0;
                    long diffCD = 0;
                    for (int i = 0; i < n; i++)
                    {
                        double xi = xBuf[i];
                        double yi = yBuf[i];
                        for (int k = i + 1; k < n; k++)
                        {
                            double dx = xi - xBuf[k];
                            if (Math.Abs(dx) >= 1e-10)
                            {
                                untiedX++;
                                double dy = yi - yBuf[k];
                                if (Math.Abs(dy) >= 1e-10)
                                    diffCD += (dx > 0.0 == dy > 0.0) ? 1 : -1;
                            }
                        }
                    }

                    double tau = untiedX > 0 ? Math.Abs(diffCD / Math.Sqrt((double)untiedX * untiedY)) : 0.0;
                    scores[j] = tau;
                    Unsafe.Add(ref dstRef, j) = tau;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tauSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        xBuf[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }

                    long untiedX = 0;
                    long diffCD = 0;
                    for (int i = 0; i < n; i++)
                    {
                        double xi = xBuf[i];
                        double yi = yBuf[i];
                        for (int k = i + 1; k < n; k++)
                        {
                            double dx = xi - xBuf[k];
                            if (Math.Abs(dx) >= 1e-10)
                            {
                                untiedX++;
                                double dy = yi - yBuf[k];
                                if (Math.Abs(dy) >= 1e-10)
                                    diffCD += (dx > 0.0 == dy > 0.0) ? 1 : -1;
                            }
                        }
                    }

                    double tau = untiedX > 0 ? Math.Abs(diffCD / Math.Sqrt((double)untiedX * untiedY)) : 0.0;
                    scores[j] = tau;
                    Unsafe.Add(ref dstRef, j) = (float)tau;
                }
            }

            _tauScores = tauVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yBuf);
            ArrayPool<double>.Shared.Return(xBuf);
            ArrayPool<double>.Shared.Return(scores);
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
            throw new InvalidOperationException("KendallTauSelector has not been fitted.");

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
        throw new NotSupportedException("KendallTauSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KendallTauSelector has not been fitted.");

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
