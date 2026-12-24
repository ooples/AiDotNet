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

namespace AiDotNet.Preprocessing.FeatureSelection.Morphological;

/// <summary>
/// Erosion/Dilation based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on morphological properties, measuring how feature values
/// respond to erosion and dilation operations (local minimum/maximum filtering).
/// </para>
/// <para><b>For Beginners:</b> Morphological operations like erosion (shrinking)
/// and dilation (expanding) reveal structural properties of data. Features that
/// change significantly under these operations may capture important local patterns.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ErosionDilationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _windowSize;

    private Vector<T>? _morphologicalScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int WindowSize => _windowSize;
    public Vector<T>? MorphologicalScores => _morphologicalScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ErosionDilationSelector(
        int nFeaturesToSelect = 10,
        int windowSize = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _windowSize = windowSize;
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

        int halfWindow = _windowSize / 2;

        // Columns as rows ([p, n]) so the windows slide along the samples
        var engine = Engine;
        var columns = engine.TensorTranspose(Tensor<T>.FromMatrix(data));

        // Morphological gradient (dilation - erosion): features with larger gradients have more local variation
        var dilated = FeatureSelectionTensorOps.SlidingMax(columns, halfWindow);
        var eroded = FeatureSelectionTensorOps.SlidingMin(columns, halfWindow);
        var scores = engine.ReduceMean(engine.TensorSubtract(dilated, eroded), new[] { 1 }, false);
        _morphologicalScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        var dataSpan = data.AsSpan();
        int halfWindow = _windowSize / 2;

        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] maxBuf = ArrayPool<double>.Shared.Rent(n);
        double[] minBuf = ArrayPool<double>.Shared.Rent(n);
        int[] deque = ArrayPool<int>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }

                    SlidingMax(colBuf, maxBuf, deque, n, halfWindow);
                    SlidingMin(colBuf, minBuf, deque, n, halfWindow);

                    double sumDiff = 0.0;
                    for (int i = 0; i < n; i++)
                        sumDiff += maxBuf[i] - minBuf[i];

                    double sc = sumDiff * invN;
                    scores[j] = sc;
                    Unsafe.Add(ref dstRef, j) = sc;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }

                    SlidingMax(colBuf, maxBuf, deque, n, halfWindow);
                    SlidingMin(colBuf, minBuf, deque, n, halfWindow);

                    double sumDiff = 0.0;
                    for (int i = 0; i < n; i++)
                        sumDiff += maxBuf[i] - minBuf[i];

                    double sc = sumDiff * invN;
                    float storedScore = (float)sc;
                    scores[j] = storedScore;
                    Unsafe.Add(ref dstRef, j) = storedScore;
                }
            }

            _morphologicalScores = scoreVec;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = SelectTopKIndicesSorted(scores, p, numToSelect);
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(maxBuf);
            ArrayPool<double>.Shared.Return(minBuf);
            ArrayPool<int>.Shared.Return(deque);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static void SlidingMax(double[] src, double[] dst, int[] deque, int n, int halfWindow)
    {
        if (halfWindow <= 0)
        {
            Array.Copy(src, 0, dst, 0, n);
            return;
        }

        int head = 0;
        int tail = 0;
        int initEnd = Math.Min(n - 1, halfWindow);
        for (int r = 0; r <= initEnd; r++)
        {
            double vr = src[r];
            while (tail > head && src[deque[tail - 1]] <= vr)
                tail--;
            deque[tail++] = r;
        }

        for (int i = 0; i < n; i++)
        {
            int left = i - halfWindow;
            if (deque[head] < left)
                head++;
            dst[i] = src[deque[head]];

            int nextR = i + halfWindow + 1;
            if (nextR < n)
            {
                double vr = src[nextR];
                while (tail > head && src[deque[tail - 1]] <= vr)
                    tail--;
                deque[tail++] = nextR;
            }
        }
    }

    private static void SlidingMin(double[] src, double[] dst, int[] deque, int n, int halfWindow)
    {
        if (halfWindow <= 0)
        {
            Array.Copy(src, 0, dst, 0, n);
            return;
        }

        int head = 0;
        int tail = 0;
        int initEnd = Math.Min(n - 1, halfWindow);
        for (int r = 0; r <= initEnd; r++)
        {
            double vr = src[r];
            while (tail > head && src[deque[tail - 1]] >= vr)
                tail--;
            deque[tail++] = r;
        }

        for (int i = 0; i < n; i++)
        {
            int left = i - halfWindow;
            if (deque[head] < left)
                head++;
            dst[i] = src[deque[head]];

            int nextR = i + halfWindow + 1;
            if (nextR < n)
            {
                double vr = src[nextR];
                while (tail > head && src[deque[tail - 1]] >= vr)
                    tail--;
                deque[tail++] = nextR;
            }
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

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        Fit(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ErosionDilationSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            for (int k = 0; k < dstCols; k++)
            {
                if ((uint)_selectedIndices[k] >= (uint)srcCols)
                    throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[k]} is out of range [0, {srcCols}).");
            }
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
        throw new NotSupportedException("ErosionDilationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ErosionDilationSelector has not been fitted.");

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
