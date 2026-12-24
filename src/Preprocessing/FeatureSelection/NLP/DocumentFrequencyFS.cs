using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.NLP;

/// <summary>
/// Document Frequency based feature selection for text data.
/// </summary>
/// <remarks>
/// <para>
/// Document Frequency (DF) selection filters terms based on how many documents
/// they appear in. Terms appearing in too few or too many documents are removed,
/// as they are either too rare to be useful or too common to be discriminative.
/// </para>
/// <para><b>For Beginners:</b> Some words appear in almost every document (like "is" or "the")
/// and don't help distinguish documents. Other words appear only once or twice in the
/// entire corpus and might be typos or too specific. DF filtering keeps words that appear
/// in a reasonable number of documents - common enough to be meaningful but not so common
/// that everyone uses them.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Foundations of Statistical Natural Language Processing", "https://nlp.stanford.edu/fsnlp/", Year = 1999, Authors = "Christopher D. Manning, Hinrich Schütze")]
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DocumentFrequencyFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _minDf;
    private readonly int _maxDf;

    private int[]? _documentFrequencies;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int MinDf => _minDf;
    public int MaxDf => _maxDf;
    public int[]? DocumentFrequencies => _documentFrequencies;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DocumentFrequencyFS(
        int nFeaturesToSelect = 10,
        int minDf = 1,
        int maxDf = int.MaxValue,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (minDf < 0)
            throw new ArgumentException("Min document frequency must be non-negative.", nameof(minDf));
        if (maxDf < minDf)
            throw new ArgumentException("Max document frequency cannot be less than min.", nameof(maxDf));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minDf = minDf;
        _maxDf = maxDf;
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

        // Document frequency of each term: the number of documents (rows) where it occurs (value > 0)
        var engine = Engine;
        var occurs = engine.TensorGreaterThan(Tensor<T>.FromMatrix(data), NumOps.Zero);
        var df = engine.ReduceSum(occurs, new[] { 0 }, false);
        _documentFrequencies = df.Cast<int>().AsSpan().ToArray();

        // Filter by document frequency and select the most frequent terms
        var atLeastMin = PreprocessingTensorOps.OneMinus(engine.TensorLessThan(df, NumOps.FromDouble(_minDf)));
        var atMostMax = PreprocessingTensorOps.OneMinus(engine.TensorGreaterThan(df, NumOps.FromDouble(_maxDf)));
        var inRange = engine.TensorMultiply(atLeastMin, atMostMax);

        if (PreprocessingTensorOps.CountNonZero(inRange) == 0 && p > 0)
        {
            // No features pass filter, select features closest to criteria
            _selectedIndices = FeatureSelectionTensorOps.TopKWhere(df, atLeastMin, Math.Min(_nFeaturesToSelect, p));

            if (_selectedIndices.Length == 0)
                _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(df, Math.Min(_nFeaturesToSelect, p));
        }
        else
        {
            _selectedIndices = FeatureSelectionTensorOps.TopKWhere(df, inRange, _nFeaturesToSelect);
        }

        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var df = new int[p];

        if (typeof(T) == typeof(double))
        {
            ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
            for (int i = 0; i < n; i++)
            {
                int rowBase = i * p;
                for (int j = 0; j < p; j++)
                {
                    if (Unsafe.Add(ref xRef, rowBase + j) > 0.0)
                        df[j]++;
                }
            }
        }
        else
        {
            ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
            for (int i = 0; i < n; i++)
            {
                int rowBase = i * p;
                for (int j = 0; j < p; j++)
                {
                    if (Unsafe.Add(ref xRef, rowBase + j) > 0.0f)
                        df[j]++;
                }
            }
        }

        _documentFrequencies = df;

        int[] eligible = ArrayPool<int>.Shared.Rent(p);
        try
        {
            int count = 0;
            for (int j = 0; j < p; j++)
            {
                if (df[j] >= _minDf && df[j] <= _maxDf)
                    eligible[count++] = j;
            }

            if (count == 0)
            {
                for (int j = 0; j < p; j++)
                {
                    if (df[j] >= _minDf)
                        eligible[count++] = j;
                }
            }

            if (count == 0)
            {
                for (int j = 0; j < p; j++)
                    eligible[count++] = j;
            }

            int k = Math.Min(_nFeaturesToSelect, count);
            _selectedIndices = SelectTopKEligibleIndicesSorted(df, eligible, count, k);
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(eligible);
        }
    }

    private static int[] SelectTopKEligibleIndicesSorted(int[] scores, int[] eligible, int count, int k)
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
    private static bool IsBetter(int scoreA, int idxA, int scoreB, int idxB)
        => scoreA > scoreB || (scoreA == scoreB && idxA < idxB);

    private static void SiftDownWorst(int[] heap, int[] scores, int size, int pos)
    {
        int item = heap[pos];
        int itemScore = scores[item];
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
            throw new InvalidOperationException("DocumentFrequencyFS has not been fitted.");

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
        throw new NotSupportedException("DocumentFrequencyFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DocumentFrequencyFS has not been fitted.");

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
