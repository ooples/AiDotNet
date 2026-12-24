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

namespace AiDotNet.Preprocessing.FeatureSelection.Similarity;

/// <summary>
/// Jaccard Similarity based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their Jaccard similarity with the target after
/// binarization, measuring the intersection over union of positive values.
/// </para>
/// <para><b>For Beginners:</b> Jaccard similarity measures overlap between sets.
/// After converting features to binary (above/below threshold), it compares
/// which points are "high" in both feature and target simultaneously.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class JaccardSimilaritySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _jaccardScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? JaccardScores => _jaccardScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public JaccardSimilaritySelector(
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
            "JaccardSimilaritySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        Tensor<T> scores;
        if (n == 0)
        {
            scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        }
        else
        {
            // Binarize the target and every column at their medians (value >= median)
            var x = Tensor<T>.FromMatrix(data);
            var y = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });
            var yBinary = engine.TensorBroadcastTo(
                engine.TensorGreaterEqual(y, engine.TensorBroadcastTo(SelectorTensorOps.ColumnMedian(y, keepDims: true), new[] { n, 1 })),
                new[] { n, p });
            var xBinary = engine.TensorGreaterEqual(x, engine.TensorBroadcastTo(SelectorTensorOps.ColumnMedian(x, keepDims: true), new[] { n, p }));

            // Jaccard similarity |A and B| / |A or B|, 0 for an empty union
            var both = engine.TensorMultiply(xBinary, yBinary);
            var intersection = engine.ReduceSum(both, new[] { 0 }, false);
            var union = engine.ReduceSum(engine.TensorSubtract(engine.TensorAdd(xBinary, yBinary), both), new[] { 0 }, false);
            scores = SelectorTensorOps.ZeroUnless(engine.TensorGreaterThan(union, NumOps.Zero), engine.TensorDivide(intersection, union));
        }

        _jaccardScores = scores.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        bool[] yBin = ArrayPool<bool>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double medPos = 0.5 * (n - 1);
            int medLo = (int)medPos;
            int medHi = medLo + 1 < n ? medLo + 1 : medLo;
            double medFrac = medPos - medLo;

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    colBuf[i] = Unsafe.Add(ref yRef, i);
                Array.Sort(colBuf, 0, n);
                double yMed = (1.0 - medFrac) * colBuf[medLo] + medFrac * colBuf[medHi];
                for (int i = 0; i < n; i++)
                    yBin[i] = Unsafe.Add(ref yRef, i) >= yMed;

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
                    Array.Sort(colBuf, 0, n);
                    double xMed = (1.0 - medFrac) * colBuf[medLo] + medFrac * colBuf[medHi];

                    int inter = 0;
                    int uni = 0;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        bool xb = Unsafe.Add(ref xRef, idx) >= xMed;
                        bool yb = yBin[i];
                        if (xb && yb) inter++;
                        if (xb || yb) uni++;
                        idx += p;
                    }

                    double s = uni > 0 ? (double)inter / uni : 0.0;
                    scores[j] = s;
                    Unsafe.Add(ref dstRef, j) = s;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    colBuf[i] = Unsafe.Add(ref yRef, i);
                Array.Sort(colBuf, 0, n);
                float yMed = (float)(colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]));
                for (int i = 0; i < n; i++)
                    yBin[i] = Unsafe.Add(ref yRef, i) >= yMed;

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
                    Array.Sort(colBuf, 0, n);
                    float xMed = (float)(colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]));

                    int inter = 0;
                    int uni = 0;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        bool xb = Unsafe.Add(ref xRef, idx) >= xMed;
                        bool yb = yBin[i];
                        if (xb && yb) inter++;
                        if (xb || yb) uni++;
                        idx += p;
                    }

                    double s = uni > 0 ? (double)inter / uni : 0.0;
                    float sf = (float)s;
                    scores[j] = sf;
                    Unsafe.Add(ref dstRef, j) = sf;
                }
            }

            _jaccardScores = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<bool>.Shared.Return(yBin);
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
            throw new InvalidOperationException("JaccardSimilaritySelector has not been fitted.");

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
        throw new NotSupportedException("JaccardSimilaritySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("JaccardSimilaritySelector has not been fitted.");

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
