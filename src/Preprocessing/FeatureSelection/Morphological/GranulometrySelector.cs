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
/// Granulometry based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on granulometric analysis, measuring how features respond
/// to morphological openings of increasing size.
/// </para>
/// <para><b>For Beginners:</b> Granulometry measures the size distribution of structures
/// in data by applying progressively larger opening operations. Features with interesting
/// size distributions (neither too smooth nor too noisy) are selected.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GranulometrySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _maxWindowSize;

    private Vector<T>? _granulometryScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int MaxWindowSize => _maxWindowSize;
    public Vector<T>? GranulometryScores => _granulometryScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GranulometrySelector(
        int nFeaturesToSelect = 10,
        int maxWindowSize = 5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _maxWindowSize = maxWindowSize;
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

        // Columns as rows ([p, n]) so the structuring elements slide along the samples
        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);
        var columns = engine.TensorTranspose(x);

        // Normalize each column to [0, 1] (columns whose range is not above 1e-10 stay as they are)
        var min = engine.Reshape(PreprocessingTensorOps.ColumnMin(x), new[] { p, 1 });
        var max = engine.Reshape(PreprocessingTensorOps.ColumnMax(x), new[] { p, 1 });
        var range = engine.TensorSubtract(max, min);
        var varying = engine.TensorBroadcastTo(engine.TensorGreaterThan(range, NumOps.FromDouble(1e-10)), new[] { p, n });
        var safeRange = engine.TensorWhere(
            engine.TensorGreaterThan(range, NumOps.FromDouble(1e-10)), range, PreprocessingTensorOps.Filled(new[] { p, 1 }, NumOps.One));
        var normalized = engine.TensorWhere(varying, engine.TensorDivide(engine.TensorSubtract(columns, min), safeRange), columns);

        // Pattern spectrum: the mass each opening (erosion then dilation) of growing size removes
        var spectrum = new List<Tensor<T>>();
        var previousSum = engine.ReduceSum(normalized, new[] { 1 }, false);
        for (int ws = 1; ws <= _maxWindowSize; ws++)
        {
            int halfWindow = ws / 2;
            var opened = FeatureSelectionTensorOps.SlidingMax(FeatureSelectionTensorOps.SlidingMin(normalized, halfWindow), halfWindow);
            var currentSum = engine.ReduceSum(opened, new[] { 1 }, false);
            spectrum.Add(engine.TensorSubtract(previousSum, currentSum));
            previousSum = currentSum;
        }

        // Score: entropy (bits) of the pattern spectrum; a diverse size distribution is interesting
        var scores = new Tensor<T>(new[] { p });
        if (spectrum.Count > 0)
        {
            var patternSpectrum = engine.TensorStack(spectrum.ToArray(), 1); // [p, sizes]
            var total = engine.ReduceSum(patternSpectrum, new[] { 1 }, true);
            var hasMass = engine.TensorGreaterThan(total, NumOps.FromDouble(1e-10));
            var safeTotal = engine.TensorWhere(hasMass, total, PreprocessingTensorOps.Filled(new[] { p, 1 }, NumOps.One));
            var prob = engine.TensorDivide(patternSpectrum, safeTotal);
            var counted = engine.TensorGreaterThan(prob, NumOps.FromDouble(1e-10));
            var safeProb = engine.TensorWhere(counted, prob, PreprocessingTensorOps.Filled(prob.Shape.ToArray(), NumOps.One));
            var terms = engine.TensorWhere(
                counted,
                engine.TensorDivideScalar(engine.TensorMultiply(prob, engine.TensorLog(safeProb)), NumOps.FromDouble(-Math.Log(2))),
                new Tensor<T>(prob.Shape.ToArray()));
            var entropy = engine.ReduceSum(terms, new[] { 1 }, false);
            scores = engine.TensorWhere(engine.Reshape(hasMass, new[] { p }), entropy, scores);
        }

        _granulometryScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        var dataSpan = data.AsSpan();
        int maxWs = _maxWindowSize;

        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] minBuf = ArrayPool<double>.Shared.Rent(n);
        double[] openBuf = ArrayPool<double>.Shared.Rent(n);
        int[] deque = ArrayPool<int>.Shared.Rent(n);
        double[] spectrum = maxWs > 0 ? ArrayPool<double>.Shared.Rent(maxWs) : Array.Empty<double>();
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double invLog2 = 1.0 / Math.Log(2.0);
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    double first = Unsafe.Add(ref xRef, idx);
                    colBuf[0] = first;
                    double minV = first;
                    double maxV = first;
                    idx += p;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colBuf[i] = v;
                        if (v < minV) minV = v;
                        if (v > maxV) maxV = v;
                        idx += p;
                    }

                    double sc = ComputeGranulometryEntropy(colBuf, minBuf, openBuf, deque, spectrum, n, maxWs, minV, maxV, invLog2);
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
                    double first = Unsafe.Add(ref xRef, idx);
                    colBuf[0] = first;
                    double minV = first;
                    double maxV = first;
                    idx += p;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colBuf[i] = v;
                        if (v < minV) minV = v;
                        if (v > maxV) maxV = v;
                        idx += p;
                    }

                    double sc = ComputeGranulometryEntropy(colBuf, minBuf, openBuf, deque, spectrum, n, maxWs, minV, maxV, invLog2);
                    float storedScore = (float)sc;
                    scores[j] = storedScore;
                    Unsafe.Add(ref dstRef, j) = storedScore;
                }
            }

            _granulometryScores = scoreVec;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = SelectTopKIndicesSorted(scores, p, numToSelect);
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(minBuf);
            ArrayPool<double>.Shared.Return(openBuf);
            ArrayPool<int>.Shared.Return(deque);
            if (maxWs > 0) ArrayPool<double>.Shared.Return(spectrum);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static double ComputeGranulometryEntropy(
        double[] colBuf, double[] minBuf, double[] openBuf, int[] deque, double[] spectrum,
        int n, int maxWs, double minV, double maxV, double invLog2)
    {
        if (maxWs <= 0)
            return 0.0;

        double range = maxV - minV;
        double prevSum = 0.0;
        if (range > 1e-10)
        {
            double invRange = 1.0 / range;
            for (int i = 0; i < n; i++)
            {
                double nv = (colBuf[i] - minV) * invRange;
                colBuf[i] = nv;
                prevSum += nv;
            }
        }
        else
        {
            for (int i = 0; i < n; i++)
                prevSum += colBuf[i];
        }

        double total = 0.0;
        for (int ws = 1; ws <= maxWs; ws++)
        {
            int hw = ws / 2;
            double curSum;
            if (hw == 0)
            {
                curSum = prevSum;
            }
            else
            {
                SlidingMin(colBuf, minBuf, deque, n, hw);
                SlidingMax(minBuf, openBuf, deque, n, hw);
                curSum = 0.0;
                for (int i = 0; i < n; i++)
                    curSum += openBuf[i];
            }

            double diff = prevSum - curSum;
            spectrum[ws - 1] = diff;
            total += diff;
            prevSum = curSum;
        }

        if (total <= 1e-10)
            return 0.0;

        double invTotal = 1.0 / total;
        double entropy = 0.0;
        for (int i = 0; i < maxWs; i++)
        {
            double prob = spectrum[i] * invTotal;
            if (prob > 1e-10)
                entropy -= prob * Math.Log(prob) * invLog2;
        }
        return entropy;
    }

    private static void SlidingMax(double[] src, double[] dst, int[] deque, int n, int halfWindow)
    {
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
            throw new InvalidOperationException("GranulometrySelector has not been fitted.");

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
        throw new NotSupportedException("GranulometrySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GranulometrySelector has not been fitted.");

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
