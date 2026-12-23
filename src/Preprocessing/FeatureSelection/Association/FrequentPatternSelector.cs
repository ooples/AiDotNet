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

namespace AiDotNet.Preprocessing.FeatureSelection.Association;

/// <summary>
/// Frequent Pattern-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Mines frequent patterns in feature-target associations and selects
/// features that appear in the most discriminative frequent patterns.
/// </para>
/// <para><b>For Beginners:</b> Frequent patterns are combinations of features
/// that appear together often. This method finds which individual features
/// appear most often in patterns that are predictive of the target class,
/// and selects those features.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FrequentPatternSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minSupport;
    private readonly int _maxPatternSize;

    private Vector<T>? _patternScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? PatternScores => _patternScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FrequentPatternSelector(
        int nFeaturesToSelect = 10,
        double minSupport = 0.1,
        int maxPatternSize = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minSupport = minSupport;
        _maxPatternSize = maxPatternSize;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FrequentPatternSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var positive = engine.Reshape(
            engine.TensorGreaterThan(Tensor<T>.FromVector(target), NumOps.FromDouble(0.5)), new[] { n, 1 });

        // Binarize features using a median split (upper median: the element at n / 2 of the sorted column),
        // keeping only the positive transactions.
        var median = PreprocessingTensorOps.ColumnOrderStatistic(X, n / 2);
        var positiveItems = engine.TensorMultiply(PreprocessingTensorOps.AtLeastRow(X, median), positive);

        // Frequent 1-itemsets. Counted as int (a sum of 0/1 entries in T stops counting at 2048 for Half, 2048 + 1
        // rounding back to 2048) and the support ratio formed in double before one cast: a count or n past 65504
        // is inf in Half, which zeroed the support and dropped every frequent 1-itemset.
        var support1Wide = engine.TensorDivideScalar(
            engine.ReduceSum(positiveItems.Cast<int>(), new[] { 0 }, false).Cast<double>(), (double)n);
        var frequent1Wide = PreprocessingTensorOps.AtLeast(support1Wide, _minSupport);
        var freq1Keys = PreprocessingTensorOps.MaskPositions(frequent1Wide).ToList();

        // Score features based on the frequent itemsets they participate in
        var scores = engine.TensorMultiply(support1Wide, frequent1Wide).Cast<T>();

        // Frequent 2-itemsets and higher (up to maxPatternSize): per size, the summed support counts
        // of the frequent patterns each feature belongs to.
        int maxSize = Math.Min(_maxPatternSize, freq1Keys.Count);
        if (_maxPatternSize >= 2 && maxSize >= 2)
        {
            int sizes = maxSize - 1;
            // long: a feature in C(127, 2) frequent 3-itemsets over 300,000 rows sums 2.4e9 counts, past int
            var countSums = new long[sizes * p];
            var missingItems = PreprocessingTensorOps.Not(positiveItems);
            T zero = NumOps.Zero;
            for (int size = 2; size <= maxSize; size++)
            {
                foreach (var pattern in GetCombinations(freq1Keys, size))
                {
                    // A transaction supports the pattern when none of its items is missing.
                    var columns = new Tensor<int>(pattern.ToArray(), new[] { pattern.Count });
                    var missingPerRow = engine.ReduceSum(engine.TensorIndexSelect(missingItems, columns, 1), new[] { 1 }, false);
                    int patternCount = engine.TensorCountNonzero(engine.TensorEquals(missingPerRow, zero));

                    if ((double)patternCount / n >= _minSupport)
                    {
                        foreach (int j in pattern)
                            countSums[(size - 2) * p + j] += patternCount;
                    }
                }
            }

            // score += count / n / size for every frequent pattern. The ratio is formed from the int counts in
            // double and converted to T in one cast: the summed counts and n * size overflow T types such as Half
            // (max 65504), giving inf / inf = NaN, so they never exist in T.
            var ratios = new double[sizes * p];
            for (int k = 0; k < ratios.Length; k++)
                ratios[k] = (double)countSums[k] / ((double)n * (k / p + 2));
            var sizeScores = new Tensor<double>(ratios, new[] { sizes, p }).Cast<T>();
            scores = engine.TensorAdd(scores, engine.ReduceSum(sizeScores, new[] { 0 }, false));
        }

        _patternScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        if (n <= 0 || p <= 0)
        {
            return false;
        }

        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int words = (n + 63) >> 6;
        byte[] posPool = ArrayPool<byte>.Shared.Rent(n);
        int[] freq1Pool = ArrayPool<int>.Shared.Rent(p);
        double[] score1Pool = ArrayPool<double>.Shared.Rent(p);
        ulong[] bitsPool = ArrayPool<ulong>.Shared.Rent(p * words);
        double[] colBufD = isDouble ? ArrayPool<double>.Shared.Rent(n) : Array.Empty<double>();
        float[] colBufF = isDouble ? Array.Empty<float>() : ArrayPool<float>.Shared.Rent(n);

        try
        {
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    posPool[i] = Unsafe.Add(ref tRef, i) > 0.5 ? (byte)1 : (byte)0;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    posPool[i] = Unsafe.Add(ref tRef, i) > 0.5f ? (byte)1 : (byte)0;
                }
            }

            int freq1Count = 0;
            int medianIdx = n / 2;

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++)
                    {
                        colBufD[i] = Unsafe.Add(ref dRef, i * p + j);
                    }

                    Array.Sort(colBufD, 0, n);
                    double median = colBufD[medianIdx];

                    int bitBase = freq1Count * words;
                    Array.Clear(bitsPool, bitBase, words);
                    int count = 0;
                    for (int i = 0; i < n; i++)
                    {
                        if (posPool[i] != 0 && Unsafe.Add(ref dRef, i * p + j) >= median)
                        {
                            bitsPool[bitBase + (i >> 6)] |= 1UL << (i & 63);
                            count++;
                        }
                    }

                    double support = (double)count / n;
                    if (support >= _minSupport)
                    {
                        score1Pool[j] = support;
                        freq1Pool[freq1Count++] = j;
                    }
                    else
                    {
                        score1Pool[j] = 0.0;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    for (int i = 0; i < n; i++)
                    {
                        colBufF[i] = Unsafe.Add(ref dRef, i * p + j);
                    }

                    Array.Sort(colBufF, 0, n);
                    float median = colBufF[medianIdx];

                    int bitBase = freq1Count * words;
                    Array.Clear(bitsPool, bitBase, words);
                    int count = 0;
                    for (int i = 0; i < n; i++)
                    {
                        if (posPool[i] != 0 && Unsafe.Add(ref dRef, i * p + j) >= median)
                        {
                            bitsPool[bitBase + (i >> 6)] |= 1UL << (i & 63);
                            count++;
                        }
                    }

                    double support = (double)count / n;
                    if (support >= _minSupport)
                    {
                        score1Pool[j] = support;
                        freq1Pool[freq1Count++] = j;
                    }
                    else
                    {
                        score1Pool[j] = 0.0;
                    }
                }
            }

            int maxSize = Math.Min(_maxPatternSize, freq1Count);
            if (_maxPatternSize >= 2 && maxSize >= 2)
            {
                int sizes = maxSize - 1;
                long[] countSums = ArrayPool<long>.Shared.Rent(sizes * p);
                ulong[] workBits = ArrayPool<ulong>.Shared.Rent(maxSize * words);
                int[] curPattern = ArrayPool<int>.Shared.Rent(maxSize);

                try
                {
                    Array.Clear(countSums, 0, sizes * p);

                    if (maxSize == 2)
                    {
                        for (int a = 0; a < freq1Count - 1; a++)
                        {
                            int aBase = a * words;
                            int featA = freq1Pool[a];
                            for (int b = a + 1; b < freq1Count; b++)
                            {
                                int bBase = b * words;
                                int cnt = 0;
                                for (int w = 0; w < words; w++)
                                {
                                    cnt += PopCount64(bitsPool[aBase + w] & bitsPool[bBase + w]);
                                }

                                if ((double)cnt / n >= _minSupport)
                                {
                                    countSums[featA] += cnt;
                                    countSums[freq1Pool[b]] += cnt;
                                }
                            }
                        }
                    }
                    else
                    {
                        // Depth-first combination traversal with Apriori anti-monotonicity pruning:
                        // any superset of an infrequent subset is guaranteed infrequent.
                        for (int a = 0; a < freq1Count - 1; a++)
                        {
                            curPattern[0] = freq1Pool[a];
                            Array.Copy(bitsPool, a * words, workBits, 0, words);
                            AccumulateHigherPatterns(
                                bitsPool, freq1Pool, freq1Count, words, n, p, maxSize,
                                a + 1, 1, curPattern, workBits, countSums);
                        }
                    }

                    if (isDouble)
                    {
                        ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));
                        for (int j = 0; j < p; j++)
                        {
                            double total = score1Pool[j];
                            for (int s = 0; s < sizes; s++)
                            {
                                total += (double)countSums[s * p + j] / ((double)n * (s + 2));
                            }

                            Unsafe.Add(ref sRef, j) = total;
                        }
                    }
                    else
                    {
                        ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));
                        for (int j = 0; j < p; j++)
                        {
                            float total = (float)score1Pool[j];
                            for (int s = 0; s < sizes; s++)
                            {
                                total += (float)((double)countSums[s * p + j] / ((double)n * (s + 2)));
                            }

                            Unsafe.Add(ref sRef, j) = total;
                        }
                    }
                }
                finally
                {
                    ArrayPool<long>.Shared.Return(countSums);
                    ArrayPool<ulong>.Shared.Return(workBits);
                    ArrayPool<int>.Shared.Return(curPattern);
                }
            }
            else
            {
                if (isDouble)
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));
                    for (int j = 0; j < p; j++)
                    {
                        Unsafe.Add(ref sRef, j) = score1Pool[j];
                    }
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));
                    for (int j = 0; j < p; j++)
                    {
                        Unsafe.Add(ref sRef, j) = (float)score1Pool[j];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(posPool);
            ArrayPool<int>.Shared.Return(freq1Pool);
            ArrayPool<double>.Shared.Return(score1Pool);
            ArrayPool<ulong>.Shared.Return(bitsPool);
            if (colBufD.Length > 0) ArrayPool<double>.Shared.Return(colBufD);
            if (colBufF.Length > 0) ArrayPool<float>.Shared.Return(colBufF);
        }

        _patternScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private void AccumulateHigherPatterns(
        ulong[] bitsPool,
        int[] freq1Pool,
        int freq1Count,
        int words,
        int n,
        int p,
        int maxSize,
        int startIdx,
        int depth,
        int[] curPattern,
        ulong[] workBits,
        long[] countSums)
    {
        int prevBase = (depth - 1) * words;
        int curBase = depth * words;
        int nextSize = depth + 1;
        int sizeRowOffset = (nextSize - 2) * p;

        for (int idx = startIdx; idx < freq1Count; idx++)
        {
            int itemBase = idx * words;
            int cnt = 0;
            for (int w = 0; w < words; w++)
            {
                ulong inter = workBits[prevBase + w] & bitsPool[itemBase + w];
                workBits[curBase + w] = inter;
                cnt += PopCount64(inter);
            }

            if ((double)cnt / n < _minSupport)
            {
                continue;
            }

            curPattern[depth] = freq1Pool[idx];
            for (int k = 0; k <= depth; k++)
            {
                countSums[sizeRowOffset + curPattern[k]] += cnt;
            }

            if (nextSize < maxSize && idx + 1 < freq1Count)
            {
                AccumulateHigherPatterns(
                    bitsPool, freq1Pool, freq1Count, words, n, p, maxSize,
                    idx + 1, nextSize, curPattern, workBits, countSums);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int PopCount64(ulong x)
    {
#if NET5_0_OR_GREATER
        return System.Numerics.BitOperations.PopCount(x);
#else
        x -= (x >> 1) & 0x5555555555555555UL;
        x = (x & 0x3333333333333333UL) + ((x >> 2) & 0x3333333333333333UL);
        x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FUL;
        return (int)((x * 0x0101010101010101UL) >> 56);
#endif
    }

    private static int[] SelectTopKDirect(Vector<T> scores, int k)
    {
        int p = scores.Length;
        if (k <= 0 || p == 0)
        {
            return Array.Empty<int>();
        }

        var idx = ArrayPool<int>.Shared.Rent(p);
        var vals = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var span = scores.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }

            Array.Sort(idx, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vals[b].CompareTo(vals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var result = new int[k];
            Array.Copy(idx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(vals);
        }
    }

    private IEnumerable<List<int>> GetCombinations(List<int> items, int size)
    {
        if (size == 0)
        {
            yield return new List<int>();
            yield break;
        }
        if (items.Count < size) yield break;

        for (int i = 0; i <= items.Count - size; i++)
        {
            foreach (var rest in GetCombinations(items.Skip(i + 1).ToList(), size - 1))
            {
                var combo = new List<int> { items[i] };
                combo.AddRange(rest);
                yield return combo;
            }
        }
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
            throw new InvalidOperationException("FrequentPatternSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)srcCols)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("FrequentPatternSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FrequentPatternSelector has not been fitted.");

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
