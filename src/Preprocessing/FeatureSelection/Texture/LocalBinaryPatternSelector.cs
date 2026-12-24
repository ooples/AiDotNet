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

namespace AiDotNet.Preprocessing.FeatureSelection.Texture;

/// <summary>
/// Local Binary Pattern inspired Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their local pattern characteristics computed
/// from neighboring value comparisons.
/// </para>
/// <para><b>For Beginners:</b> This looks at how each value compares to its neighbors,
/// creating a "pattern" at each point. Features with more interesting local patterns
/// often carry more discriminative information.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LocalBinaryPatternSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _neighborhoodSize;

    private Vector<T>? _patternScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NeighborhoodSize => _neighborhoodSize;
    public Vector<T>? PatternScores => _patternScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LocalBinaryPatternSelector(
        int nFeaturesToSelect = 10,
        int neighborhoodSize = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _neighborhoodSize = neighborhoodSize;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        int halfNeighbor = _neighborhoodSize / 2;
        int total = n - 2 * halfNeighbor;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            p > 0 &&
            halfNeighbor >= 0 &&
            halfNeighbor <= 6)
        {
            FitCpuDirect(data, n, p, halfNeighbor, total);
            IsFitted = true;
            return;
        }

        var x = Tensor<T>.FromMatrix(data);
        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (total > 0 && p > 0)
        {
            // Local binary pattern code of every interior row: bit b is set when neighbour k (k != 0) >= centre
            var center = engine.TensorSlice(x, new[] { halfNeighbor, 0 }, new[] { total, p });
            // (Horner from the highest bit, k = +halfNeighbor, down to bit 0, k = -halfNeighbor)
            var codes = PreprocessingTensorOps.Filled(new[] { total, p }, NumOps.Zero);
            T two = NumOps.FromDouble(2);
            int bit = 0;
            for (int k = halfNeighbor; k >= -halfNeighbor; k--)
            {
                if (k == 0) continue;
                var neighbor = engine.TensorSlice(x, new[] { halfNeighbor + k, 0 }, new[] { total, p });
                var isSet = PreprocessingTensorOps.Not(engine.TensorLessThan(neighbor, center));
                codes = engine.TensorAdd(engine.TensorMultiplyScalar(codes, two), isSet);
                bit++;
            }

            // Pattern counts per column: offset each column's codes into its own range, then count equal keys
            var columnOffset = engine.TensorMultiplyScalar(
                engine.Reshape(engine.TensorArange<T>(0, p, 1), new[] { 1, p }), NumOps.FromDouble(Math.Pow(2, bit)));
            var keys = engine.Reshape(engine.TensorAdd(codes, columnOffset), new[] { total * p });
            var sortedKeys = engine.TensorSort(keys, 0, false).Values;
            var counts = engine.TensorSubtract(
                engine.TensorSearchSorted(sortedKeys, keys, true),
                engine.TensorSearchSorted(sortedKeys, keys, false)).Cast<T>();

            // Entropy (bits) of the pattern distribution: -sum over rows of (1/total) * log2(count / total)
            var probability = engine.TensorDivideScalar(engine.Reshape(counts, new[] { total, p }), NumOps.FromDouble(total));
            scores = engine.TensorNegate(engine.TensorDivideScalar(
                engine.ReduceSum(engine.TensorLog2(probability), new[] { 0 }, false), NumOps.FromDouble(total)));
        }

        _patternScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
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
            throw new InvalidOperationException("LocalBinaryPatternSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, int n, int p, int halfNeighbor, int total)
    {
        var scores = ArrayPool<double>.Shared.Rent(p);
        int numPatterns = 1 << (2 * halfNeighbor);
        var colVals = total > 0 ? ArrayPool<double>.Shared.Rent(n) : null;
        var counts = total > 0 ? ArrayPool<int>.Shared.Rent(numPatterns) : null;

        try
        {
            Array.Clear(scores, 0, p);
            if (total > 0 && colVals is not null && counts is not null)
            {
                var dataSpan = data.AsSpan();
                double invTotal = 1.0 / total;
                double invLn2 = 1.0 / Math.Log(2.0);

                for (int j = 0; j < p; j++)
                {
                    if (typeof(T) == typeof(double))
                    {
                        ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                            colVals[i] = Unsafe.Add(ref xRef, i * p + j);
                    }
                    else
                    {
                        ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                            colVals[i] = Unsafe.Add(ref xRef, i * p + j);
                    }

                    Array.Clear(counts, 0, numPatterns);
                    for (int r = 0; r < total; r++)
                    {
                        int centerIdx = r + halfNeighbor;
                        double centerVal = colVals[centerIdx];
                        int code = 0;
                        for (int k = halfNeighbor; k >= -halfNeighbor; k--)
                        {
                            if (k == 0) continue;
                            code = (code << 1) | (colVals[centerIdx + k] >= centerVal ? 1 : 0);
                        }
                        counts[code]++;
                    }

                    double entropy = 0.0;
                    for (int pat = 0; pat < numPatterns; pat++)
                    {
                        int c = counts[pat];
                        if (c > 0)
                        {
                            double prob = c * invTotal;
                            entropy -= prob * (Math.Log(prob) * invLn2);
                        }
                    }
                    scores[j] = entropy;
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref outRef, j) = scores[j];
            }
            else
            {
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    float s = (float)scores[j];
                    scores[j] = s;
                    Unsafe.Add(ref outRef, j) = s;
                }
            }

            _patternScores = scoreVec;
            _selectedIndices = TopKIndicesSortedDirect(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
            if (colVals is not null)
                ArrayPool<double>.Shared.Return(colVals);
            if (counts is not null)
                ArrayPool<int>.Shared.Return(counts);
        }
    }

    private static int[] TopKIndicesSortedDirect(double[] scores, int p, int k)
    {
        if (k <= 0 || p <= 0)
            return Array.Empty<int>();
        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heapVal = ArrayPool<double>.Shared.Rent(k);
        var heapIdx = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int i = 0; i < k; i++)
            {
                double v = scores[i];
                int pos = i;
                while (pos > 0)
                {
                    int parent = (pos - 1) >> 1;
                    double pv = heapVal[parent];
                    int pi = heapIdx[parent];
                    if (pv < v || (pv == v && pi > i))
                        break;
                    heapVal[pos] = pv;
                    heapIdx[pos] = pi;
                    pos = parent;
                }
                heapVal[pos] = v;
                heapIdx[pos] = i;
            }

            for (int i = k; i < p; i++)
            {
                double v = scores[i];
                double rootV = heapVal[0];
                int rootI = heapIdx[0];
                if (v > rootV || (v == rootV && i < rootI))
                {
                    int pos = 0;
                    while (true)
                    {
                        int left = (pos << 1) + 1;
                        if (left >= k)
                            break;
                        int smallest = left;
                        int right = left + 1;
                        if (right < k && (heapVal[right] < heapVal[left] || (heapVal[right] == heapVal[left] && heapIdx[right] > heapIdx[left])))
                            smallest = right;
                        double sv = heapVal[smallest];
                        int si = heapIdx[smallest];
                        if (v < sv || (v == sv && i > si))
                            break;
                        heapVal[pos] = sv;
                        heapIdx[pos] = si;
                        pos = smallest;
                    }
                    heapVal[pos] = v;
                    heapIdx[pos] = i;
                }
            }

            var result = new int[k];
            Array.Copy(heapIdx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heapVal);
            ArrayPool<int>.Shared.Return(heapIdx);
        }
    }

    private static Matrix<T> SelectColumnsDirect(Matrix<T> data, int[] columns)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = columns.Length;
        var result = new Matrix<T>(rows, dstCols);
        if (rows == 0 || dstCols == 0)
            return result;

        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();
        for (int i = 0; i < rows; i++)
        {
            int srcRow = i * srcCols;
            int dstRow = i * dstCols;
            for (int j = 0; j < dstCols; j++)
                dstSpan[dstRow + j] = srcSpan[srcRow + columns[j]];
        }
        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("LocalBinaryPatternSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LocalBinaryPatternSelector has not been fitted.");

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
