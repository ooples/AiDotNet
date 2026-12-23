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

namespace AiDotNet.Preprocessing.FeatureSelection.Entropy;

/// <summary>
/// Permutation Entropy based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on permutation entropy, which measures the complexity
/// of time series or sequential data based on ordinal patterns.
/// </para>
/// <para><b>For Beginners:</b> Permutation entropy looks at the order of values
/// in small windows. It counts how many different orderings appear and how often.
/// High permutation entropy means complex, unpredictable sequences; low entropy
/// means regular, predictable patterns like trends.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PermutationEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _embeddingDimension;
    private readonly int _delay;

    private Vector<T>? _entropyValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int EmbeddingDimension => _embeddingDimension;
    public int Delay => _delay;
    public Vector<T>? EntropyValues => _entropyValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public PermutationEntropySelector(
        int nFeaturesToSelect = 10,
        int embeddingDimension = 3,
        int delay = 1,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (embeddingDimension < 2)
            throw new ArgumentException("Embedding dimension must be at least 2.", nameof(embeddingDimension));
        if (delay < 1)
            throw new ArgumentException("Delay must be at least 1.", nameof(delay));

        _nFeaturesToSelect = nFeaturesToSelect;
        _embeddingDimension = embeddingDimension;
        _delay = delay;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        int minLength = (_embeddingDimension - 1) * _delay + 1;
        if (n < minLength)
            throw new ArgumentException($"Need at least {minLength} samples for embedding dimension {_embeddingDimension} and delay {_delay}.");

        if (p > 0 && _embeddingDimension <= 7 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        int m = _embeddingDimension;

        // Maximum entropy for m! possible permutations
        int factorial = 1;
        for (int i = 2; i <= m; i++)
            factorial *= i;
        double maxEntropy = Math.Log(factorial) / Math.Log(2);

        // Pattern of a window = the stable rank of every position (equal values rank by position), which
        // identifies its stable argsort permutation one to one
        int totalPatterns = n - (m - 1) * _delay;
        var pairShape = new[] { totalPatterns, m, m };
        var earlier = engine.TensorBroadcastTo(engine.Reshape(engine.TensorTranspose(
            engine.TensorTriu(PreprocessingTensorOps.Filled(new[] { m, m }, NumOps.One), 1)), new[] { 1, m, m }), pairShape);

        var entropyValues = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
        {
            // Extract embedded vectors [patterns, m]: position d of window i is col[i + d * delay]
            var col = PreprocessingTensorOps.ColumnVector(X, j);
            var lags = new Tensor<T>[m];
            for (int d = 0; d < m; d++)
                lags[d] = engine.Reshape(engine.TensorSlice(col, new[] { d * _delay }, new[] { totalPatterns }), new[] { totalPatterns, 1 });
            var embedded = engine.TensorConcatenate(lags, 1);

            // rank_d = #{e : v_e < v_d} + #{e < d : v_e == v_d}
            var self = engine.TensorBroadcastTo(engine.Reshape(embedded, new[] { totalPatterns, m, 1 }), pairShape);
            var other = engine.TensorBroadcastTo(engine.Reshape(embedded, new[] { totalPatterns, 1, m }), pairShape);
            var ranks = engine.ReduceSum(engine.TensorAdd(engine.TensorLessThan(other, self),
                engine.TensorMultiply(engine.TensorEquals(other, self), earlier)), new[] { 2 }, false);

            // Count permutation patterns (ids in order of first appearance)
            var rankValues = ranks.Cast<int>().AsSpan().ToArray();
            var patternIds = new Dictionary<long, int>();
            var windowPattern = new int[totalPatterns];
            for (int i = 0; i < totalPatterns; i++)
            {
                long code = 0;
                for (int d = 0; d < m; d++)
                    code = code * m + rankValues[i * m + d];
                if (!patternIds.TryGetValue(code, out int id))
                {
                    id = patternIds.Count;
                    patternIds[code] = id;
                }

                windowPattern[i] = id;
            }

            // Counted in int (a Half sum of the 0/1 one-hot stops at 2048)
            var patternCounts = engine.Reshape(PreprocessingTensorOps.CategoryCounts<double>(
                new Tensor<int>(windowPattern, new[] { totalPatterns }), patternIds.Count), new[] { 1, patternIds.Count });

            // Compute entropy (bits) normalized by maximum entropy
            entropyValues[j] = maxEntropy > 0
                ? engine.TensorDivideScalar(FeatureScoringTensorOps.EntropyBits(patternCounts, totalPatterns), maxEntropy).Cast<T>()
                : new Tensor<T>(new[] { 1 });
        }

        var entropies = p == 0 ? new Tensor<T>(new[] { 0 }) : engine.TensorConcatenate(entropyValues, 0);
        _entropyValues = entropies.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(entropies, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        int m = _embeddingDimension;
        int delay = _delay;
        int totalPatterns = n - (m - 1) * delay;

        int factorial = 1;
        for (int i = 2; i <= m; i++)
            factorial *= i;
        double maxEntropy = Math.Log(factorial) / Math.Log(2.0);
        double invTotal = 1.0 / totalPatterns;
        double invLn2 = 1.0 / Math.Log(2.0);

        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        double[] col = ArrayPool<double>.Shared.Rent(n);
        int[] patCounts = ArrayPool<int>.Shared.Rent(factorial);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            for (int j = 0; j < p; j++)
            {
                if (maxEntropy <= 0.0)
                {
                    scores[j] = 0.0;
                    continue;
                }

                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                        col[i] = Unsafe.Add(ref dData, i * p + j);
                }
                else
                {
                    for (int i = 0; i < n; i++)
                        col[i] = Unsafe.Add(ref fData, i * p + j);
                }

                Array.Clear(patCounts, 0, factorial);

                if (m == 3)
                {
                    int d1 = delay;
                    int d2 = delay * 2;
                    for (int i = 0; i < totalPatterns; i++)
                    {
                        double v0 = col[i];
                        double v1 = col[i + d1];
                        double v2 = col[i + d2];
                        int c0 = (v1 < v0 ? 1 : 0) + (v2 < v0 ? 1 : 0);
                        int c1 = (v2 < v1 ? 1 : 0);
                        patCounts[c0 * 2 + c1]++;
                    }
                }
                else
                {
                    for (int i = 0; i < totalPatterns; i++)
                    {
                        int lehmer = 0;
                        for (int d = 0; d < m - 1; d++)
                        {
                            double vd = col[i + d * delay];
                            int smaller = 0;
                            for (int e = d + 1; e < m; e++)
                            {
                                if (col[i + e * delay] < vd)
                                    smaller++;
                            }
                            lehmer = lehmer * (m - d) + smaller;
                        }
                        patCounts[lehmer]++;
                    }
                }

                double entropy = 0.0;
                for (int k = 0; k < factorial; k++)
                {
                    int cnt = patCounts[k];
                    if (cnt > 0)
                    {
                        double prob = cnt * invTotal;
                        entropy -= prob * Math.Log(prob) * invLn2;
                    }
                }
                scores[j] = entropy / maxEntropy;
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = scores[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)scores[j];
            }
            _entropyValues = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = isDouble
                        ? scores[bIdx].CompareTo(scores[aIdx])
                        : ((float)scores[bIdx]).CompareTo((float)scores[aIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                }));
                var selected = new int[numToSelect];
                Array.Copy(order, 0, selected, 0, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(order);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(col);
            ArrayPool<int>.Shared.Return(patCounts);
            ArrayPool<double>.Shared.Return(scores);
        }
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
            throw new InvalidOperationException("PermutationEntropySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("PermutationEntropySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PermutationEntropySelector has not been fitted.");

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
