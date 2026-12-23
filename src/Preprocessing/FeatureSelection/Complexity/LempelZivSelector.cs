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

namespace AiDotNet.Preprocessing.FeatureSelection.Complexity;

/// <summary>
/// Lempel-Ziv Complexity based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their Lempel-Ziv complexity, which measures
/// the number of distinct patterns in a discretized sequence.
/// </para>
/// <para><b>For Beginners:</b> Lempel-Ziv complexity counts how many unique
/// patterns appear when reading a sequence. It's related to compression -
/// sequences that compress well have low complexity (predictable patterns),
/// while complex sequences have many unique patterns and don't compress well.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LempelZivSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _complexityValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? ComplexityValues => _complexityValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LempelZivSelector(
        int nFeaturesToSelect = 10,
        int nBins = 2,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, n, p))
        {
            IsFitted = true;
            return;
        }

        // Normalized complexity bound: n / log_k(n) where k = alphabet size
        double normFactor = n / (Math.Log(n) / Math.Log(_nBins));

        var columnSymbols = Symbols(Tensor<T>.FromMatrix(data), _nBins);

        // Compute Lempel-Ziv complexity of each column's integer symbol sequence
        var complexity = new int[p];
        for (int j = 0; j < p; j++)
        {
            var sequence = new int[n];
            Array.Copy(columnSymbols, j * n, sequence, 0, n);
            complexity[j] = ComputeLZComplexity(sequence);
        }

        var complexityValues = NormalizeComplexity(complexity, normFactor);
        _complexityValues = complexityValues.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(complexityValues, numToSelect);

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, int n, int p)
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

        double normFactor = n / (Math.Log(n) / Math.Log(_nBins));
        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();

        if (normFactor <= 0.0 || double.IsNaN(normFactor) || double.IsInfinity(normFactor))
        {
            scoresArr.Clear();
            _complexityValues = scoresVec;
            _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
            return true;
        }

        int bins = _nBins;
        bool useFlatTrie = bins <= 16 && (long)(n + 2) * bins <= 262144;
        int[] seqPool = ArrayPool<int>.Shared.Rent(n);
        int[]? triePool = useFlatTrie ? ArrayPool<int>.Shared.Rent((n + 2) * bins) : null;
        Dictionary<long, int>? dictTrie = useFlatTrie ? null : new Dictionary<long, int>(n);
        var dataSpan = data.AsSpan();
        double invNorm = 1.0 / normFactor;

        try
        {
            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));
                double scale = bins - 1;

                for (int j = 0; j < p; j++)
                {
                    double minVal = Unsafe.Add(ref dRef, j);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }

                    double range = maxVal - minVal;
                    if (range < 1e-10)
                    {
                        Array.Clear(seqPool, 0, n);
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dRef, i * p + j);
                            int sym = (int)Math.Truncate(((v - minVal) / range) * scale);
                            if (sym < 0) sym = 0;
                            else if (sym >= bins) sym = bins - 1;
                            seqPool[i] = sym;
                        }
                    }

                    int lz = triePool is not null
                        ? ComputeLZComplexityFlatTrie(seqPool, n, bins, triePool)
                        : ComputeLZComplexityDictTrie(seqPool, n, dictTrie);
                    Unsafe.Add(ref sRef, j) = lz * invNorm;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));
                float scale = bins - 1;

                for (int j = 0; j < p; j++)
                {
                    float minVal = Unsafe.Add(ref dRef, j);
                    float maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        float v = Unsafe.Add(ref dRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }

                    float range = maxVal - minVal;
                    if (range < 1e-10f)
                    {
                        Array.Clear(seqPool, 0, n);
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                        {
                            float v = Unsafe.Add(ref dRef, i * p + j);
                            int sym = (int)Math.Truncate(((v - minVal) / range) * scale);
                            if (sym < 0) sym = 0;
                            else if (sym >= bins) sym = bins - 1;
                            seqPool[i] = sym;
                        }
                    }

                    int lz = triePool is not null
                        ? ComputeLZComplexityFlatTrie(seqPool, n, bins, triePool)
                        : ComputeLZComplexityDictTrie(seqPool, n, dictTrie);
                    Unsafe.Add(ref sRef, j) = (float)(lz * invNorm);
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(seqPool);
            if (triePool is not null)
            {
                ArrayPool<int>.Shared.Return(triePool);
            }
        }

        _complexityValues = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static int ComputeLZComplexityFlatTrie(int[] seq, int n, int bins, int[] trie)
    {
        if (n == 0) return 0;
        if (n == 1) return 1;

        Array.Clear(trie, 0, bins);
        int nodeCount = 0;
        int complexity = 0;
        int i = 0;

        while (i < n)
        {
            int node = 0;
            int length = 1;
            while (i + length <= n)
            {
                int sym = seq[i + length - 1];
                int slot = node * bins + sym;
                int child = trie[slot];
                if (child == 0)
                {
                    int newNode = ++nodeCount;
                    Array.Clear(trie, newNode * bins, bins);
                    trie[slot] = newNode;
                    break;
                }

                if (i + length == n)
                {
                    break;
                }

                node = child;
                length++;
            }

            complexity++;
            i += length;
        }

        return complexity;
    }

    private static int ComputeLZComplexityDictTrie(int[] seq, int n, Dictionary<long, int>? trie)
    {
        if (n == 0) return 0;
        if (n == 1) return 1;
        if (trie is null) return 0;

        trie.Clear();
        int nodeCount = 0;
        int complexity = 0;
        int i = 0;

        while (i < n)
        {
            int node = 0;
            int length = 1;
            while (i + length <= n)
            {
                long key = ((long)node << 32) | (uint)seq[i + length - 1];
                if (!trie.TryGetValue(key, out int child))
                {
                    trie.Add(key, ++nodeCount);
                    break;
                }

                if (i + length == n)
                {
                    break;
                }

                node = child;
                length++;
            }

            complexity++;
            i += length;
        }

        return complexity;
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

    /// <summary>
    /// Discretizes every column to integer symbols, column-major: trunc((x - min) / range * (nBins - 1)),
    /// capped at nBins - 1; a (near-)constant column is all symbol 0. Half widens to double first, since its
    /// range and numerators overflow at 65504 for representable inputs.
    /// </summary>
    internal static int[] Symbols(Tensor<T> x, int nBins)
    {
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return LempelZivSelector<double>.Symbols(x.Cast<double>(), nBins);

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        var min = engine.Reshape(PreprocessingTensorOps.ColumnMin(x), new[] { 1, p });
        var range = engine.TensorSubtract(engine.Reshape(PreprocessingTensorOps.ColumnMax(x), new[] { 1, p }), min);
        var scaled = engine.TensorMultiplyScalar(
            engine.TensorDivide(engine.TensorSubtract(x, engine.TensorBroadcastTo(min, new[] { n, p })),
                engine.TensorBroadcastTo(range, new[] { n, p })),
            ops.FromDouble(nBins - 1));
        var bins = engine.TensorMin(engine.TensorTrunc(scaled), ops.FromDouble(nBins - 1));
        var constant = engine.TensorBroadcastTo(engine.TensorLessThan(range, PreprocessingTensorOps.Tolerance<T>(1e-10)), new[] { n, p });
        var symbols = engine.TensorWhere(constant, new Tensor<T>(new[] { n, p }), bins);
        return engine.TensorTranspose(symbols).Cast<int>().AsSpan().ToArray();
    }

    /// <summary>
    /// Divides the raw complexities by the theoretical bound in double and casts only the result: the bound
    /// itself passes 65504 for Half once n reaches about two million rows.
    /// </summary>
    internal static Tensor<T> NormalizeComplexity(int[] complexity, double normFactor)
    {
        if (normFactor <= 0)
            return new Tensor<T>(new[] { complexity.Length });
        var raw = new Tensor<int>((int[])complexity.Clone(), new[] { complexity.Length }).Cast<double>();
        return AiDotNetEngine.Current.TensorDivideScalar(raw, normFactor).Cast<T>();
    }

    private int ComputeLZComplexity(int[] sequence)
    {
        int n = sequence.Length;
        if (n == 0) return 0;
        if (n == 1) return 1;

        var dictionary = new HashSet<string>();
        int complexity = 0;
        int i = 0;

        while (i < n)
        {
            int length = 1;
            string word = sequence[i].ToString();

            // Extend word while it exists in dictionary
            while (i + length <= n)
            {
                var sb = new System.Text.StringBuilder();
                for (int k = i; k < i + length; k++)
                    sb.Append(sequence[k]).Append(",");
                word = sb.ToString();

                if (!dictionary.Contains(word) || i + length == n)
                    break;

                length++;
            }

            dictionary.Add(word);
            complexity++;
            i += length;
        }

        return complexity;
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
            throw new InvalidOperationException("LempelZivSelector has not been fitted.");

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
        throw new NotSupportedException("LempelZivSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LempelZivSelector has not been fitted.");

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
