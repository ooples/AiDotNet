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

namespace AiDotNet.Preprocessing.FeatureSelection.Wavelet;

/// <summary>
/// Wavelet Entropy based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their wavelet entropy, which measures the complexity
/// of features in the time-frequency domain using wavelet decomposition.
/// </para>
/// <para><b>For Beginners:</b> Wavelets break down a signal into different frequency
/// components at different times. The entropy of these components tells us how
/// complex or information-rich a feature is. More complex features often capture
/// more useful patterns.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WaveletEntropySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _decompositionLevel;

    private Vector<T>? _waveletEntropyScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int DecompositionLevel => _decompositionLevel;
    public Vector<T>? WaveletEntropyScores => _waveletEntropyScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WaveletEntropySelector(
        int nFeaturesToSelect = 10,
        int decompositionLevel = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _decompositionLevel = decompositionLevel;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0)
        {
            FitCpuDirect(data, n, p);
            IsFitted = true;
            return;
        }

        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (p > 0)
        {
            // Haar decomposition: energy of each level's detail coefficients, then of the final approximation
            var current = Tensor<T>.FromMatrix(data);
            var energies = new List<Tensor<T>>();
            for (int level = 0; level < _decompositionLevel && current.Shape[0] >= 2; level++)
            {
                var (approximation, detail) = SelectorTensorOps.HaarStep(current);
                energies.Add(engine.Reshape(SelectorTensorOps.ColumnSumOfSquares(detail), new[] { 1, p }));
                current = approximation;
            }

            energies.Add(engine.Reshape(SelectorTensorOps.ColumnSumOfSquares(current), new[] { 1, p }));

            // Entropy (bits) of the energy distribution; near-zero total energy scores 0
            var energy = engine.Concat(energies, 0);
            var totalEnergy = engine.ReduceSum(energy, new[] { 0 }, false);
            scores = SelectorTensorOps.ZeroUnless(
                PreprocessingTensorOps.AtLeast(totalEnergy, NumOps.FromDouble(1e-10)),
                SelectorTensorOps.ColumnEntropyBits(energy, double.NegativeInfinity, 1e-10));
        }

        _waveletEntropyScores = scores.ToVector();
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
            throw new InvalidOperationException("WaveletEntropySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, int n, int p)
    {
        var bufA = ArrayPool<double>.Shared.Rent(n);
        var bufB = ArrayPool<double>.Shared.Rent(Math.Max(1, n >> 1));
        int maxBands = 1;
        for (int remaining = n, level = 0;
             level < _decompositionLevel && remaining >= 2;
             level++, remaining >>= 1)
        {
            maxBands++;
        }
        var energies = ArrayPool<double>.Shared.Rent(maxBands);
        var scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var dataSpan = data.AsSpan();
            double invSqrt2 = 1.0 / Math.Sqrt(2.0);
            double invLn2 = 1.0 / Math.Log(2.0);

            for (int j = 0; j < p; j++)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                        bufA[i] = Unsafe.Add(ref xRef, i * p + j);
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                        bufA[i] = Unsafe.Add(ref xRef, i * p + j);
                }

                double[] cur = bufA;
                double[] nxt = bufB;
                int len = n;
                int eCount = 0;

                for (int level = 0; level < _decompositionLevel && len >= 2; level++)
                {
                    int half = len >> 1;
                    double detEnergy = 0.0;
                    for (int i = 0; i < half; i++)
                    {
                        double a = cur[i << 1];
                        double b = cur[(i << 1) + 1];
                        nxt[i] = (a + b) * invSqrt2;
                        double d = (a - b) * invSqrt2;
                        detEnergy += d * d;
                    }
                    energies[eCount++] = detEnergy;
                    var tmp = cur;
                    cur = nxt;
                    nxt = tmp;
                    len = half;
                }

                double approxEnergy = 0.0;
                for (int i = 0; i < len; i++)
                    approxEnergy += cur[i] * cur[i];
                energies[eCount++] = approxEnergy;

                double totalEnergy = 0.0;
                for (int k = 0; k < eCount; k++)
                    totalEnergy += energies[k];

                double entropy = 0.0;
                if (totalEnergy >= 1e-10)
                {
                    for (int k = 0; k < eCount; k++)
                    {
                        double prob = energies[k] / totalEnergy;
                        if (prob > 1e-10)
                            entropy -= prob * (Math.Log(prob) * invLn2);
                    }
                }
                scores[j] = entropy;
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

            _waveletEntropyScores = scoreVec;
            _selectedIndices = TopKIndicesSortedDirect(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(bufA);
            ArrayPool<double>.Shared.Return(bufB);
            ArrayPool<double>.Shared.Return(energies);
            ArrayPool<double>.Shared.Return(scores);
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

        for (int j = 0; j < dstCols; j++)
        {
            if ((uint)columns[j] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(columns), $"Column index {columns[j]} is out of range [0, {srcCols}).");
        }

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
        throw new NotSupportedException("WaveletEntropySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WaveletEntropySelector has not been fitted.");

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
