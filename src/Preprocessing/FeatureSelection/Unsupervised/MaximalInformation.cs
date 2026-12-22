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

namespace AiDotNet.Preprocessing.FeatureSelection.Unsupervised;

/// <summary>
/// Maximal Information feature selection based on entropy for unsupervised learning.
/// </summary>
/// <remarks>
/// <para>
/// Maximal Information selects features with highest entropy (information content).
/// Features with higher entropy contain more information and can better capture
/// the underlying structure of the data.
/// </para>
/// <para><b>For Beginners:</b> Entropy measures how "surprising" or "uncertain"
/// a feature's values are. A feature that's always the same is boring (low entropy).
/// A feature with lots of different values is informative (high entropy). This method
/// selects the most informative features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MaximalInformation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _entropies;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? Entropies => _entropies;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MaximalInformation(
        int nFeaturesToSelect = 10,
        int nBins = 10,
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

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, n, p);
            return;
        }

        // Discretize every column into nBins equal-width bins over [min, max] (numpy.histogram: the bin is
        // floor((x - min) / (max - min) * nBins), the maximum falling in the last bin); a constant column
        // falls entirely in bin 0 and so has zero entropy
        var x = Tensor<T>.FromMatrix(data);
        var min = Engine.Reshape(PreprocessingTensorOps.ColumnMin(x), new[] { 1, p });
        var range = Engine.TensorSubtract(Engine.Reshape(PreprocessingTensorOps.ColumnMax(x), new[] { 1, p }), min);
        var varying = PreprocessingTensorOps.AtLeast(range, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var safeRange = Engine.TensorWhere(varying, range, PreprocessingTensorOps.Filled(new[] { 1, p }, NumOps.One));
        var scaled = Engine.TensorMultiplyScalar(
            Engine.TensorDivide(Engine.TensorSubtract(x, min), safeRange), NumOps.FromDouble(_nBins));
        // Temporary lower limit of 0: the GPU engine gave bin -1 for doubles, as if the column minimum were rounded up.
        // Remove it once AiDotNet.Tensors reduces doubles exactly on the GPU.
        var binIndex = Engine.TensorMax(Engine.TensorMin(Engine.TensorFloor(scaled), NumOps.FromDouble(_nBins - 1)), NumOps.Zero);
        binIndex = Engine.TensorMultiply(binIndex, Engine.TensorBroadcastTo(varying, new[] { n, p }));

        // Compute entropy -sum p_b ln p_b over the non-empty bins
        // (bin counts summed as int: a 0/1 sum in T stops counting at 2048 for Half)
        var counts = Engine.ReduceSum(
            PreprocessingTensorOps.OneHotBins(binIndex, _nBins).Cast<int>(), new[] { 0 }, false).Cast<T>();
        var probabilities = Engine.TensorDivideScalar(counts, NumOps.FromDouble(n));
        var occupied = Engine.TensorGreaterThan(counts, NumOps.Zero);
        var safeProbabilities = Engine.TensorWhere(occupied, probabilities,
            PreprocessingTensorOps.Filled(new[] { p * _nBins }, NumOps.One));
        var terms = Engine.TensorMultiply(probabilities, Engine.TensorLog(safeProbabilities));
        var entropies = Engine.TensorNegate(Engine.ReduceSum(
            Engine.Reshape(terms, new[] { p, _nBins }), new[] { 1 }, false));
        _entropies = entropies.ToVector();

        // Select top features by entropy
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(entropies, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        int nBins = _nBins;
        int lastBin = nBins - 1;
        double invN = 1.0 / n;

        var binCounts = ArrayPool<int>.Shared.Rent(nBins);
        var entropies = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            for (int j = 0; j < p; j++)
            {
                double min = double.PositiveInfinity;
                double max = double.NegativeInfinity;
                if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }
                }

                double range = max - min;
                if (range < eps)
                {
                    entropies[j] = 0.0;
                    continue;
                }

                Array.Clear(binCounts, 0, nBins);
                if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int bin = (int)Math.Floor((Unsafe.Add(ref dSpan, i * p + j) - min) / range * nBins);
                        if (bin < 0) bin = 0;
                        else if (bin > lastBin) bin = lastBin;
                        binCounts[bin]++;
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int bin = (int)Math.Floor((Unsafe.Add(ref dSpan, i * p + j) - min) / range * nBins);
                        if (bin < 0) bin = 0;
                        else if (bin > lastBin) bin = lastBin;
                        binCounts[bin]++;
                    }
                }

                double entropy = 0.0;
                for (int b = 0; b < nBins; b++)
                {
                    int cnt = binCounts[b];
                    if (cnt > 0)
                    {
                        double prob = cnt * invN;
                        entropy -= prob * Math.Log(prob);
                    }
                }
                entropies[j] = entropy;
            }

            var entVec = new Vector<T>(p);
            var evSpan = entVec.AsWritableSpan();
            if (isDouble)
            {
                ref double evD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(evSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref evD, j) = entropies[j];
            }
            else
            {
                ref float evF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(evSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref evF, j) = (float)entropies[j];
            }
            _entropies = entVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = entropies[b].CompareTo(entropies[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(idxBuf, 0, selected, 0, k);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(binCounts);
            ArrayPool<double>.Shared.Return(entropies);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MaximalInformation has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MaximalInformation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MaximalInformation has not been fitted.");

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
