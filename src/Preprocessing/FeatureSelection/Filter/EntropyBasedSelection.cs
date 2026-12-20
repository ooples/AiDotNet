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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Entropy-Based Feature Selection using discretized feature entropy.
/// </summary>
/// <remarks>
/// <para>
/// Measures the information content of each feature using Shannon entropy.
/// Features with higher entropy contain more information and discriminative power.
/// Features with very low entropy (constant or near-constant) are removed.
/// </para>
/// <para><b>For Beginners:</b> Entropy measures how "mixed up" or unpredictable
/// a feature's values are. A feature that's always the same value has zero
/// entropy and tells you nothing useful. Features with higher entropy have
/// more variety and can better distinguish between different samples.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class EntropyBasedSelection<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly double _minEntropyRatio;

    private double[]? _entropyScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public double[]? EntropyScores => _entropyScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public EntropyBasedSelection(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        double minEntropyRatio = 0.1,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _minEntropyRatio = minEntropyRatio;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, n, p);
            IsFitted = true;
            return;
        }

        _entropyScores = new double[p];
        double maxPossibleEntropy = Math.Log(_nBins);

        for (int j = 0; j < p; j++)
        {
            // Get feature values
            var values = new double[n];
            double minVal = double.MaxValue;
            double maxVal = double.MinValue;

            for (int i = 0; i < n; i++)
            {
                values[i] = NumOps.ToDouble(data[i, j]);
                minVal = Math.Min(minVal, values[i]);
                maxVal = Math.Max(maxVal, values[i]);
            }

            // Discretize into bins
            var binCounts = new int[_nBins];
            double range = maxVal - minVal;

            if (range < 1e-10)
            {
                // Constant feature
                _entropyScores[j] = 0;
                continue;
            }

            for (int i = 0; i < n; i++)
            {
                int bin = (int)((values[i] - minVal) / range * (_nBins - 1));
                bin = Math.Min(bin, _nBins - 1);
                binCounts[bin]++;
            }

            // Compute entropy
            double entropy = 0;
            for (int b = 0; b < _nBins; b++)
            {
                if (binCounts[b] > 0)
                {
                    double prob = (double)binCounts[b] / n;
                    entropy -= prob * Math.Log(prob);
                }
            }

            _entropyScores[j] = entropy;
        }

        // Filter by minimum entropy ratio
        var candidates = Enumerable.Range(0, p)
            .Where(j => _entropyScores[j] >= _minEntropyRatio * maxPossibleEntropy)
            .ToList();

        int numToSelect = Math.Min(_nFeaturesToSelect, candidates.Count);
        _selectedIndices = candidates
            .OrderByDescending(j => _entropyScores[j])
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("EntropyBasedSelection has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        int numRows = data.Rows;
        int numCols = _selectedIndices.Length;
        var result = new T[numRows, numCols];

        for (int i = 0; i < numRows; i++)
            for (int j = 0; j < numCols; j++)
                result[i, j] = data[i, _selectedIndices[j]];

        return new Matrix<T>(result);
    }

    private void FitFastCpu(Matrix<T> data, int n, int p)
    {
        int nBins = _nBins;
        int maxBin = nBins - 1;
        double binScale = maxBin;
        double minEntropy = _minEntropyRatio * Math.Log(nBins);
        var scores = new double[p];
        int[] binCounts = ArrayPool<int>.Shared.Rent(nBins);
        int[] candidates = ArrayPool<int>.Shared.Rent(p);

        try
        {
            var dataSpan = data.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            int candCount = 0;

            for (int j = 0; j < p; j++)
            {
                Array.Clear(binCounts, 0, nBins);
                double range;
                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    double minVal = Unsafe.Add(ref dRef, j);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    range = maxVal - minVal;
                    if (range < 1e-10)
                    {
                        scores[j] = 0.0;
                        if (0.0 >= minEntropy) candidates[candCount++] = j;
                        continue;
                    }
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        int bin = (int)((v - minVal) / range * binScale);
                        if (bin > maxBin) bin = maxBin;
                        else if (bin < 0) bin = 0;
                        binCounts[bin]++;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    double minVal = Unsafe.Add(ref dRef, j);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    range = maxVal - minVal;
                    if (range < 1e-10)
                    {
                        scores[j] = 0.0;
                        if (0.0 >= minEntropy) candidates[candCount++] = j;
                        continue;
                    }
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        int bin = (int)((v - minVal) / range * binScale);
                        if (bin > maxBin) bin = maxBin;
                        else if (bin < 0) bin = 0;
                        binCounts[bin]++;
                    }
                }

                double entropy = 0.0;
                for (int b = 0; b < nBins; b++)
                {
                    int bc = binCounts[b];
                    if (bc > 0)
                    {
                        double prob = (double)bc / n;
                        entropy -= prob * Math.Log(prob);
                    }
                }

                scores[j] = entropy;
                if (entropy >= minEntropy) candidates[candCount++] = j;
            }

            _entropyScores = scores;
            Array.Sort(candidates, 0, candCount, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, candCount);
            var selected = new int[numToSelect];
            Array.Copy(candidates, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(binCounts);
            ArrayPool<int>.Shared.Return(candidates);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(data),
                    $"Selected column index {selectedIndices[c]} is out of range for input with {srcCols} columns.");
        }
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("EntropyBasedSelection does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("EntropyBasedSelection has not been fitted.");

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
