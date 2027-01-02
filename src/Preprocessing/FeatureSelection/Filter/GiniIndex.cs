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
/// Gini Index feature selection for measuring impurity reduction.
/// </summary>
/// <remarks>
/// <para>
/// The Gini Index measures the impurity of a split based on the probability of misclassifying
/// a randomly chosen element. Features that result in lower weighted Gini impurity after
/// splitting are considered more informative.
/// </para>
/// <para><b>For Beginners:</b> Imagine randomly guessing the class of an item. The Gini Index
/// measures how often you'd guess wrong. A feature that separates classes well will have
/// a low Gini Index (few wrong guesses). This is the same metric used by decision trees
/// like CART to choose splits.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GiniIndex<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private double[]? _giniReductions;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double[]? GiniReductions => _giniReductions;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GiniIndex(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GiniIndex requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        if (p == 0)
        {
            _giniReductions = Array.Empty<double>();
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        _giniReductions = new double[p];
        if (n == 0)
        {
            int emptySelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = Enumerable.Range(0, emptySelect).ToArray();
            IsFitted = true;
            return;
        }

        double[] xFlat = ConversionsHelper.ToDoubles<T>(data.AsSpan());
        double[] yFlat = ConversionsHelper.ToDoubles<T>(target.AsSpan());

        // Compute overall Gini impurity
        var labels = new int[n];
        var classCounts = new Dictionary<int, int>();
        for (int i = 0; i < n; i++)
        {
            int label = (int)Math.Round(yFlat[i]);
            labels[i] = label;
            if (!classCounts.ContainsKey(label))
                classCounts[label] = 0;
            classCounts[label]++;
        }

        double overallGini = 1.0;
        foreach (var count in classCounts.Values)
        {
            double prob = (double)count / n;
            overallGini -= prob * prob;
        }

        int nClasses = classCounts.Count;
        var classes = classCounts.Keys.OrderBy(x => x).ToArray();
        var classIndex = classes.Select((c, i) => (c, i)).ToDictionary(x => x.c, x => x.i);
        var rowClassIdx = new int[n];
        for (int i = 0; i < n; i++)
            rowClassIdx[i] = classIndex[labels[i]];

        var binCounts = new int[_nBins];
        var binClassCounts = new int[_nBins, nClasses];

        for (int j = 0; j < p; j++)
        {
            // Bin the feature
            double minVal = double.PositiveInfinity, maxVal = double.NegativeInfinity;
            bool hasValid = false;
            for (int i = 0; i < n; i++)
            {
                double val = xFlat[i * p + j];
                if (double.IsNaN(val)) continue;
                hasValid = true;
                if (val < minVal) minVal = val;
                if (val > maxVal) maxVal = val;
            }

            if (!hasValid)
            {
                _giniReductions[j] = 0.0;
                continue;
            }

            double range = maxVal - minVal;
            if (double.IsNaN(range) || double.IsInfinity(range))
            {
                _giniReductions[j] = 0.0;
                continue;
            }
            if (range < 1e-10) range = 1.0;

            Array.Clear(binCounts, 0, _nBins);
            Array.Clear(binClassCounts, 0, binClassCounts.Length);
            int validCount = 0;

            for (int i = 0; i < n; i++)
            {
                double val = xFlat[i * p + j];
                if (double.IsNaN(val)) continue;
                int bin = (int)(((val - minVal) / range) * _nBins);
                if (bin < 0) bin = 0;
                else if (bin >= _nBins) bin = _nBins - 1;

                binCounts[bin]++;
                binClassCounts[bin, rowClassIdx[i]]++;
                validCount++;
            }

            if (validCount == 0)
            {
                _giniReductions[j] = 0.0;
                continue;
            }

            // Weighted Gini impurity after split
            double weightedGini = 0;
            for (int b = 0; b < _nBins; b++)
            {
                if (binCounts[b] == 0) continue;

                double binGini = 1.0;
                for (int c = 0; c < nClasses; c++)
                {
                    double prob = (double)binClassCounts[b, c] / binCounts[b];
                    binGini -= prob * prob;
                }

                weightedGini += ((double)binCounts[b] / validCount) * binGini;
            }

            // Gini reduction (higher is better)
            _giniReductions[j] = Math.Max(0, overallGini - weightedGini);
        }

        // Select top features by Gini reduction
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = _giniReductions
            .Select((gr, idx) => (GR: gr, Index: idx))
            .OrderByDescending(x => x.GR)
            .Take(nToSelect)
            .Select(x => x.Index)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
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
            throw new InvalidOperationException("GiniIndex has not been fitted.");

        for (int j = 0; j < _selectedIndices.Length; j++)
        {
            if ((uint)_selectedIndices[j] >= (uint)data.Columns)
                throw new ArgumentOutOfRangeException(
                    nameof(data),
                    $"Selected column index {_selectedIndices[j]} is out of range for input with {data.Columns} columns.");
        }

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int nBins = _nBins;
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] sortedLabels = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        int[]? classCounts = null;
        int[]? binCounts = null;
        int[]? binClassCounts = null;

        try
        {
            var ySpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    rawLabels[i] = lbl;
                    sortedLabels[i] = lbl;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    rawLabels[i] = lbl;
                    sortedLabels[i] = lbl;
                }
            }

            Array.Sort(sortedLabels, 0, n);
            int nClasses = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || sortedLabels[i] != sortedLabels[i - 1])
                    sortedLabels[nClasses++] = sortedLabels[i];
            }

            classCounts = ArrayPool<int>.Shared.Rent(nClasses);
            Array.Clear(classCounts, 0, nClasses);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(sortedLabels, 0, nClasses, rawLabels[i]);
                classIndex[i] = c;
                classCounts[c]++;
            }

            double invN = 1.0 / n;
            double overallGini = 1.0;
            for (int c = 0; c < nClasses; c++)
            {
                double prob = classCounts[c] * invN;
                overallGini -= prob * prob;
            }

            int jointLen = nBins * nClasses;
            binCounts = ArrayPool<int>.Shared.Rent(nBins);
            binClassCounts = ArrayPool<int>.Shared.Rent(jointLen);
            var reductions = new double[p];

            var dataSpan = data.AsSpan();
            int maxBin = nBins - 1;
            bool isDouble = typeof(T) == typeof(double);

            for (int j = 0; j < p; j++)
            {
                Array.Clear(binCounts, 0, nBins);
                Array.Clear(binClassCounts, 0, jointLen);

                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    double minVal = Unsafe.Add(ref dRef, j);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double val = Unsafe.Add(ref dRef, i * p + j);
                        if (val < minVal) minVal = val;
                        if (val > maxVal) maxVal = val;
                    }
                    double range = maxVal - minVal;
                    if (range < 1e-10) range = 1.0;
                    for (int i = 0; i < n; i++)
                    {
                        double val = Unsafe.Add(ref dRef, i * p + j);
                        int bin = (int)(((val - minVal) / range) * nBins);
                        if (bin > maxBin) bin = maxBin;
                        else if (bin < 0) bin = 0;
                        binCounts[bin]++;
                        binClassCounts[bin * nClasses + classIndex[i]]++;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    double minVal = Unsafe.Add(ref dRef, j);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double val = Unsafe.Add(ref dRef, i * p + j);
                        if (val < minVal) minVal = val;
                        if (val > maxVal) maxVal = val;
                    }
                    double range = maxVal - minVal;
                    if (range < 1e-10) range = 1.0;
                    for (int i = 0; i < n; i++)
                    {
                        double val = Unsafe.Add(ref dRef, i * p + j);
                        int bin = (int)(((val - minVal) / range) * nBins);
                        if (bin > maxBin) bin = maxBin;
                        else if (bin < 0) bin = 0;
                        binCounts[bin]++;
                        binClassCounts[bin * nClasses + classIndex[i]]++;
                    }
                }

                double weightedGini = 0.0;
                for (int b = 0; b < nBins; b++)
                {
                    int bc = binCounts[b];
                    if (bc == 0) continue;
                    double invBc = 1.0 / bc;
                    double binGini = 1.0;
                    int bOff = b * nClasses;
                    for (int c = 0; c < nClasses; c++)
                    {
                        int cc = binClassCounts[bOff + c];
                        if (cc == 0) continue;
                        double prob = cc * invBc;
                        binGini -= prob * prob;
                    }
                    weightedGini += (bc * invN) * binGini;
                }

                double red = overallGini - weightedGini;
                reductions[j] = red > 0.0 ? red : 0.0;
            }

            _giniReductions = reductions;
            _selectedIndices = SelectTopKIndicesSorted(reductions, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<int>.Shared.Return(classIndex);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (binCounts is not null) ArrayPool<int>.Shared.Return(binCounts);
            if (binClassCounts is not null) ArrayPool<int>.Shared.Return(binClassCounts);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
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
        throw new NotSupportedException("GiniIndex does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GiniIndex has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
