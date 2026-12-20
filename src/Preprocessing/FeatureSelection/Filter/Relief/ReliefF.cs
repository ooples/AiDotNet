using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Relief;

/// <summary>
/// ReliefF algorithm for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// ReliefF is an extension of the Relief algorithm that handles multi-class
/// problems and uses k nearest neighbors. It evaluates features based on their
/// ability to distinguish between instances of different classes.
/// </para>
/// <para><b>For Beginners:</b> ReliefF works by looking at each data point and
/// comparing it to its nearest neighbors. Features are scored based on how well
/// they separate a point from neighbors of different classes while keeping it
/// close to neighbors of the same class. It's like finding features that cluster
/// similar items together.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ReliefF<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly int _nSamples;
    private readonly int? _randomState;

    private Vector<T>? _featureWeights;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NNeighbors => _nNeighbors;
    public int NSamples => _nSamples;
    public Vector<T>? FeatureWeights => _featureWeights;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ReliefF(
        int nFeaturesToSelect = 10,
        int nNeighbors = 5,
        int nSamples = 100,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nNeighbors < 1)
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));
        if (nSamples < 1)
            throw new ArgumentException("Number of samples must be at least 1.", nameof(nSamples));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _nSamples = nSamples;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ReliefF requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        if (n > 1 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p, random);
            IsFitted = true;
            return;
        }

        // Integer class labels and features scaled to [0, 1] by their range (a constant feature never differs)
        var classIndex = FilterStatisticTensorOps.ClassIndex(target, out int classCount);
        var scaled = FeatureScoringTensorOps.RangeScaled(FilterStatisticTensorOps.AsTensor(data));

        // Sample instances, in the same random order as before
        int sampleCount = Math.Min(_nSamples, n);
        var sampleIndices = Enumerable.Range(0, n)
            .OrderBy(_ => random.Next())
            .Take(sampleCount)
            .ToArray();

        // ReliefF weights: k nearest hits against the k nearest misses of every other class
        var weights = FeatureScoringTensorOps.ReliefFWeights(scaled, classIndex, classCount, sampleIndices, _nNeighbors);
        _featureWeights = weights.ToVector();

        // Select top features
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(weights, Math.Min(_nFeaturesToSelect, p));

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
            throw new InvalidOperationException("ReliefF has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p, Random random)
    {
        double tol = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        double[] xNorm = ArrayPool<double>.Shared.Rent(n * p);
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] sortedLabels = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        int[] randKeys = ArrayPool<int>.Shared.Rent(n);
        int[] sampleOrder = ArrayPool<int>.Shared.Rent(n);
        double[] weights = ArrayPool<double>.Shared.Rent(p);
        int[]? classCounts = null;
        double[]? missCoeff = null;
        double[]? neighDist = null;
        int[]? neighIdx = null;
        int[]? neighCount = null;

        try
        {
            var dataSpan = data.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int f = 0; f < p; f++)
                {
                    double minVal = Unsafe.Add(ref dRef, f);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    double normScale = 1.0;
                    double range = maxVal - minVal;
                    if (double.IsInfinity(range))
                    {
                        normScale = 0.5;
                        minVal *= 0.5;
                        maxVal *= 0.5;
                        range = maxVal - minVal;
                    }
                    if (range > tol)
                    {
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) * normScale - minVal) / range;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++) xNorm[i * p + f] = 0.0;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int f = 0; f < p; f++)
                {
                    double minVal = Unsafe.Add(ref dRef, f);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    double range = maxVal - minVal;
                    if (range > tol)
                    {
                        double invRange = 1.0 / range;
                        for (int i = 0; i < n; i++)
                            xNorm[i * p + f] = (Unsafe.Add(ref dRef, i * p + f) - minVal) * invRange;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++) xNorm[i * p + f] = 0.0;
                    }
                }
            }

            var ySpan = target.AsSpan();
            if (isDouble)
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
            int numClasses = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || sortedLabels[i] != sortedLabels[i - 1])
                    sortedLabels[numClasses++] = sortedLabels[i];
            }

            classCounts = ArrayPool<int>.Shared.Rent(numClasses);
            Array.Clear(classCounts, 0, numClasses);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(sortedLabels, 0, numClasses, rawLabels[i]);
                classIndex[i] = c;
                classCounts[c]++;
            }

            missCoeff = ArrayPool<double>.Shared.Rent(numClasses * numClasses);
            double invN = 1.0 / n;
            for (int ic = 0; ic < numClasses; ic++)
            {
                double otherMass = 1.0 - classCounts[ic] * invN;
                double invOther = otherMass > 0.0 ? 1.0 / otherMass : 0.0;
                int rowOff = ic * numClasses;
                for (int c = 0; c < numClasses; c++)
                    missCoeff[rowOff + c] = c == ic ? 0.0 : (classCounts[c] * invN) * invOther;
            }

            for (int i = 0; i < n; i++)
            {
                randKeys[i] = random.Next();
                sampleOrder[i] = i;
            }
            Array.Sort(sampleOrder, 0, n, Comparer<int>.Create((a, b) =>
            {
                int cmp = randKeys[a].CompareTo(randKeys[b]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            int m = Math.Min(_nSamples, n);
            int k = _nNeighbors;
            int slotsPerClass = Math.Min(k, n - 1);
            int bufferLength = checked(numClasses * slotsPerClass);
            double scale = 1.0 / ((double)m * k);
            neighDist = ArrayPool<double>.Shared.Rent(bufferLength);
            neighIdx = ArrayPool<int>.Shared.Rent(bufferLength);
            neighCount = ArrayPool<int>.Shared.Rent(numClasses);
            Array.Clear(weights, 0, p);

            for (int s = 0; s < m; s++)
            {
                int idx = sampleOrder[s];
                int ic = classIndex[idx];
                int idxOff = idx * p;
                Array.Clear(neighCount, 0, numClasses);

                for (int j = 0; j < n; j++)
                {
                    if (j == idx) continue;
                    int jOff = j * p;
                    double l1 = 0.0;
                    for (int f = 0; f < p; f++)
                        l1 += Math.Abs(xNorm[jOff + f] - xNorm[idxOff + f]);

                    int c = classIndex[j];
                    int cnt = neighCount[c];
                    int baseOff = c * slotsPerClass;
                    if (cnt < slotsPerClass)
                    {
                        int pos = cnt;
                        while (pos > 0)
                        {
                            double prevD = neighDist[baseOff + pos - 1];
                            int prevIdx = neighIdx[baseOff + pos - 1];
                            if (l1 < prevD || (l1 == prevD && j < prevIdx))
                            {
                                neighDist[baseOff + pos] = prevD;
                                neighIdx[baseOff + pos] = prevIdx;
                                pos--;
                            }
                            else
                            {
                                break;
                            }
                        }
                        neighDist[baseOff + pos] = l1;
                        neighIdx[baseOff + pos] = j;
                        neighCount[c] = cnt + 1;
                    }
                    else if (slotsPerClass > 0)
                    {
                        int last = baseOff + slotsPerClass - 1;
                        if (l1 < neighDist[last] || (l1 == neighDist[last] && j < neighIdx[last]))
                        {
                            int pos = slotsPerClass - 1;
                            while (pos > 0)
                            {
                                double prevD = neighDist[baseOff + pos - 1];
                                int prevIdx = neighIdx[baseOff + pos - 1];
                                if (l1 < prevD || (l1 == prevD && j < prevIdx))
                                {
                                    neighDist[baseOff + pos] = prevD;
                                    neighIdx[baseOff + pos] = prevIdx;
                                    pos--;
                                }
                                else
                                {
                                    break;
                                }
                            }
                            neighDist[baseOff + pos] = l1;
                            neighIdx[baseOff + pos] = j;
                        }
                    }
                }

                int coeffRow = ic * numClasses;
                for (int c = 0; c < numClasses; c++)
                {
                    int cnt = neighCount[c];
                    if (cnt == 0) continue;
                    double coeff = c == ic ? -scale : missCoeff[coeffRow + c] * scale;
                    int baseOff = c * slotsPerClass;
                    for (int ni = 0; ni < cnt; ni++)
                    {
                        int nbOff = neighIdx[baseOff + ni] * p;
                        for (int f = 0; f < p; f++)
                            weights[f] += coeff * Math.Abs(xNorm[nbOff + f] - xNorm[idxOff + f]);
                    }
                }
            }

            var wVec = new Vector<T>(p);
            var wSpan = wVec.AsWritableSpan();
            if (isDouble)
            {
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref wRef, f) = weights[f];
            }
            else
            {
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref wRef, f) = (float)weights[f];
            }

            _featureWeights = wVec;
            _selectedIndices = SelectTopKIndicesSorted(weights, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xNorm);
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<int>.Shared.Return(randKeys);
            ArrayPool<int>.Shared.Return(sampleOrder);
            ArrayPool<double>.Shared.Return(weights);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (missCoeff is not null) ArrayPool<double>.Shared.Return(missCoeff);
            if (neighDist is not null) ArrayPool<double>.Shared.Return(neighDist);
            if (neighIdx is not null) ArrayPool<int>.Shared.Return(neighIdx);
            if (neighCount is not null) ArrayPool<int>.Shared.Return(neighCount);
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
                throw new ArgumentOutOfRangeException(nameof(selectedIndices), $"Column index {selectedIndices[c]} is out of range [0, {srcCols}).");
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
        throw new NotSupportedException("ReliefF does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ReliefF has not been fitted.");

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
