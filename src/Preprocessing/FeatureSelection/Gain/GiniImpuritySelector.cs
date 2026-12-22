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

namespace AiDotNet.Preprocessing.FeatureSelection.Gain;

/// <summary>
/// Gini Impurity based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on Gini impurity reduction, the same criterion
/// used by CART decision trees to choose split features.
/// </para>
/// <para><b>For Beginners:</b> Gini impurity measures how "mixed" a set of labels is.
/// Pure sets (all same class) have Gini = 0. Features that best split data into
/// purer groups have higher Gini importance. This is fast to compute and widely
/// used in tree-based methods like Random Forest.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GiniImpuritySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _giniReductions;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? GiniReductions => _giniReductions;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GiniImpuritySelector(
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
        throw new InvalidOperationException(
            "GiniImpuritySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var classIndex = FilterStatisticTensorOps.ClassIndex(target, out int classCount);
        var reductions = FeatureScoringTensorOps.BestGiniReduction(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.ClassOneHot<T>(classIndex, classCount), _nBins);
        _giniReductions = reductions.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(reductions, Math.Min(_nFeaturesToSelect, p));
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

        int[] classIdxPool = ArrayPool<int>.Shared.Rent(n);
        var classMap = new Dictionary<double, int>();
        int classCount = 0;

        try
        {
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double tv = Unsafe.Add(ref tRef, i);
                    if (!classMap.TryGetValue(tv, out int c))
                    {
                        c = classCount++;
                        classMap.Add(tv, c);
                    }

                    classIdxPool[i] = c;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double tv = Unsafe.Add(ref tRef, i);
                    if (!classMap.TryGetValue(tv, out int c))
                    {
                        c = classCount++;
                        classMap.Add(tv, c);
                    }

                    classIdxPool[i] = c;
                }
            }

            if (classCount <= 1)
            {
                scoresArr.Clear();
                _giniReductions = scoresVec;
                _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
                return true;
            }

            int bins = _nBins;
            int nThresholds = bins - 1;
            int bucketClassLen = bins * classCount;
            int[] totalClassCounts = ArrayPool<int>.Shared.Rent(classCount);
            int[] leftClassCounts = ArrayPool<int>.Shared.Rent(classCount);
            int[] bucketClassCounts = ArrayPool<int>.Shared.Rent(bucketClassLen);
            int[] bucketTotals = ArrayPool<int>.Shared.Rent(bins);
            double[] thresholds = ArrayPool<double>.Shared.Rent(nThresholds);

            try
            {
                Array.Clear(totalClassCounts, 0, classCount);
                for (int i = 0; i < n; i++)
                {
                    totalClassCounts[classIdxPool[i]]++;
                }

                double invN = 1.0 / n;
                double parentSumSq = 0.0;
                for (int c = 0; c < classCount; c++)
                {
                    double prop = totalClassCounts[c] * invN;
                    parentSumSq += prop * prop;
                }

                double parentGini = 1.0 - parentSumSq;

                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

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
                            Unsafe.Add(ref sRef, j) = 0.0;
                            continue;
                        }

                        double invRangeTimesBins = bins / range;
                        for (int s = 0; s < nThresholds; s++)
                        {
                            thresholds[s] = minVal + range * (s + 1) / bins;
                        }

                        Array.Clear(bucketClassCounts, 0, bucketClassLen);
                        Array.Clear(bucketTotals, 0, bins);

                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dRef, i * p + j);
                            int b = (int)Math.Ceiling((v - minVal) * invRangeTimesBins) - 1;
                            if (b < 0) b = 0;
                            else if (b >= bins) b = bins - 1;

                            while (b > 0 && v <= thresholds[b - 1]) b--;
                            while (b < nThresholds && v > thresholds[b]) b++;

                            bucketTotals[b]++;
                            bucketClassCounts[b * classCount + classIdxPool[i]]++;
                        }

                        Array.Clear(leftClassCounts, 0, classCount);
                        int leftTotal = 0;
                        double bestReduction = 0.0;

                        for (int s = 0; s < nThresholds; s++)
                        {
                            leftTotal += bucketTotals[s];
                            int bucketOffset = s * classCount;
                            for (int c = 0; c < classCount; c++)
                            {
                                leftClassCounts[c] += bucketClassCounts[bucketOffset + c];
                            }

                            int rightTotal = n - leftTotal;
                            if (leftTotal == 0 || rightTotal == 0)
                            {
                                continue;
                            }

                            double leftSumSq = 0.0;
                            double rightSumSq = 0.0;
                            for (int c = 0; c < classCount; c++)
                            {
                                double lc = leftClassCounts[c];
                                double rc = totalClassCounts[c] - lc;
                                leftSumSq += lc * lc;
                                rightSumSq += rc * rc;
                            }

                            double leftGini = 1.0 - leftSumSq / ((double)leftTotal * leftTotal);
                            double rightGini = 1.0 - rightSumSq / ((double)rightTotal * rightTotal);
                            double weightedGini = (leftTotal * leftGini + rightTotal * rightGini) * invN;
                            double reduction = parentGini - weightedGini;
                            if (reduction > bestReduction)
                            {
                                bestReduction = reduction;
                            }
                        }

                        Unsafe.Add(ref sRef, j) = bestReduction;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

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

                        float rangeF = maxVal - minVal;
                        if (rangeF < 1e-10f)
                        {
                            Unsafe.Add(ref sRef, j) = 0f;
                            continue;
                        }

                        double invRangeTimesBins = bins / (double)rangeF;
                        for (int s = 0; s < nThresholds; s++)
                        {
                            thresholds[s] = minVal + rangeF * ((float)(s + 1) / bins);
                        }

                        Array.Clear(bucketClassCounts, 0, bucketClassLen);
                        Array.Clear(bucketTotals, 0, bins);

                        for (int i = 0; i < n; i++)
                        {
                            float v = Unsafe.Add(ref dRef, i * p + j);
                            int b = (int)Math.Ceiling((v - minVal) * invRangeTimesBins) - 1;
                            if (b < 0) b = 0;
                            else if (b >= bins) b = bins - 1;

                            while (b > 0 && v <= (float)thresholds[b - 1]) b--;
                            while (b < nThresholds && v > (float)thresholds[b]) b++;

                            bucketTotals[b]++;
                            bucketClassCounts[b * classCount + classIdxPool[i]]++;
                        }

                        Array.Clear(leftClassCounts, 0, classCount);
                        int leftTotal = 0;
                        double bestReduction = 0.0;

                        for (int s = 0; s < nThresholds; s++)
                        {
                            leftTotal += bucketTotals[s];
                            int bucketOffset = s * classCount;
                            for (int c = 0; c < classCount; c++)
                            {
                                leftClassCounts[c] += bucketClassCounts[bucketOffset + c];
                            }

                            int rightTotal = n - leftTotal;
                            if (leftTotal == 0 || rightTotal == 0)
                            {
                                continue;
                            }

                            double leftSumSq = 0.0;
                            double rightSumSq = 0.0;
                            for (int c = 0; c < classCount; c++)
                            {
                                double lc = leftClassCounts[c];
                                double rc = totalClassCounts[c] - lc;
                                leftSumSq += lc * lc;
                                rightSumSq += rc * rc;
                            }

                            double leftGini = 1.0 - leftSumSq / ((double)leftTotal * leftTotal);
                            double rightGini = 1.0 - rightSumSq / ((double)rightTotal * rightTotal);
                            double weightedGini = (leftTotal * leftGini + rightTotal * rightGini) * invN;
                            double reduction = parentGini - weightedGini;
                            if (reduction > bestReduction)
                            {
                                bestReduction = reduction;
                            }
                        }

                        Unsafe.Add(ref sRef, j) = (float)bestReduction;
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(totalClassCounts);
                ArrayPool<int>.Shared.Return(leftClassCounts);
                ArrayPool<int>.Shared.Return(bucketClassCounts);
                ArrayPool<int>.Shared.Return(bucketTotals);
                ArrayPool<double>.Shared.Return(thresholds);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIdxPool);
        }

        _giniReductions = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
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
            throw new InvalidOperationException("GiniImpuritySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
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

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("GiniImpuritySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GiniImpuritySelector has not been fitted.");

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
