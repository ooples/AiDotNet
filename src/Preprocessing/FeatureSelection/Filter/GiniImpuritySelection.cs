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
/// Gini Impurity-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Measures how much each feature reduces impurity (Gini impurity) when used
/// to split the data. Features that create purer groups after splitting are
/// considered more important.
/// </para>
/// <para><b>For Beginners:</b> Gini impurity measures how "mixed" a group is.
/// If splitting data by a feature creates groups where samples are mostly
/// the same class (pure groups), that feature is valuable. This method finds
/// features that best separate different classes from each other.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GiniImpuritySelection<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nThresholds;

    private Vector<T>? _giniReductionScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? GiniReductionScores => _giniReductionScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GiniImpuritySelection(
        int nFeaturesToSelect = 10,
        int nThresholds = 20,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nThresholds < 1)
            throw new ArgumentException("Number of thresholds must be at least 1.", nameof(nThresholds));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nThresholds = nThresholds;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GiniImpuritySelection requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        if (n > 0 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        var X = Tensor<T>.FromMatrix(data);
        var shape = new[] { n, p };

        // Parent Gini over the rounded class labels
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        T parentGini = FeatureScoringTensorOps.GiniImpurity(PreprocessingTensorOps.ClassOneHot<T>(classIndex, k));
        // Class and split counts are formed in double: a Half sum of 0/1 memberships stops counting at 2048
        var classOneHotCounts = PreprocessingTensorOps.ClassOneHot<double>(classIndex, k);
        var classTotals = engine.TensorBroadcastTo(
            engine.Reshape(engine.ReduceSum(classOneHotCounts, new[] { 0 }, false), new[] { 1, k }), new[] { p, k });

        // Columns whose range is below 1e-10 score 0. The range and thresholds are in double: in Half, range * t
        // passed 65504 for [0, 4000, 6000, 10000] from t = 7, so the separating thresholds were infinite and skipped.
        var wideX = X.Cast<double>();
        var minVal = PreprocessingTensorOps.ColumnMin(wideX);
        var range = engine.TensorSubtract(PreprocessingTensorOps.ColumnMax(wideX), minVal);
        var varying = PreprocessingTensorOps.AtLeast(range, 1e-10).Cast<T>();

        // Try evenly spaced thresholds min + range * (t / (nThresholds + 1)); a split leaving either side empty is skipped
        var zeros = new Tensor<T>(new[] { p });
        var bestReduction = zeros;
        T negatedParent = NumOps.Negate(parentGini);
        for (int t = 1; t <= _nThresholds; t++)
        {
            var threshold = engine.TensorAdd(minVal,
                engine.TensorMultiplyScalar(range, (double)t / (_nThresholds + 1)));
            var left = PreprocessingTensorOps.Not(engine.TensorGreaterThan(wideX,
                engine.TensorBroadcastTo(engine.Reshape(threshold, new[] { 1, p }), shape)));
            var leftMask = left;
            var leftCounts = engine.TensorMatMul(engine.TensorTranspose(leftMask), classOneHotCounts);
            var sides = engine.TensorConcatenate(new[]
            {
                engine.Reshape(leftCounts, new[] { p, 1, k }),
                engine.Reshape(engine.TensorSubtract(classTotals, leftCounts), new[] { p, 1, k })
            }, 1);
            var weightedGini = FeatureScoringTensorOps.WeightedBinGini(sides, n).Cast<T>();
            var nLeft = engine.ReduceSum(leftMask, new[] { 0 }, false);
            var bothSides = engine.TensorMultiply(engine.TensorGreaterThan(nLeft, 0.0),
                engine.TensorLessThan(nLeft, (double)n)).Cast<T>();
            var reduction = engine.TensorWhere(bothSides,
                engine.TensorNegate(engine.TensorAddScalar(weightedGini, negatedParent)), zeros);
            bestReduction = engine.TensorMax(bestReduction, reduction);
        }

        var giniReductionScores = engine.TensorWhere(varying, bestReduction, zeros);
        _giniReductionScores = giniReductionScores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(giniReductionScores, numToSelect);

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
            throw new InvalidOperationException("GiniImpuritySelection has not been fitted.");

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
        int nT = _nThresholds;
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] sortedLabels = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        int[]? classTotals = null;
        int[]? bucketClassCounts = null;
        int[]? bucketTotals = null;
        int[]? leftCounts = null;
        double[] thresholds = ArrayPool<double>.Shared.Rent(nT + 1);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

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
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || sortedLabels[i] != sortedLabels[i - 1])
                    sortedLabels[k++] = sortedLabels[i];
            }

            classTotals = ArrayPool<int>.Shared.Rent(k);
            Array.Clear(classTotals, 0, k);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(sortedLabels, 0, k, rawLabels[i]);
                classIndex[i] = c;
                classTotals[c]++;
            }

            double invN = 1.0 / n;
            double parentGini = 1.0;
            for (int c = 0; c < k; c++)
            {
                double pc = classTotals[c] * invN;
                parentGini -= pc * pc;
            }

            int numBuckets = nT + 2;
            bucketClassCounts = ArrayPool<int>.Shared.Rent(numBuckets * k);
            bucketTotals = ArrayPool<int>.Shared.Rent(numBuckets);
            leftCounts = ArrayPool<int>.Shared.Rent(k);

            var dataSpan = data.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            double invStep = 1.0 / (nT + 1);

            for (int f = 0; f < p; f++)
            {
                double minVal;
                double maxVal;
                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    minVal = Unsafe.Add(ref dRef, f);
                    maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    minVal = Unsafe.Add(ref dRef, f);
                    maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                }

                double range = maxVal - minVal;
                if (range < 1e-10)
                {
                    scores[f] = 0.0;
                    continue;
                }

                for (int t = 1; t <= nT; t++)
                    thresholds[t] = minVal + range * ((double)t / (nT + 1));

                Array.Clear(bucketClassCounts, 0, numBuckets * k);
                Array.Clear(bucketTotals, 0, numBuckets);
                double scale = (nT + 1) / range;

                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        int b = (int)((v - minVal) * scale);
                        if (b < 1) b = 1;
                        else if (b > nT) b = nT;
                        while (b > 1 && v <= thresholds[b - 1]) b--;
                        while (b <= nT && v > thresholds[b]) b++;
                        bucketTotals[b]++;
                        bucketClassCounts[b * k + classIndex[i]]++;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        int b = (int)((v - minVal) * scale);
                        if (b < 1) b = 1;
                        else if (b > nT) b = nT;
                        while (b > 1 && v <= thresholds[b - 1]) b--;
                        while (b <= nT && v > thresholds[b]) b++;
                        bucketTotals[b]++;
                        bucketClassCounts[b * k + classIndex[i]]++;
                    }
                }

                Array.Clear(leftCounts, 0, k);
                int nLeft = 0;
                double bestReduction = 0.0;
                for (int t = 1; t <= nT; t++)
                {
                    nLeft += bucketTotals[t];
                    int bOff = t * k;
                    for (int c = 0; c < k; c++)
                        leftCounts[c] += bucketClassCounts[bOff + c];

                    if (nLeft > 0 && nLeft < n)
                    {
                        int nRight = n - nLeft;
                        double invLeft = 1.0 / nLeft;
                        double invRight = 1.0 / nRight;
                        double leftSumSq = 0.0;
                        double rightSumSq = 0.0;
                        for (int c = 0; c < k; c++)
                        {
                            double lc = leftCounts[c] * invLeft;
                            leftSumSq += lc * lc;
                            double rc = (classTotals[c] - leftCounts[c]) * invRight;
                            rightSumSq += rc * rc;
                        }
                        double weightedGini = (nLeft * (1.0 - leftSumSq) + nRight * (1.0 - rightSumSq)) * invN;
                        double reduction = parentGini - weightedGini;
                        if (reduction > bestReduction) bestReduction = reduction;
                    }
                }

                scores[f] = bestReduction;
            }

            var gVec = new Vector<T>(p);
            var gSpan = gVec.AsWritableSpan();
            if (isDouble)
            {
                ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref gRef, f) = scores[f];
            }
            else
            {
                ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref gRef, f) = (float)scores[f];
            }

            _giniReductionScores = gVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<int>.Shared.Return(classIndex);
            if (classTotals is not null) ArrayPool<int>.Shared.Return(classTotals);
            if (bucketClassCounts is not null) ArrayPool<int>.Shared.Return(bucketClassCounts);
            if (bucketTotals is not null) ArrayPool<int>.Shared.Return(bucketTotals);
            if (leftCounts is not null) ArrayPool<int>.Shared.Return(leftCounts);
            ArrayPool<double>.Shared.Return(thresholds);
            ArrayPool<double>.Shared.Return(scores);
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
        throw new NotSupportedException("GiniImpuritySelection does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GiniImpuritySelection has not been fitted.");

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
