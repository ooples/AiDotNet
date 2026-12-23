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

namespace AiDotNet.Preprocessing.FeatureSelection.RoughSet;

/// <summary>
/// Rough Set Theory-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses rough set theory concepts like positive region and dependency degree
/// to find the minimal subset of features (reduct) that preserves the
/// classification ability of the full feature set.
/// </para>
/// <para><b>For Beginners:</b> Rough set theory handles uncertainty by grouping
/// similar objects together. If removing a feature doesn't change which groups
/// are distinguishable, that feature is redundant. This method finds the
/// smallest set of features that still tells all objects apart.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RoughSetSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly int _maxFeatures;
    private readonly int _nBins;

    private Vector<T>? _dependencyDegrees;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public int MaxFeatures => _maxFeatures;
    public Vector<T>? DependencyDegrees => _dependencyDegrees;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public RoughSetSelector(
        int maxFeatures = 20,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (maxFeatures < 1)
            throw new ArgumentException("Max features must be at least 1.", nameof(maxFeatures));

        _maxFeatures = maxFeatures;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "RoughSetSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        // Discretize data and round the decisions to integer classes
        var engine = Engine;
        var codes = DiscretizeData(data, n, p);
        var labels = engine.TensorRound(Tensor<T>.FromVector(target));

        // Dependency degree of each feature individually
        var singleCounts = new int[p];
        for (int j = 0; j < p; j++)
            singleCounts[j] = PositiveRegionSize(codes, labels, new[] { j });
        var degrees = engine.TensorDivideScalar(
            new Tensor<int>(singleCounts, new[] { p }).Cast<T>(), NumOps.FromDouble(n));
        _dependencyDegrees = degrees.ToVector();
        var byDependency = PreprocessingTensorOps.StableOrder(degrees, descending: true);

        // Find reduct using greedy algorithm
        var reduct = FindReduct(codes, labels, n, p);

        // If reduct is smaller than maxFeatures, add more by dependency
        if (reduct.Count < _maxFeatures)
        {
            var remaining = byDependency
                .Where(j => !reduct.Contains(j))
                .Take(_maxFeatures - reduct.Count)
                .ToList();
            reduct.UnionWith(remaining);
        }

        // If reduct is larger than maxFeatures, keep top by dependency
        if (reduct.Count > _maxFeatures)
        {
            _selectedIndices = byDependency
                .Where(j => reduct.Contains(j))
                .Take(_maxFeatures)
                .OrderBy(index => index)
                .ToArray();
        }
        else
        {
            _selectedIndices = reduct.OrderBy(index => index).ToArray();
        }

        IsFitted = true;
    }

    /// <summary>Equal-range bin of every value: min(floor((x - min) / range * (nBins - 1)), nBins - 1), 0 for a
    /// column whose range is not above 1e-10.</summary>
    private Tensor<T> DiscretizeData(Matrix<T> data, int n, int p)
    {
        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);
        var min = engine.Reshape(PreprocessingTensorOps.ColumnMin(x), new[] { 1, p });
        var range = engine.TensorSubtract(engine.Reshape(PreprocessingTensorOps.ColumnMax(x), new[] { 1, p }), min);
        var scaled = engine.TensorMultiplyScalar(engine.TensorDivide(engine.TensorSubtract(x, min), range), NumOps.FromDouble(_nBins - 1));
        // Temporary lower limit of 0: the GPU engine gave bin -1 for doubles, as if the column minimum were rounded up.
        // Remove it once AiDotNet.Tensors reduces doubles exactly on the GPU.
        var bins = engine.TensorMax(engine.TensorMin(engine.TensorFloor(scaled), NumOps.FromDouble(_nBins - 1)), NumOps.Zero);
        var varying = engine.TensorBroadcastTo(engine.TensorGreaterThan(range, NumOps.FromDouble(1e-10)), new[] { n, p });
        return SelectorTensorOps.ZeroUnless(varying, bins);
    }

    /// <summary>
    /// Size of the positive region: the rows whose indiscernibility class (equal bins on every feature in
    /// <paramref name="features"/>) holds a single decision.
    /// </summary>
    private int PositiveRegionSize(Tensor<T> codes, Tensor<T> labels, int[] features)
    {
        var engine = Engine;
        int n = codes.Shape[0];

        // Dense class id of each row, refined one feature at a time (ids stay below n * nBins)
        var group = PreprocessingTensorOps.Filled(new[] { n }, NumOps.Zero);
        T radix = NumOps.FromDouble(_nBins);
        int groups = 1;
        foreach (int j in features)
        {
            var key = engine.TensorAdd(engine.TensorMultiplyScalar(group, radix), engine.TensorSliceAxis(codes, 1, j));
            var unique = engine.TensorUniqueWithInfo(key, true, true, false);
            groups = unique.Values.Length;
            group = unique.Inverse is null ? key : unique.Inverse.Cast<T>();
        }

        // A class is consistent when its largest and smallest decisions agree
        var groupIndex = group.Cast<int>();
        var largest = engine.ScatterMax(labels, groupIndex, out _, 0, groups);
        var smallest = engine.TensorNegate(engine.ScatterMax(engine.TensorNegate(labels), groupIndex, out _, 0, groups));
        var consistent = engine.TensorEquals(largest, smallest);
        return engine.TensorCountNonzero(engine.TensorIndexSelect(consistent, groupIndex, 0));
    }

    private HashSet<int> FindReduct(Tensor<T> codes, Tensor<T> labels, int n, int p)
    {
        // Compute full dependency
        var allFeatures = Enumerable.Range(0, p).ToArray();
        double fullDependency = (double)PositiveRegionSize(codes, labels, allFeatures) / n;

        // Greedy forward selection
        var reduct = new HashSet<int>();
        double currentDependency = 0;

        while (currentDependency < fullDependency - 1e-6 && reduct.Count < p)
        {
            int bestFeature = -1;
            double bestIncrease = 0;

            for (int j = 0; j < p; j++)
            {
                if (reduct.Contains(j)) continue;

                var testSet = reduct.Union(new[] { j }).ToArray();
                double testDependency = (double)PositiveRegionSize(codes, labels, testSet) / n;
                double increase = testDependency - currentDependency;

                if (increase > bestIncrease)
                {
                    bestIncrease = increase;
                    bestFeature = j;
                }
            }

            if (bestFeature < 0 || bestIncrease < 1e-6)
                break;

            reduct.Add(bestFeature);
            currentDependency += bestIncrease;
        }

        // Try to remove redundant features
        var reductList = reduct.ToList();
        for (int i = reductList.Count - 1; i >= 0; i--)
        {
            var testSet = reduct.Except(new[] { reductList[i] }).ToArray();
            if (testSet.Length > 0)
            {
                double testDependency = (double)PositiveRegionSize(codes, labels, testSet) / n;
                if (Math.Abs(testDependency - currentDependency) < 1e-6)
                    reduct.Remove(reductList[i]);
            }
        }

        return reduct;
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
            throw new InvalidOperationException("RoughSetSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int[] codes = ArrayPool<int>.Shared.Rent(p * n);
        double[] labels = ArrayPool<double>.Shared.Rent(n);
        double[] degrees = ArrayPool<double>.Shared.Rent(p);
        int[] byDep = ArrayPool<int>.Shared.Rent(p);
        int[] baseGroup = ArrayPool<int>.Shared.Rent(n);
        int[] nextGroup = ArrayPool<int>.Shared.Rent(n);
        long[] keys = ArrayPool<long>.Shared.Rent(n);
        int[] rowIdx = ArrayPool<int>.Shared.Rent(n);
        int[] reduct = ArrayPool<int>.Shared.Rent(p);
        bool[] inReduct = ArrayPool<bool>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double scaleBins = _nBins - 1.0;

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) labels[r] = Math.Round(Unsafe.Add(ref tRef, r));
                for (int j = 0; j < p; j++)
                {
                    double cMin = double.PositiveInfinity, cMax = double.NegativeInfinity;
                    for (int r = 0; r < n; r++)
                    {
                        double v = Unsafe.Add(ref dRef, r * p + j);
                        if (v < cMin) cMin = v;
                        if (v > cMax) cMax = v;
                    }
                    int colOff = j * n;
                    double range = cMax - cMin;
                    if (range > 1e-10)
                    {
                        for (int r = 0; r < n; r++)
                        {
                            int bin = (int)Math.Floor((Unsafe.Add(ref dRef, r * p + j) - cMin) / range * scaleBins);
                            codes[colOff + r] = bin < 0 ? 0 : (bin >= _nBins ? _nBins - 1 : bin);
                        }
                    }
                    else
                    {
                        Array.Clear(codes, colOff, n);
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) labels[r] = Math.Round((double)Unsafe.Add(ref tRef, r));
                for (int j = 0; j < p; j++)
                {
                    double cMin = double.PositiveInfinity, cMax = double.NegativeInfinity;
                    for (int r = 0; r < n; r++)
                    {
                        double v = Unsafe.Add(ref dRef, r * p + j);
                        if (v < cMin) cMin = v;
                        if (v > cMax) cMax = v;
                    }
                    int colOff = j * n;
                    double range = cMax - cMin;
                    if (range > 1e-10)
                    {
                        for (int r = 0; r < n; r++)
                        {
                            float scaled = (Unsafe.Add(ref dRef, r * p + j) - (float)cMin) / (float)range * (float)scaleBins;
                            int bin = (int)Math.Floor(scaled);
                            codes[colOff + r] = bin < 0 ? 0 : (bin >= _nBins ? _nBins - 1 : bin);
                        }
                    }
                    else
                    {
                        Array.Clear(codes, colOff, n);
                    }
                }
            }

            // Single-feature dependency degrees
            Array.Clear(baseGroup, 0, n);
            for (int j = 0; j < p; j++)
            {
                int posSize = RefineAndPositiveRegionSize(baseGroup, codes, j, labels, n, _nBins, keys, rowIdx, nextGroup);
                degrees[j] = (double)posSize / n;
                byDep[j] = j;
            }

            var degVec = new Vector<T>(p);
            var degSpan = degVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(degSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dRef, j) = degrees[j];
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(degSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dRef, j) = (float)degrees[j];
            }
            _dependencyDegrees = degVec;

            Array.Sort(byDep, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = degrees[b].CompareTo(degrees[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            // Full dependency over all p features
            Array.Clear(baseGroup, 0, n);
            int fullPos = 0;
            for (int j = 0; j < p; j++)
            {
                fullPos = RefineAndPositiveRegionSize(baseGroup, codes, j, labels, n, _nBins, keys, rowIdx, nextGroup);
                Array.Copy(nextGroup, baseGroup, n);
            }
            double fullDependency = (double)fullPos / n;

            // Greedy forward selection maintaining incremental baseGroup
            Array.Clear(baseGroup, 0, n);
            Array.Clear(inReduct, 0, p);
            int reductCount = 0;
            double currentDependency = 0.0;

            while (currentDependency < fullDependency - 1e-6 && reductCount < p)
            {
                int bestFeature = -1;
                double bestIncrease = 0.0;

                for (int j = 0; j < p; j++)
                {
                    if (inReduct[j]) continue;
                    int posSize = RefineAndPositiveRegionSize(baseGroup, codes, j, labels, n, _nBins, keys, rowIdx, nextGroup);
                    double increase = (double)posSize / n - currentDependency;
                    if (increase > bestIncrease)
                    {
                        bestIncrease = increase;
                        bestFeature = j;
                    }
                }

                if (bestFeature < 0 || bestIncrease < 1e-6)
                    break;

                RefineAndPositiveRegionSize(baseGroup, codes, bestFeature, labels, n, _nBins, keys, rowIdx, nextGroup);
                Array.Copy(nextGroup, baseGroup, n);
                reduct[reductCount++] = bestFeature;
                inReduct[bestFeature] = true;
                currentDependency += bestIncrease;
            }

            // Backward pruning
            for (int i = reductCount - 1; i >= 0; i--)
            {
                if (reductCount <= 1) break;
                int removedFeat = reduct[i];
                Array.Clear(baseGroup, 0, n);
                int posSize = 0;
                for (int m = 0; m < reductCount; m++)
                {
                    if (m == i) continue;
                    posSize = RefineAndPositiveRegionSize(baseGroup, codes, reduct[m], labels, n, _nBins, keys, rowIdx, nextGroup);
                    Array.Copy(nextGroup, baseGroup, n);
                }

                double testDep = (double)posSize / n;
                if (Math.Abs(testDep - currentDependency) < 1e-6)
                {
                    inReduct[removedFeat] = false;
                    for (int m = i + 1; m < reductCount; m++)
                        reduct[m - 1] = reduct[m];
                    reductCount--;
                }
            }

            // Adjust size to _maxFeatures
            if (reductCount < _maxFeatures)
            {
                for (int i = 0; i < p && reductCount < _maxFeatures; i++)
                {
                    int j = byDep[i];
                    if (!inReduct[j])
                    {
                        inReduct[j] = true;
                        reduct[reductCount++] = j;
                    }
                }
                var selected = new int[reductCount];
                Array.Copy(reduct, selected, reductCount);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            else if (reductCount > _maxFeatures)
            {
                var selected = new int[_maxFeatures];
                int w = 0;
                for (int i = 0; i < p && w < _maxFeatures; i++)
                {
                    int j = byDep[i];
                    if (inReduct[j]) selected[w++] = j;
                }
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            else
            {
                var selected = new int[reductCount];
                Array.Copy(reduct, selected, reductCount);
                Array.Sort(selected);
                _selectedIndices = selected;
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(codes);
            ArrayPool<double>.Shared.Return(labels);
            ArrayPool<double>.Shared.Return(degrees);
            ArrayPool<int>.Shared.Return(byDep);
            ArrayPool<int>.Shared.Return(baseGroup);
            ArrayPool<int>.Shared.Return(nextGroup);
            ArrayPool<long>.Shared.Return(keys);
            ArrayPool<int>.Shared.Return(rowIdx);
            ArrayPool<int>.Shared.Return(reduct);
            ArrayPool<bool>.Shared.Return(inReduct);
        }
    }

    private static int RefineAndPositiveRegionSize(
        int[] baseGroup, int[] codes, int feature, double[] labels, int n, int nBins,
        long[] keys, int[] rowIdx, int[] outGroup)
    {
        int colOff = feature * n;
        for (int r = 0; r < n; r++)
        {
            keys[r] = (long)baseGroup[r] * nBins + codes[colOff + r];
            rowIdx[r] = r;
        }

        Array.Sort(rowIdx, 0, n, Comparer<int>.Create((a, b) => keys[a].CompareTo(keys[b])));

        int posCount = 0;
        int groupId = 0;
        int start = 0;
        while (start < n)
        {
            long k = keys[rowIdx[start]];
            double firstLabel = labels[rowIdx[start]];
            bool consistent = true;
            int end = start;
            while (end < n && keys[rowIdx[end]] == k)
            {
                int r = rowIdx[end];
                outGroup[r] = groupId;
                if (labels[r] != firstLabel) consistent = false;
                end++;
            }
            if (consistent) posCount += (end - start);
            groupId++;
            start = end;
        }

        return posCount;
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("RoughSetSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RoughSetSelector has not been fitted.");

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
