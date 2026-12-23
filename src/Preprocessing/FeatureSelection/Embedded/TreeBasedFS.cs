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

namespace AiDotNet.Preprocessing.FeatureSelection.Embedded;

/// <summary>
/// Tree-Based Feature Selection using decision tree splits.
/// </summary>
/// <remarks>
/// <para>
/// Builds a simple decision tree and measures feature importance by how much
/// each feature improves predictions when used for splitting. Features that
/// create better splits are considered more important.
/// </para>
/// <para><b>For Beginners:</b> Decision trees ask questions like "is feature X
/// greater than value V?" to split data. Features that lead to purer groups
/// (where samples in each group are mostly the same class) are more important.
/// This method finds which features make the best splitting questions.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TreeBasedFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _maxDepth;
    private readonly int _minSamplesLeaf;
    private readonly int? _randomState;

    private Vector<T>? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int MaxDepth => _maxDepth;
    public Vector<T>? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TreeBasedFS(
        int nFeaturesToSelect = 10,
        int maxDepth = 5,
        int minSamplesLeaf = 5,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (maxDepth < 1)
            throw new ArgumentException("Max depth must be at least 1.", nameof(maxDepth));
        if (minSamplesLeaf < 1)
            throw new ArgumentException("Min samples per leaf must be at least 1.", nameof(minSamplesLeaf));

        _nFeaturesToSelect = nFeaturesToSelect;
        _maxDepth = maxDepth;
        _minSamplesLeaf = minSamplesLeaf;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "TreeBasedFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
            FitDirectCpu(data, target, n, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Class one-hot of the rounded target for the Gini splits
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        var classOneHot = PreprocessingTensorOps.ClassOneHot<T>(classIndex, classes.Length);
        var X = Tensor<T>.FromMatrix(data);

        // Build tree and accumulate importances
        var splitFeatures = new List<int>();
        var splitGains = new List<Tensor<T>>();
        BuildTree(X, classOneHot, Enumerable.Range(0, n).ToArray(), 0, random, splitFeatures, splitGains);
        var featureImportances = FeatureScoringTensorOps.ScatterAdd(splitFeatures, splitGains, p);

        // Normalize importances
        T totalImportance = Engine.TensorSum(featureImportances);
        if (PreprocessingTensorOps.IsAbove(totalImportance, PreprocessingTensorOps.Tolerance<T>(1e-10)))
            featureImportances = Engine.TensorDivideScalar(featureImportances, totalImportance);
        _featureImportances = featureImportances.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(featureImportances, numToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] uniqueBuf = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        int[] rootIndices = ArrayPool<int>.Shared.Rent(n);
        int[] featKeys = ArrayPool<int>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);
        double[] colVals = ArrayPool<double>.Shared.Rent(n);
        int[] perm = ArrayPool<int>.Shared.Rent(n);

        try
        {
            Array.Clear(importances, 0, p);
            for (int i = 0; i < n; i++)
            {
                double tv = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                int lbl = (int)Math.Round(tv);
                rawLabels[i] = lbl;
                uniqueBuf[i] = lbl;
                rootIndices[i] = i;
            }
            Array.Sort(uniqueBuf, 0, n);
            int numClasses = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || uniqueBuf[i] != uniqueBuf[i - 1])
                    uniqueBuf[numClasses++] = uniqueBuf[i];
            }
            for (int i = 0; i < n; i++)
                classIndex[i] = Array.BinarySearch(uniqueBuf, 0, numClasses, rawLabels[i]);

            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                        xCols[colOff + i] = Unsafe.Add(ref dData, i * p + j);
                }
                else
                {
                    for (int i = 0; i < n; i++)
                        xCols[colOff + i] = Unsafe.Add(ref fData, i * p + j);
                }
            }

            int[] totalCls = ArrayPool<int>.Shared.Rent(Math.Max(1, numClasses));
            int[] leftCls = ArrayPool<int>.Shared.Rent(Math.Max(1, numClasses));
            try
            {
                var featKeyComparer = Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = featKeys[aIdx].CompareTo(featKeys[bIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                });

                var colValComparer = Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = colVals[aIdx].CompareTo(colVals[bIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                });

                BuildTreeDirect(
                    xCols, classIndex, n, p, numClasses, rootIndices, n, 0, random,
                    importances, featKeys, featOrder, colVals, perm, totalCls, leftCls,
                    featKeyComparer, colValComparer);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(totalCls);
                ArrayPool<int>.Shared.Return(leftCls);
            }

            double totalImp = 0.0;
            for (int j = 0; j < p; j++)
                totalImp += importances[j];
            if (totalImp > 1e-10)
            {
                double invTotal = 1.0 / totalImp;
                for (int j = 0; j < p; j++)
                    importances[j] *= invTotal;
            }

            var impVec = new Vector<T>(p);
            var impSpan = impVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = importances[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)importances[j];
            }
            _featureImportances = impVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) featOrder[j] = j;
            Array.Sort(featOrder, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
            {
                int cmp = importances[bIdx].CompareTo(importances[aIdx]);
                return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
            }));
            var selected = new int[numToSelect];
            Array.Copy(featOrder, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;

            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(uniqueBuf);
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<int>.Shared.Return(rootIndices);
            ArrayPool<int>.Shared.Return(featKeys);
            ArrayPool<int>.Shared.Return(featOrder);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(perm);
        }
    }

    private void BuildTreeDirect(
        double[] xCols,
        int[] classIndex,
        int n,
        int p,
        int numClasses,
        int[] indices,
        int m,
        int depth,
        Random random,
        double[] importances,
        int[] featKeys,
        int[] featOrder,
        double[] colVals,
        int[] perm,
        int[] totalCls,
        int[] leftCls,
        IComparer<int> featKeyComparer,
        IComparer<int> colValComparer)
    {
        if (m < _minSamplesLeaf * 2 || depth >= _maxDepth)
            return;

        Array.Clear(totalCls, 0, numClasses);
        for (int i = 0; i < m; i++)
            totalCls[classIndex[indices[i]]]++;

        double invM = 1.0 / m;
        double parentSumSq = 0.0;
        for (int c = 0; c < numClasses; c++)
        {
            double pr = totalCls[c] * invM;
            parentSumSq += pr * pr;
        }
        double parentGini = 1.0 - parentSumSq;

        int nTry = Math.Max(1, (int)Math.Sqrt(p));
        for (int j = 0; j < p; j++)
        {
            featKeys[j] = random.Next();
            featOrder[j] = j;
        }
        Array.Sort(featOrder, 0, p, featKeyComparer);

        int[] candidateFeatures = ArrayPool<int>.Shared.Rent(nTry);
        try
        {
            for (int fi = 0; fi < nTry; fi++)
                candidateFeatures[fi] = featOrder[fi];

            int bestFeatIdx = -1;
            double bestThreshold = 0.0;
            double bestGain = 0.0;
            int minLeaf = _minSamplesLeaf;

            for (int fi = 0; fi < nTry; fi++)
            {
                int colOff = candidateFeatures[fi] * n;
                for (int i = 0; i < m; i++)
                {
                    colVals[i] = xCols[colOff + indices[i]];
                    perm[i] = i;
                }
                Array.Sort(perm, 0, m, colValComparer);

                Array.Clear(leftCls, 0, numClasses);
                int splits = m - 1;
                for (int pos = 0; pos < splits; pos++)
                {
                    int cls = classIndex[indices[perm[pos]]];
                    leftCls[cls]++;

                    int leftN = pos + 1;
                    int rightN = m - leftN;
                    if (leftN < minLeaf || rightN < minLeaf) continue;

                    double vLo = colVals[perm[pos]];
                    double vHi = colVals[perm[pos + 1]];
                    if (!(vHi > vLo)) continue;

                    double invL = 1.0 / leftN;
                    double invR = 1.0 / rightN;
                    double lSq = 0.0;
                    double rSq = 0.0;
                    for (int c = 0; c < numClasses; c++)
                    {
                        double lp = leftCls[c] * invL;
                        double rp = (totalCls[c] - leftCls[c]) * invR;
                        lSq += lp * lp;
                        rSq += rp * rp;
                    }
                    double weighted = ((1.0 - lSq) * leftN + (1.0 - rSq) * rightN) * invM;
                    double gain = parentGini - weighted;
                    if (gain > bestGain)
                    {
                        bestGain = gain;
                        bestFeatIdx = fi;
                        bestThreshold = 0.5 * (vLo + vHi);
                    }
                }
            }

            if (bestFeatIdx < 0 || !(bestGain > 0.0))
                return;

            int bestFeat = candidateFeatures[bestFeatIdx];
            importances[bestFeat] += bestGain * m;

            int bestColOff = bestFeat * n;
            int leftCount = 0;
            for (int i = 0; i < m; i++)
            {
                if (!(xCols[bestColOff + indices[i]] > bestThreshold))
                    leftCount++;
            }
            int rightCount = m - leftCount;
            if (leftCount == 0 || rightCount == 0)
                return;

            int[] leftIndices = ArrayPool<int>.Shared.Rent(leftCount);
            int[] rightIndices = ArrayPool<int>.Shared.Rent(rightCount);
            try
            {
                int li = 0;
                int ri = 0;
                for (int i = 0; i < m; i++)
                {
                    int row = indices[i];
                    if (!(xCols[bestColOff + row] > bestThreshold))
                        leftIndices[li++] = row;
                    else
                        rightIndices[ri++] = row;
                }

                BuildTreeDirect(xCols, classIndex, n, p, numClasses, leftIndices, leftCount, depth + 1, random,
                    importances, featKeys, featOrder, colVals, perm, totalCls, leftCls, featKeyComparer, colValComparer);
                BuildTreeDirect(xCols, classIndex, n, p, numClasses, rightIndices, rightCount, depth + 1, random,
                    importances, featKeys, featOrder, colVals, perm, totalCls, leftCls, featKeyComparer, colValComparer);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(leftIndices);
                ArrayPool<int>.Shared.Return(rightIndices);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(candidateFeatures);
        }
    }

    private void BuildTree(Tensor<T> data, Tensor<T> classOneHot, int[] indices, int depth, Random random,
        List<int> splitFeatures, List<Tensor<T>> splitGains)
    {
        if (indices.Length < _minSamplesLeaf * 2 || depth >= _maxDepth)
            return;

        var engine = Engine;
        int p = data.Shape[1];
        var rows = new Tensor<int>(indices, new[] { indices.Length });
        var nodeClasses = engine.TensorIndexSelect(classOneHot, rows, 0);
        T parentImpurity = FeatureScoringTensorOps.GiniImpurity(nodeClasses);

        // Sample a subset of features
        int nTry = Math.Max(1, (int)Math.Sqrt(p));
        var candidateFeatures = Enumerable.Range(0, p)
            .OrderBy(_ => random.Next())
            .Take(nTry)
            .ToArray();

        // Find best split (Gini decrease) over every boundary between consecutive distinct values
        var nodeX = engine.TensorIndexSelect(engine.TensorIndexSelect(data, rows, 0),
            new Tensor<int>(candidateFeatures, new[] { candidateFeatures.Length }), 1);
        if (!FeatureScoringTensorOps.TryBestSplit(nodeX, nodeClasses, SplitCriterion.Gini, parentImpurity, _minSamplesLeaf,
            out int bestColumn, out T bestThreshold, out var bestGain))
            return;

        splitFeatures.Add(candidateFeatures[bestColumn]);
        splitGains.Add(engine.TensorMultiplyScalar(bestGain, NumOps.FromDouble(indices.Length)));

        FeatureScoringTensorOps.PartitionRows(PreprocessingTensorOps.ColumnVector(nodeX, bestColumn), bestThreshold,
            indices, out var left, out var right);

        BuildTree(data, classOneHot, left, depth + 1, random, splitFeatures, splitGains);
        BuildTree(data, classOneHot, right, depth + 1, random, splitFeatures, splitGains);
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
            throw new InvalidOperationException("TreeBasedFS has not been fitted.");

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
        throw new NotSupportedException("TreeBasedFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TreeBasedFS has not been fitted.");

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
