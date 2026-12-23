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
/// Tree-based feature importance using random forest mean decrease impurity.
/// </summary>
/// <remarks>
/// <para>
/// Tree-based importance measures the average reduction in impurity (Gini or entropy)
/// achieved by splits on each feature across all trees in a random forest. Features
/// that are used for impactful splits get higher importance scores.
/// </para>
/// <para><b>For Beginners:</b> Random forests build many decision trees, and each tree
/// splits the data at various points. When a feature is used for a split, it reduces
/// the "messiness" (impurity) of the data. Features that consistently help clean up
/// the mess get high importance scores.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TreeBasedImportance<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nTrees;
    private readonly int _maxDepth;
    private readonly int _minSamplesPerLeaf;
    private readonly int? _randomState;

    private Vector<T>? _importances;
    private Vector<T>? _importanceStds;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NTrees => _nTrees;
    public Vector<T>? Importances => _importances;
    public Vector<T>? ImportanceStds => _importanceStds;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TreeBasedImportance(
        int nFeaturesToSelect = 10,
        int nTrees = 100,
        int maxDepth = 5,
        int minSamplesPerLeaf = 5,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nTrees = nTrees;
        _maxDepth = maxDepth;
        _minSamplesPerLeaf = minSamplesPerLeaf;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "TreeBasedImportance requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 && _nTrees > 0 &&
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

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        T floor = PreprocessingTensorOps.Tolerance<T>(1e-10);

        // Class one-hot of the rounded target for the Gini splits
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        var classOneHot = PreprocessingTensorOps.ClassOneHot<T>(classIndex, classes.Length);

        // Build forest and collect normalized importances per tree
        var treeImportances = new Tensor<T>[_nTrees];
        for (int t = 0; t < _nTrees; t++)
        {
            // Bootstrap sample
            var sampleIndices = new int[n];
            for (int i = 0; i < n; i++)
                sampleIndices[i] = random.Next(n);

            // Feature importance from this tree
            var splitFeatures = new List<int>();
            var splitGains = new List<Tensor<T>>();
            BuildTree(X, classOneHot, sampleIndices, splitFeatures, splitGains, 0, random);
            var featureImportance = FeatureScoringTensorOps.ScatterAdd(splitFeatures, splitGains, p);

            // Normalize and store
            T totalImportance = engine.TensorSum(featureImportance);
            treeImportances[t] = engine.Reshape(PreprocessingTensorOps.IsAbove(totalImportance, floor)
                ? engine.TensorDivideScalar(featureImportance, totalImportance)
                : new Tensor<T>(new[] { p }), new[] { 1, p });
        }

        // Compute mean and (population) std of importances across trees
        // (no trees: 0 / 0, i.e. NaN, as the plain sums give)
        Tensor<T> importances;
        if (_nTrees > 0)
        {
            var stacked = engine.TensorConcatenate(treeImportances, 0);
            importances = engine.ReduceMean(stacked, new[] { 0 }, false);
            // Two-pass: E[x^2] - E[x]^2 cancels to a tiny negative value (sqrt gives NaN) when the trees agree
            _importanceStds = FeatureScoringTensorOps.ColumnStd(stacked).ToVector();
        }
        else
        {
            importances = PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(double.NaN));
            _importanceStds = importances.ToVector();
        }

        _importances = importances.ToVector();

        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(importances, numToSelect);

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

        int nTrees = _nTrees;
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] uniqueBuf = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] perTree = ArrayPool<double>.Shared.Rent(nTrees * p);
        double[] treeImp = ArrayPool<double>.Shared.Rent(p);
        double[] meanImp = ArrayPool<double>.Shared.Rent(p);
        double[] stdImp = ArrayPool<double>.Shared.Rent(p);
        int[] sampleIndices = ArrayPool<int>.Shared.Rent(n);
        int[] featKeys = ArrayPool<int>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);
        double[] colVals = ArrayPool<double>.Shared.Rent(n);
        int[] perm = ArrayPool<int>.Shared.Rent(n);

        try
        {
            Array.Clear(meanImp, 0, p);
            Array.Clear(stdImp, 0, p);

            for (int i = 0; i < n; i++)
            {
                double tv = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
                int lbl = (int)Math.Round(tv);
                rawLabels[i] = lbl;
                uniqueBuf[i] = lbl;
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

                for (int t = 0; t < nTrees; t++)
                {
                    for (int i = 0; i < n; i++)
                        sampleIndices[i] = random.Next(n);

                    Array.Clear(treeImp, 0, p);
                    BuildTreeDirect(
                        xCols, classIndex, n, p, numClasses, sampleIndices, n, 0, random,
                        treeImp, featKeys, featOrder, colVals, perm, totalCls, leftCls,
                        featKeyComparer, colValComparer);

                    double totalImp = 0.0;
                    for (int j = 0; j < p; j++)
                        totalImp += treeImp[j];

                    int tOff = t * p;
                    if (totalImp > 1e-10)
                    {
                        double invTotal = 1.0 / totalImp;
                        for (int j = 0; j < p; j++)
                        {
                            double norm = treeImp[j] * invTotal;
                            perTree[tOff + j] = norm;
                            meanImp[j] += norm;
                        }
                    }
                    else
                    {
                        Array.Clear(perTree, tOff, p);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(totalCls);
                ArrayPool<int>.Shared.Return(leftCls);
            }

            double invTrees = 1.0 / nTrees;
            for (int j = 0; j < p; j++)
                meanImp[j] *= invTrees;

            for (int t = 0; t < nTrees; t++)
            {
                int tOff = t * p;
                for (int j = 0; j < p; j++)
                {
                    double diff = perTree[tOff + j] - meanImp[j];
                    stdImp[j] += diff * diff;
                }
            }
            for (int j = 0; j < p; j++)
                stdImp[j] = Math.Sqrt(stdImp[j] * invTrees);

            var impVec = new Vector<T>(p);
            var stdVec = new Vector<T>(p);
            var impSpan = impVec.AsWritableSpan();
            var stdSpan = stdVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dImp = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(impSpan));
                ref double dStd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stdSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref dImp, j) = meanImp[j];
                    Unsafe.Add(ref dStd, j) = stdImp[j];
                }
            }
            else
            {
                ref float fImp = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(impSpan));
                ref float fStd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stdSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref fImp, j) = (float)meanImp[j];
                    Unsafe.Add(ref fStd, j) = (float)stdImp[j];
                }
            }
            _importances = impVec;
            _importanceStds = stdVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) featOrder[j] = j;
            Array.Sort(featOrder, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
            {
                int cmp = meanImp[bIdx].CompareTo(meanImp[aIdx]);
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
            ArrayPool<double>.Shared.Return(perTree);
            ArrayPool<double>.Shared.Return(treeImp);
            ArrayPool<double>.Shared.Return(meanImp);
            ArrayPool<double>.Shared.Return(stdImp);
            ArrayPool<int>.Shared.Return(sampleIndices);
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
        double[] treeImp,
        int[] featKeys,
        int[] featOrder,
        double[] colVals,
        int[] perm,
        int[] totalCls,
        int[] leftCls,
        IComparer<int> featKeyComparer,
        IComparer<int> colValComparer)
    {
        if (depth >= _maxDepth || m < _minSamplesPerLeaf * 2)
            return;

        int nTry = Math.Max(1, (int)Math.Sqrt(p));
        for (int j = 0; j < p; j++)
        {
            featKeys[j] = random.Next();
            featOrder[j] = j;
        }
        Array.Sort(featOrder, 0, p, featKeyComparer);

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

        int[] candidateFeatures = ArrayPool<int>.Shared.Rent(nTry);
        try
        {
            for (int fi = 0; fi < nTry; fi++)
                candidateFeatures[fi] = featOrder[fi];

            int bestFeatIdx = -1;
            double bestThreshold = 0.0;
            double bestGain = 0.0;
            int minLeaf = _minSamplesPerLeaf;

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
            treeImp[bestFeat] += bestGain * m;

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
                    treeImp, featKeys, featOrder, colVals, perm, totalCls, leftCls, featKeyComparer, colValComparer);
                BuildTreeDirect(xCols, classIndex, n, p, numClasses, rightIndices, rightCount, depth + 1, random,
                    treeImp, featKeys, featOrder, colVals, perm, totalCls, leftCls, featKeyComparer, colValComparer);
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

    private void BuildTree(Tensor<T> data, Tensor<T> classOneHot, int[] sampleIndices,
        List<int> splitFeatures, List<Tensor<T>> splitGains, int depth, Random random)
    {
        if (depth >= _maxDepth || sampleIndices.Length < _minSamplesPerLeaf * 2)
            return;

        var engine = Engine;
        int n = sampleIndices.Length;
        int p = data.Shape[1];

        // Random feature subset (sqrt(p) features)
        int nFeaturesToTry = Math.Max(1, (int)Math.Sqrt(p));
        var featureSubset = Enumerable.Range(0, p)
            .OrderBy(_ => random.Next())
            .Take(nFeaturesToTry)
            .ToArray();

        // Find best split (Gini decrease)
        var rows = new Tensor<int>(sampleIndices, new[] { n });
        var nodeClasses = engine.TensorIndexSelect(classOneHot, rows, 0);
        T parentGini = FeatureScoringTensorOps.GiniImpurity(nodeClasses);
        var nodeX = engine.TensorIndexSelect(engine.TensorIndexSelect(data, rows, 0),
            new Tensor<int>(featureSubset, new[] { featureSubset.Length }), 1);
        if (!FeatureScoringTensorOps.TryBestSplit(nodeX, nodeClasses, SplitCriterion.Gini, parentGini, _minSamplesPerLeaf,
            out int bestColumn, out T bestThreshold, out var bestGain))
            return;

        // Record importance as weighted impurity decrease
        splitFeatures.Add(featureSubset[bestColumn]);
        splitGains.Add(engine.TensorMultiplyScalar(bestGain, NumOps.FromDouble(n)));

        // Recursively build subtrees
        FeatureScoringTensorOps.PartitionRows(PreprocessingTensorOps.ColumnVector(nodeX, bestColumn), bestThreshold,
            sampleIndices, out var leftSplit, out var rightSplit);

        BuildTree(data, classOneHot, leftSplit, splitFeatures, splitGains, depth + 1, random);
        BuildTree(data, classOneHot, rightSplit, splitFeatures, splitGains, depth + 1, random);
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
            throw new InvalidOperationException("TreeBasedImportance has not been fitted.");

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
        throw new NotSupportedException("TreeBasedImportance does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TreeBasedImportance has not been fitted.");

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
