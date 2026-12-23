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
/// Random Forest feature importance for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Builds a simplified random forest and measures feature importance based on
/// how much each feature contributes to reducing prediction error (Gini importance
/// or permutation importance).
/// </para>
/// <para><b>For Beginners:</b> Random forests are ensembles of decision trees.
/// When building each tree, features that better split the data are used more
/// often and at higher positions. Feature importance is measured by how much
/// each feature helps reduce errors across all trees.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RandomForestImportance<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nTrees;
    private readonly int _maxDepth;
    private readonly int _minSamplesLeaf;
    private readonly int? _randomState;

    private Vector<T>? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NTrees => _nTrees;
    public Vector<T>? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public RandomForestImportance(
        int nFeaturesToSelect = 10,
        int nTrees = 100,
        int maxDepth = 5,
        int minSamplesLeaf = 5,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nTrees < 1)
            throw new ArgumentException("Number of trees must be at least 1.", nameof(nTrees));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nTrees = nTrees;
        _maxDepth = maxDepth;
        _minSamplesLeaf = minSamplesLeaf;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "RandomForestImportance requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        T treeCount = NumOps.FromDouble(_nTrees);
        var featureImportances = new Tensor<T>(new[] { p });

        // Build trees and accumulate importances
        for (int t = 0; t < _nTrees; t++)
        {
            // Bootstrap sample
            var sampleIndices = new int[n];
            for (int i = 0; i < n; i++)
                sampleIndices[i] = rand.Next(n);

            // Random feature subset
            int nFeaturesToConsider = (int)Math.Sqrt(p);
            var featureSubset = Enumerable.Range(0, p)
                .OrderBy(_ => rand.NextDouble())
                .Take(nFeaturesToConsider)
                .ToArray();

            // Build tree and get importances
            var splitFeatures = new List<int>();
            var splitGains = new List<Tensor<T>>();
            BuildTree(X, y, sampleIndices, featureSubset, 0, splitFeatures, splitGains);
            var treeImportances = FeatureScoringTensorOps.ScatterAdd(splitFeatures, splitGains, p);

            featureImportances = engine.TensorAdd(featureImportances, engine.TensorDivideScalar(treeImportances, treeCount));
        }

        // Normalize importances
        T totalImportance = engine.TensorSum(featureImportances);
        if (PreprocessingTensorOps.IsAbove(totalImportance, NumOps.Zero))
            featureImportances = engine.TensorDivideScalar(featureImportances, totalImportance);
        _featureImportances = featureImportances.ToVector();

        // Select top features
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(featureImportances, nToSelect);

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        int nFeat = (int)Math.Sqrt(p);
        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] yArr = ArrayPool<double>.Shared.Rent(n);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        double[] treeImp = ArrayPool<double>.Shared.Rent(p);
        int[] sampleIndices = ArrayPool<int>.Shared.Rent(n);
        double[] featKeys = ArrayPool<double>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);
        int[] featureSubset = ArrayPool<int>.Shared.Rent(Math.Max(1, nFeat));
        double[] colVals = ArrayPool<double>.Shared.Rent(n);
        int[] perm = ArrayPool<int>.Shared.Rent(n);

        try
        {
            Array.Clear(importances, 0, p);
            for (int i = 0; i < n; i++)
                yArr[i] = isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);

            // Column-major copy for fast split scans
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

            double invTrees = 1.0 / _nTrees;
            for (int t = 0; t < _nTrees; t++)
            {
                for (int i = 0; i < n; i++)
                    sampleIndices[i] = rand.Next(n);

                for (int j = 0; j < p; j++)
                {
                    featKeys[j] = rand.NextDouble();
                    featOrder[j] = j;
                }
                Array.Sort(featOrder, 0, p, featKeyComparer);
                for (int j = 0; j < nFeat; j++)
                    featureSubset[j] = featOrder[j];

                Array.Clear(treeImp, 0, p);
                BuildTreeDirect(xCols, yArr, n, sampleIndices, n, featureSubset, nFeat, 0, treeImp, colVals, perm, colValComparer);

                for (int j = 0; j < p; j++)
                    importances[j] += treeImp[j] * invTrees;
            }

            double totalImp = 0.0;
            for (int j = 0; j < p; j++)
                totalImp += importances[j];
            if (totalImp > 0.0)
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

            int nToSelect = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) featOrder[j] = j;
            Array.Sort(featOrder, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
            {
                int cmp = importances[bIdx].CompareTo(importances[aIdx]);
                return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
            }));
            var selected = new int[nToSelect];
            Array.Copy(featOrder, 0, selected, 0, nToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yArr);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<double>.Shared.Return(treeImp);
            ArrayPool<int>.Shared.Return(sampleIndices);
            ArrayPool<double>.Shared.Return(featKeys);
            ArrayPool<int>.Shared.Return(featOrder);
            ArrayPool<int>.Shared.Return(featureSubset);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(perm);
        }
    }

    private void BuildTreeDirect(
        double[] xCols,
        double[] yArr,
        int n,
        int[] indices,
        int m,
        int[] features,
        int nFeat,
        int depth,
        double[] treeImp,
        double[] colVals,
        int[] perm,
        IComparer<int> colValComparer)
    {
        if (depth >= _maxDepth || m < 2 * _minSamplesLeaf || nFeat == 0)
            return;

        double totalSum = 0.0;
        double totalSq = 0.0;
        for (int i = 0; i < m; i++)
        {
            double yv = yArr[indices[i]];
            totalSum += yv;
            totalSq += yv * yv;
        }
        double meanY = totalSum / m;
        double currentVar = 0.0;
        for (int i = 0; i < m; i++)
        {
            double d = yArr[indices[i]] - meanY;
            currentVar += d * d;
        }

        if (currentVar < 1e-10)
            return;

        int bestFeatIdx = -1;
        double bestThreshold = 0.0;
        double bestGain = 0.0;
        int minLeaf = _minSamplesLeaf;

        for (int fi = 0; fi < nFeat; fi++)
        {
            int colOff = features[fi] * n;
            for (int i = 0; i < m; i++)
            {
                colVals[i] = xCols[colOff + indices[i]];
                perm[i] = i;
            }
            Array.Sort(perm, 0, m, colValComparer);

            double leftSum = 0.0;
            double leftSq = 0.0;
            int splits = m - 1;
            for (int pos = 0; pos < splits; pos++)
            {
                double yv = yArr[indices[perm[pos]]];
                leftSum += yv;
                leftSq += yv * yv;

                int leftN = pos + 1;
                int rightN = m - leftN;
                if (leftN < minLeaf || rightN < minLeaf) continue;

                double vLo = colVals[perm[pos]];
                double vHi = colVals[perm[pos + 1]];
                if (!(vHi > vLo)) continue;

                double rightSum = totalSum - leftSum;
                double rightSq = totalSq - leftSq;
                double leftSse = leftSq - (leftSum * leftSum) / leftN;
                double rightSse = rightSq - (rightSum * rightSum) / rightN;
                double gain = currentVar - (leftSse + rightSse);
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

        int bestFeat = features[bestFeatIdx];
        treeImp[bestFeat] += bestGain;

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

            BuildTreeDirect(xCols, yArr, n, leftIndices, leftCount, features, nFeat, depth + 1, treeImp, colVals, perm, colValComparer);
            BuildTreeDirect(xCols, yArr, n, rightIndices, rightCount, features, nFeat, depth + 1, treeImp, colVals, perm, colValComparer);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(leftIndices);
            ArrayPool<int>.Shared.Return(rightIndices);
        }
    }

    private void BuildTree(Tensor<T> X, Tensor<T> y, int[] indices, int[] features, int depth,
        List<int> splitFeatures, List<Tensor<T>> splitGains)
    {
        if (depth >= _maxDepth || indices.Length < 2 * _minSamplesLeaf)
            return;

        // Compute current variance (or impurity)
        var engine = Engine;
        var rows = new Tensor<int>(indices, new[] { indices.Length });
        var nodeY = engine.TensorIndexSelect(y, rows, 0);
        T currentVar = FeatureScoringTensorOps.SumSquaredDeviations(nodeY);

        if (PreprocessingTensorOps.IsBelow(currentVar, PreprocessingTensorOps.Tolerance<T>(1e-10)))
            return;

        // Find best split (variance reduction)
        var nodeX = engine.TensorIndexSelect(engine.TensorIndexSelect(X, rows, 0),
            new Tensor<int>(features, new[] { features.Length }), 1);
        if (!FeatureScoringTensorOps.TryBestSplit(nodeX, nodeY, SplitCriterion.SumOfSquares, currentVar, _minSamplesLeaf,
            out int bestColumn, out T bestThreshold, out var bestGain))
            return;

        splitFeatures.Add(features[bestColumn]);
        splitGains.Add(bestGain);

        FeatureScoringTensorOps.PartitionRows(PreprocessingTensorOps.ColumnVector(nodeX, bestColumn), bestThreshold,
            indices, out var leftIndices, out var rightIndices);

        // Recurse
        BuildTree(X, y, leftIndices, features, depth + 1, splitFeatures, splitGains);
        BuildTree(X, y, rightIndices, features, depth + 1, splitFeatures, splitGains);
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
            throw new InvalidOperationException("RandomForestImportance has not been fitted.");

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
        throw new NotSupportedException("RandomForestImportance does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RandomForestImportance has not been fitted.");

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
