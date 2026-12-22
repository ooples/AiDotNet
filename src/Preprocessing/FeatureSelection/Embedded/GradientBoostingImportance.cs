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
/// Gradient Boosting-based feature importance using iterative boosting.
/// </summary>
/// <remarks>
/// <para>
/// Gradient Boosting importance measures how often each feature is used for splits
/// and how much those splits contribute to model improvement across all boosting
/// rounds. Features that are frequently used for impactful splits score higher.
/// </para>
/// <para><b>For Beginners:</b> Gradient Boosting builds trees sequentially, where
/// each tree tries to fix the errors of previous trees. The features that help the
/// most in reducing these errors across all trees are considered important.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GradientBoostingImportance<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nEstimators;
    private readonly int _maxDepth;
    private readonly double _learningRate;
    private readonly int? _randomState;

    private Vector<T>? _importances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NEstimators => _nEstimators;
    public double LearningRate => _learningRate;
    public Vector<T>? Importances => _importances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GradientBoostingImportance(
        int nFeaturesToSelect = 10,
        int nEstimators = 100,
        int maxDepth = 3,
        double learningRate = 0.1,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nEstimators = nEstimators;
        _maxDepth = maxDepth;
        _learningRate = learningRate;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GradientBoostingImportance requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        T learningRate = NumOps.FromDouble(_learningRate);
        T floor = PreprocessingTensorOps.Tolerance<T>(1e-10);

        // Initialize importances
        var importances = new Tensor<T>(new[] { p });

        // Initialize predictions with mean
        var predictions = PreprocessingTensorOps.Filled(new[] { n }, engine.TensorMean(y));

        // Boosting rounds
        for (int round = 0; round < _nEstimators; round++)
        {
            // Compute residuals (negative gradient for squared loss)
            var residuals = engine.TensorSubtract(y, predictions);

            // Fit tree to residuals and collect importance
            var treePredictions = BuildRegressionTree(X, residuals, n, p, random, out var treeImportance);

            // Update predictions
            predictions = engine.TensorAdd(predictions, engine.TensorMultiplyScalar(treePredictions, learningRate));

            // Accumulate importance
            T totalImp = engine.TensorSum(treeImportance);
            if (PreprocessingTensorOps.IsAbove(totalImp, floor))
                importances = engine.TensorAdd(importances, engine.TensorDivideScalar(treeImportance, totalImp));
        }

        // Normalize final importances
        T total = engine.TensorSum(importances);
        if (PreprocessingTensorOps.IsAbove(total, floor))
            importances = engine.TensorDivideScalar(importances, total);
        _importances = importances.ToVector();

        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(importances, numToSelect);

        IsFitted = true;
    }

    private Tensor<T> BuildRegressionTree(Tensor<T> data, Tensor<T> residuals, int n, int p,
        Random random, out Tensor<T> importance)
    {
        var leafOf = new int[n];
        var leafMeans = new List<Tensor<T>>();
        var splitFeatures = new List<int>();
        var splitGains = new List<Tensor<T>>();

        BuildNode(data, residuals, Enumerable.Range(0, n).ToArray(), leafOf, leafMeans, splitFeatures, splitGains, 0, random);

        importance = FeatureScoringTensorOps.ScatterAdd(splitFeatures, splitGains, p);
        if (leafMeans.Count == 0)
            return new Tensor<T>(new[] { n });

        // Every row predicts the mean residual of its leaf
        return Engine.TensorIndexSelect(Engine.TensorConcatenate(leafMeans.ToArray(), 0), new Tensor<int>(leafOf, new[] { n }), 0);
    }

    private void BuildNode(Tensor<T> data, Tensor<T> residuals, int[] indices, int[] leafOf, List<Tensor<T>> leafMeans,
        List<int> splitFeatures, List<Tensor<T>> splitGains, int depth, Random random)
    {
        var engine = Engine;
        var rows = new Tensor<int>(indices, new[] { indices.Length });
        var nodeResiduals = engine.TensorIndexSelect(residuals, rows, 0);

        if (depth >= _maxDepth || indices.Length < 4)
        {
            // Leaf: predict mean residual
            AddLeaf(nodeResiduals, indices, leafOf, leafMeans);
            return;
        }

        int p = data.Shape[1];

        // Random feature subset
        int nFeaturesToTry = Math.Max(1, (int)Math.Sqrt(p));
        var featureSubset = Enumerable.Range(0, p)
            .OrderBy(_ => random.Next())
            .Take(nFeaturesToTry)
            .ToArray();

        // Find best split (variance reduction, at least 2 rows per side)
        var nodeX = engine.TensorIndexSelect(engine.TensorIndexSelect(data, rows, 0),
            new Tensor<int>(featureSubset, new[] { featureSubset.Length }), 1);
        T parentVar = FeatureScoringTensorOps.SumSquaredDeviations(nodeResiduals);
        if (!FeatureScoringTensorOps.TryBestSplit(nodeX, nodeResiduals, SplitCriterion.SumOfSquares, parentVar, 2,
            out int bestColumn, out T bestThreshold, out var bestGain))
        {
            AddLeaf(nodeResiduals, indices, leafOf, leafMeans);
            return;
        }

        // Record importance
        splitFeatures.Add(featureSubset[bestColumn]);
        splitGains.Add(bestGain);

        // Split and recurse
        FeatureScoringTensorOps.PartitionRows(PreprocessingTensorOps.ColumnVector(nodeX, bestColumn), bestThreshold,
            indices, out var left, out var right);

        BuildNode(data, residuals, left, leafOf, leafMeans, splitFeatures, splitGains, depth + 1, random);
        BuildNode(data, residuals, right, leafOf, leafMeans, splitFeatures, splitGains, depth + 1, random);
    }

    private void AddLeaf(Tensor<T> nodeResiduals, int[] indices, int[] leafOf, List<Tensor<T>> leafMeans)
    {
        int leaf = leafMeans.Count;
        leafMeans.Add(Engine.ReduceMean(nodeResiduals, new[] { 0 }, true));
        foreach (int i in indices)
            leafOf[i] = leaf;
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
            throw new InvalidOperationException("GradientBoostingImportance has not been fitted.");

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
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] preds = ArrayPool<double>.Shared.Rent(n);
        double[] residuals = ArrayPool<double>.Shared.Rent(n);
        double[] treePreds = ArrayPool<double>.Shared.Rent(n);
        double[] importances = ArrayPool<double>.Shared.Rent(p);
        double[] treeImp = ArrayPool<double>.Shared.Rent(p);
        int[] rootIndices = ArrayPool<int>.Shared.Rent(n);
        int[] sortBuf = ArrayPool<int>.Shared.Rent(n);
        int[] randKeys = ArrayPool<int>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double ySum = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) { double yv = Unsafe.Add(ref tRef, r); yVals[r] = yv; ySum += yv; }
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int r = 0; r < n; r++) xCols[colOff + r] = Unsafe.Add(ref dRef, r * p + j);
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) { double yv = Unsafe.Add(ref tRef, r); yVals[r] = yv; ySum += yv; }
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int r = 0; r < n; r++) xCols[colOff + r] = Unsafe.Add(ref dRef, r * p + j);
                }
            }

            double yMean = ySum / n;
            for (int r = 0; r < n; r++) { preds[r] = yMean; rootIndices[r] = r; }
            Array.Clear(importances, 0, p);

            int nFeaturesToTry = Math.Max(1, (int)Math.Sqrt(p));
            for (int round = 0; round < _nEstimators; round++)
            {
                for (int r = 0; r < n; r++) residuals[r] = yVals[r] - preds[r];
                Array.Clear(treeImp, 0, p);

                BuildNodeCpuFast(xCols, residuals, rootIndices, 0, n, n, p, nFeaturesToTry, 0,
                    treePreds, treeImp, sortBuf, randKeys, featOrder, random);

                for (int r = 0; r < n; r++)
                    preds[r] += treePreds[r] * _learningRate;

                double totalImp = 0.0;
                for (int j = 0; j < p; j++) totalImp += treeImp[j];
                if (totalImp > 1e-10)
                {
                    double invTot = 1.0 / totalImp;
                    for (int j = 0; j < p; j++) importances[j] += treeImp[j] * invTot;
                }
            }

            double total = 0.0;
            for (int j = 0; j < p; j++) total += importances[j];
            if (total > 1e-10)
            {
                double invTot = 1.0 / total;
                for (int j = 0; j < p; j++) importances[j] *= invTot;
            }

            var impVec = new Vector<T>(p);
            var impSpan = impVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double iRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref iRef, j) = importances[j];
            }
            else
            {
                ref float iRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(impSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref iRef, j) = (float)importances[j];
            }
            _importances = impVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) featOrder[j] = j;
            Array.Sort(featOrder, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = importances[b].CompareTo(importances[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[numToSelect];
            Array.Copy(featOrder, selected, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(preds);
            ArrayPool<double>.Shared.Return(residuals);
            ArrayPool<double>.Shared.Return(treePreds);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<double>.Shared.Return(treeImp);
            ArrayPool<int>.Shared.Return(rootIndices);
            ArrayPool<int>.Shared.Return(sortBuf);
            ArrayPool<int>.Shared.Return(randKeys);
            ArrayPool<int>.Shared.Return(featOrder);
        }
    }

    private void BuildNodeCpuFast(
        double[] xCols, double[] residuals, int[] indices, int start, int count, int n, int p, int nFeaturesToTry,
        int depth, double[] treePreds, double[] treeImp, int[] sortBuf, int[] randKeys, int[] featOrder, Random random)
    {
        double sumR = 0.0;
        for (int i = 0; i < count; i++) sumR += residuals[indices[start + i]];
        double meanR = sumR / count;

        if (depth >= _maxDepth || count < 4)
        {
            for (int i = 0; i < count; i++) treePreds[indices[start + i]] = meanR;
            return;
        }

        double parentVar = 0.0;
        double totalSq = 0.0;
        for (int i = 0; i < count; i++)
        {
            double rv = residuals[indices[start + i]];
            double dr = rv - meanR;
            parentVar += dr * dr;
            totalSq += rv * rv;
        }

        for (int j = 0; j < p; j++) { randKeys[j] = random.Next(); featOrder[j] = j; }
        Array.Sort(featOrder, 0, p, Comparer<int>.Create((a, b) =>
        {
            int cmp = randKeys[a].CompareTo(randKeys[b]);
            return cmp != 0 ? cmp : a.CompareTo(b);
        }));

        int bestFeat = -1;
        double bestGain = 0.0;
        double bestThreshold = 0.0;
        int splits = count - 1;

        for (int fc = 0; fc < nFeaturesToTry; fc++)
        {
            int feat = featOrder[fc];
            int colOff = feat * n;
            for (int i = 0; i < count; i++) sortBuf[i] = i;
            Array.Sort(sortBuf, 0, count, Comparer<int>.Create((a, b) =>
            {
                double va = xCols[colOff + indices[start + a]];
                double vb = xCols[colOff + indices[start + b]];
                int cmp = va.CompareTo(vb);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            double leftSum = 0.0;
            double leftSq = 0.0;
            for (int pos = 0; pos < splits; pos++)
            {
                int rowA = indices[start + sortBuf[pos]];
                double rv = residuals[rowA];
                leftSum += rv;
                leftSq += rv * rv;

                int leftSize = pos + 1;
                int rightSize = count - leftSize;
                if (leftSize < 2 || rightSize < 2) continue;

                double valA = xCols[colOff + rowA];
                double valB = xCols[colOff + indices[start + sortBuf[pos + 1]]];
                if (!(valB > valA)) continue;

                double rightSum = sumR - leftSum;
                double rightSq = totalSq - leftSq;
                double leftSse = leftSq - (leftSum * leftSum) / leftSize;
                double rightSse = rightSq - (rightSum * rightSum) / rightSize;
                double gain = parentVar - (leftSse + rightSse);
                if (gain > bestGain)
                {
                    bestGain = gain;
                    bestFeat = feat;
                    bestThreshold = (valA + valB) * 0.5;
                }
            }
        }

        if (bestFeat < 0)
        {
            for (int i = 0; i < count; i++) treePreds[indices[start + i]] = meanR;
            return;
        }

        treeImp[bestFeat] += bestGain;

        // Partition preserving node order
        int bestColOff = bestFeat * n;
        int leftCount = 0;
        for (int i = 0; i < count; i++)
        {
            int row = indices[start + i];
            if (!(xCols[bestColOff + row] > bestThreshold))
                sortBuf[leftCount++] = row;
        }
        int rightPos = leftCount;
        for (int i = 0; i < count; i++)
        {
            int row = indices[start + i];
            if (xCols[bestColOff + row] > bestThreshold)
                sortBuf[rightPos++] = row;
        }
        Array.Copy(sortBuf, 0, indices, start, count);

        BuildNodeCpuFast(xCols, residuals, indices, start, leftCount, n, p, nFeaturesToTry, depth + 1,
            treePreds, treeImp, sortBuf, randKeys, featOrder, random);
        BuildNodeCpuFast(xCols, residuals, indices, start + leftCount, count - leftCount, n, p, nFeaturesToTry, depth + 1,
            treePreds, treeImp, sortBuf, randKeys, featOrder, random);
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
        throw new NotSupportedException("GradientBoostingImportance does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GradientBoostingImportance has not been fitted.");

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
