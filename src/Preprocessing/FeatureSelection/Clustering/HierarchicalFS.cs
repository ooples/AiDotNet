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

namespace AiDotNet.Preprocessing.FeatureSelection.Clustering;

/// <summary>
/// Hierarchical Clustering-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses hierarchical (agglomerative) clustering to build a tree of feature
/// relationships, then cuts the tree to create groups and selects
/// representative features from each group.
/// </para>
/// <para><b>For Beginners:</b> This method builds a family tree of features,
/// starting with each feature as its own group, then gradually merging the
/// most similar ones. When we cut this tree at a certain height, we get
/// groups of related features. We pick the best feature from each group.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HierarchicalFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly string _linkage;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public HierarchicalFS(
        int nFeaturesToSelect = 10,
        string linkage = "average",
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        var validLinkages = new[] { "single", "complete", "average" };
        var normalizedLinkage = linkage.ToLowerInvariant();
        if (!validLinkages.Contains(normalizedLinkage))
            throw new ArgumentException(
                $"Unknown linkage method '{linkage}'. Valid options are: {string.Join(", ", validLinkages)}.",
                nameof(linkage));

        _nFeaturesToSelect = nFeaturesToSelect;
        _linkage = normalizedLinkage;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n < 2)
            throw new ArgumentException("HierarchicalFS requires at least 2 rows to compute variance/correlation.", nameof(data));

        if (p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);

        // Compute feature distance matrix based on correlation
        var distances = ComputeFeatureDistances(X, n, p);

        // Perform hierarchical clustering
        var clusterAssignments = AgglomerativeClustering(distances, p, _nFeaturesToSelect);

        // Compute feature scores (sample variance)
        var scores = engine.TensorDivideScalar(
            FeatureScoringTensorOps.ColumnSumSquaredDeviations(X), NumOps.FromDouble(n - 1));
        _featureScores = scores.ToVector();

        // Select best feature from each cluster
        int numClusters = clusterAssignments.Max() + 1;
        _selectedIndices = FeatureScoringTensorOps.BestPerGroup(scores, clusterAssignments, numClusters)
            .OrderBy(x => x).ToArray();
        IsFitted = true;
    }

    private static Tensor<T> ComputeFeatureDistances(Tensor<T> X, int n, int p) =>
        // Half and BFloat16 are correlated in float and the [-1, 1] result cast back once: the centred sums of
        // squares and cross products pass Half's 65504 (1000 alternating +-10 sum to 100000), giving inf / inf
        PreprocessingTensorOps.IsNarrowFloat<T>()
            ? ComputeFeatureDistancesCore(X.Cast<float>(), n, p).Cast<T>()
            : ComputeFeatureDistancesCore(X, n, p);

    private static Tensor<TC> ComputeFeatureDistancesCore<TC>(Tensor<TC> X, int n, int p)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TC>();

        // Compute means and stds (n - 1 denominator, plus 1e-10)
        var centered = engine.TensorSubtract(X, engine.TensorBroadcastTo(engine.ReduceMean(X, new[] { 0 }, true), new[] { n, p }));
        TC dof = ops.FromDouble(n - 1);
        var stds = engine.TensorAddScalar(
            engine.TensorSqrt(engine.TensorDivideScalar(engine.ReduceSum(engine.TensorSquare(centered), new[] { 0 }, false), dof)),
            PreprocessingTensorOps.Tolerance<TC>(1e-10));

        // Compute distance = 1 - |correlation|, 0 on the diagonal
        var corr = engine.TensorDivide(
            engine.TensorMatMul(engine.TensorTranspose(centered), centered),
            engine.TensorMultiplyScalar(engine.TensorOuter(stds, stds), dof));
        var distances = PreprocessingTensorOps.OneMinus(engine.TensorAbs(corr));
        return engine.TensorWhere(engine.TensorEye<TC>(p), new Tensor<TC>(new[] { p, p }), distances);
    }

    private int[] AgglomerativeClustering(Tensor<T> distances, int p, int nClusters)
    {
        var engine = Engine;
        var assignments = Enumerable.Range(0, p).ToArray();
        var clusterSizes = new int[p];
        for (int j = 0; j < p; j++)
            clusterSizes[j] = 1;

        var clusterDistances = distances;
        int numActiveClusters = p;
        var shape = new[] { p, p };
        T maxValue = NumOps.MaxValue;
        var unreachable = PreprocessingTensorOps.Filled(shape, maxValue);
        var upper = engine.TensorTriu(PreprocessingTensorOps.Filled(shape, NumOps.One), 1);
        bool average = _linkage != "single" && _linkage != "complete";

        while (numActiveClusters > nClusters)
        {
            // Find closest pair of active clusters c1 < c2 (first pair in row-major order among ties)
            var active = new Tensor<int>(Array.ConvertAll(clusterSizes, s => s > 0 ? 1 : 0), new[] { p }).Cast<T>();
            var pairMask = engine.TensorMultiply(engine.TensorOuter(active, active), upper);
            var candidates = engine.TensorWhere(pairMask, clusterDistances, unreachable);
            if (!PreprocessingTensorOps.IsBelow(engine.TensorMinValue(candidates), maxValue))
                break;

            int flat = FeatureScoringTensorOps.FirstArgMinPerRow(engine.Reshape(candidates, new[] { 1, p * p }))[0];
            int merge1 = flat / p;
            int merge2 = flat % p;

            // Merge clusters
            for (int j = 0; j < p; j++)
            {
                if (assignments[j] == merge2)
                    assignments[j] = merge1;
            }

            int newSize = clusterSizes[merge1] + clusterSizes[merge2];

            // Update distances using linkage method, for every other active cluster at once
            var row1 = PreprocessingTensorOps.RowVector(clusterDistances, merge1);
            var row2 = PreprocessingTensorOps.RowVector(clusterDistances, merge2);
            Tensor<T> newDist;
            if (average)
            {
                newDist = engine.TensorDivideScalar(
                    engine.TensorAdd(
                        engine.TensorMultiplyScalar(row1, PreprocessingTensorOps.CountAsScalar<T>(clusterSizes[merge1])),
                        engine.TensorMultiplyScalar(row2, PreprocessingTensorOps.CountAsScalar<T>(clusterSizes[merge2]))),
                    PreprocessingTensorOps.CountAsScalar<T>(newSize));
            }
            else
            {
                newDist = _linkage == "single" ? engine.TensorMin(row1, row2) : engine.TensorMax(row1, row2);
            }

            // One-hots built from the int positions (Half cannot hold every index above 2048)
            var isMerge1 = PreprocessingTensorOps.PositionOneHot<T>(merge1, p);
            var isMerge2 = PreprocessingTensorOps.PositionOneHot<T>(merge2, p);
            var others = engine.TensorMultiply(active, PreprocessingTensorOps.OneMinus(engine.TensorAdd(isMerge1, isMerge2)));
            clusterDistances = engine.TensorWhere(engine.TensorOuter(isMerge1, others),
                engine.TensorBroadcastTo(engine.Reshape(newDist, new[] { 1, p }), shape), clusterDistances);
            clusterDistances = engine.TensorWhere(engine.TensorOuter(others, isMerge1),
                engine.TensorBroadcastTo(engine.Reshape(newDist, new[] { p, 1 }), shape), clusterDistances);

            clusterSizes[merge1] = newSize;
            clusterSizes[merge2] = 0;
            numActiveClusters--;
        }

        // Renumber clusters from 0 to n-1
        var uniqueClusters = assignments.Distinct().OrderBy(c => c).ToList();
        var renumbering = new Dictionary<int, int>();
        for (int i = 0; i < uniqueClusters.Count; i++)
            renumbering[uniqueClusters[i]] = i;

        return assignments.Select(c => renumbering[c]).ToArray();
    }
    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HierarchicalFS has not been fitted.");

        if (data.Columns != _nInputFeatures)
            throw new ArgumentException($"Expected {_nInputFeatures} columns but got {data.Columns}.", nameof(data));

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        double[] centeredCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] stds = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        double[] dist = ArrayPool<double>.Shared.Rent(p * p);
        int[] assignments = ArrayPool<int>.Shared.Rent(p);
        int[] clusterSizes = ArrayPool<int>.Shared.Rent(p);
        int[] bestInCluster = ArrayPool<int>.Shared.Rent(p);
        try
        {
            double invN = 1.0 / n;
            double dof = n - 1.0;
            double invDof = 1.0 / dof;
            var dataSpan = data.AsSpan();

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    for (int r = 0; r < n; r++) mean += Unsafe.Add(ref dRef, r * p + j);
                    mean *= invN;
                    int colOff = j * n;
                    double sq = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double c = Unsafe.Add(ref dRef, r * p + j) - mean;
                        centeredCols[colOff + r] = c;
                        sq += c * c;
                    }
                    double varVal = sq * invDof;
                    scores[j] = varVal;
                    stds[j] = Math.Sqrt(varVal) + 1e-10;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    for (int r = 0; r < n; r++) mean += Unsafe.Add(ref dRef, r * p + j);
                    mean *= invN;
                    int colOff = j * n;
                    double sq = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double c = Unsafe.Add(ref dRef, r * p + j) - mean;
                        centeredCols[colOff + r] = c;
                        sq += c * c;
                    }
                    double varVal = sq * invDof;
                    scores[j] = varVal;
                    stds[j] = Math.Sqrt(varVal) + 1e-10;
                }
            }

            // Distance matrix: 1 - |corr|, 0 on diagonal
            for (int a = 0; a < p; a++)
            {
                dist[a * p + a] = 0.0;
                int offA = a * n;
                double sA = stds[a] * dof;
                for (int b = a + 1; b < p; b++)
                {
                    int offB = b * n;
                    double dot = 0.0;
                    for (int r = 0; r < n; r++)
                        dot += centeredCols[offA + r] * centeredCols[offB + r];
                    double dVal = 1.0 - Math.Abs(dot / (sA * stds[b]));
                    dist[a * p + b] = dVal;
                    dist[b * p + a] = dVal;
                }
            }

            // Agglomerative clustering
            for (int j = 0; j < p; j++)
            {
                assignments[j] = j;
                clusterSizes[j] = 1;
            }

            int numActive = p;
            int linkageMode = _linkage == "single" ? 1 : (_linkage == "complete" ? 2 : 0);

            while (numActive > _nFeaturesToSelect)
            {
                int merge1 = -1;
                int merge2 = -1;
                double minDist = double.MaxValue;

                for (int a = 0; a < p; a++)
                {
                    if (clusterSizes[a] == 0) continue;
                    int rowA = a * p;
                    for (int b = a + 1; b < p; b++)
                    {
                        if (clusterSizes[b] == 0) continue;
                        double d = dist[rowA + b];
                        if (d < minDist)
                        {
                            minDist = d;
                            merge1 = a;
                            merge2 = b;
                        }
                    }
                }

                if (merge1 < 0)
                    break;

                for (int j = 0; j < p; j++)
                    if (assignments[j] == merge2) assignments[j] = merge1;

                int size1 = clusterSizes[merge1];
                int size2 = clusterSizes[merge2];
                int newSize = size1 + size2;
                int row1 = merge1 * p;
                int row2 = merge2 * p;

                if (linkageMode == 0)
                {
                    double invNew = 1.0 / newSize;
                    for (int k = 0; k < p; k++)
                    {
                        if (k == merge1 || k == merge2 || clusterSizes[k] == 0) continue;
                        double nd = (dist[row1 + k] * size1 + dist[row2 + k] * size2) * invNew;
                        dist[row1 + k] = nd;
                        dist[k * p + merge1] = nd;
                    }
                }
                else if (linkageMode == 1)
                {
                    for (int k = 0; k < p; k++)
                    {
                        if (k == merge1 || k == merge2 || clusterSizes[k] == 0) continue;
                        double d1 = dist[row1 + k];
                        double d2 = dist[row2 + k];
                        double nd = d1 < d2 ? d1 : d2;
                        dist[row1 + k] = nd;
                        dist[k * p + merge1] = nd;
                    }
                }
                else
                {
                    for (int k = 0; k < p; k++)
                    {
                        if (k == merge1 || k == merge2 || clusterSizes[k] == 0) continue;
                        double d1 = dist[row1 + k];
                        double d2 = dist[row2 + k];
                        double nd = d1 > d2 ? d1 : d2;
                        dist[row1 + k] = nd;
                        dist[k * p + merge1] = nd;
                    }
                }

                clusterSizes[merge1] = newSize;
                clusterSizes[merge2] = 0;
                numActive--;
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = scores[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)scores[j];
            }
            _featureScores = scoreVec;

            // Pick best feature per active cluster
            for (int c = 0; c < p; c++) bestInCluster[c] = -1;
            for (int j = 0; j < p; j++)
            {
                int c = assignments[j];
                int curBest = bestInCluster[c];
                if (curBest < 0 || scores[j] > scores[curBest])
                    bestInCluster[c] = j;
            }

            int selCount = 0;
            for (int c = 0; c < p; c++)
                if (bestInCluster[c] >= 0) selCount++;

            var selected = new int[selCount];
            int pos = 0;
            for (int c = 0; c < p; c++)
                if (bestInCluster[c] >= 0) selected[pos++] = bestInCluster[c];
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(centeredCols);
            ArrayPool<double>.Shared.Return(stds);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(dist);
            ArrayPool<int>.Shared.Return(assignments);
            ArrayPool<int>.Shared.Return(clusterSizes);
            ArrayPool<int>.Shared.Return(bestInCluster);
        }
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
        throw new NotSupportedException("HierarchicalFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HierarchicalFS has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HierarchicalFS has not been fitted.");

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        if (inputFeatureNames.Length < _nInputFeatures)
            throw new ArgumentException(
                $"Expected at least {_nInputFeatures} feature names, but got {inputFeatureNames.Length}.",
                nameof(inputFeatureNames));

        return _selectedIndices.Select(i => inputFeatureNames[i]).ToArray();
    }
}
