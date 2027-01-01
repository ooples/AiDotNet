using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TreeBased;

/// <summary>
/// Implements Fair-Cut Forest (FCF) for anomaly detection with balanced tree construction.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Fair-Cut Forest isolates points with random cuts, like Isolation Forest,
/// but picks the feature to cut in proportion to how wide the data still is along it (the
/// random cut of Guha et al.'s Robust Random Cut Forest). Wide, sparse directions are cut more
/// often, so a point far from the rest is separated after few cuts and gets a high score.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. At each node, choosing feature j with probability range_j / sum of ranges, the ranges taken
///    over the points that reached the node (the node's bounding box)
/// 2. Cutting at a value drawn uniformly between that feature's minimum and maximum
/// 3. Computing anomaly scores from the average path length to isolation, 2^(-E[h] / c(n))
/// </para>
/// <para>
/// <b>When to use:</b>
/// - High-dimensional data where standard Isolation Forest struggles
/// - When you need more consistent anomaly rankings
/// - Datasets with features of varying importance
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Number of trees: 100
/// - Max samples: 256
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Guha, S., Mishra, N., Roy, G., Schrijvers, O. (2016). "Robust Random Cut Forest Based
/// Anomaly Detection on Streams." ICML.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Robust Random Cut Forest Based Anomaly Detection on Streams", "https://doi.org/10.1145/2806416.2806568")]
public partial class FairCutForest<T> : AnomalyDetectorBase<T>, ITrainingNoticeSource
{
    private readonly int _numTrees;
    private readonly int _maxSamples;
    private List<FCFTree>? _trees;
    private int _inputDim;
    private int _effectiveMaxSamples;

    /// <inheritdoc/>
    /// <remarks>Version 1: uniform range-weighted random cuts (was a median split).</remarks>
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    /// <remarks>Version 0 built other trees, which are in its files, and scored with them in the same way.</remarks>
    private protected override bool CanLoad(int savedVersion) => true;

    // True for a forest of version 0, also after it was saved again
    private bool _splitsAtMedians;

    /// <inheritdoc/>
    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices => _splitsAtMedians
        ? new[]
        {
            "This FairCutForest was trained by an older version, which split near the median instead of at random cuts. It scores as " +
            "it did then. Train it again to get the scores of the published method.",
        }
        : Array.Empty<string>();

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("FairCutForest._splitsAtMedians", () => _splitsAtMedians = LoadedScoringVersion == 0);
    }

    /// <summary>
    /// Gets the number of trees in the forest.
    /// </summary>
    public int NumTrees => _numTrees;

    /// <summary>
    /// Gets the maximum samples used per tree.
    /// </summary>
    public int MaxSamples => _maxSamples;

    /// <summary>
    /// Creates a new Fair-Cut Forest anomaly detector.
    /// </summary>
    /// <param name="numTrees">Number of trees in the forest. Default is 100.</param>
    /// <param name="maxSamples">Maximum samples per tree. Default is 256.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public FairCutForest(int numTrees = 100, int maxSamples = 256,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (numTrees < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(numTrees),
                "Number of trees must be at least 1. Recommended is 100.");
        }

        if (maxSamples < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(maxSamples),
                "Max samples must be at least 2. Recommended is 256.");
        }

        _numTrees = numTrees;
        _maxSamples = maxSamples;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        BuildCancellation.ThrowIfRequested();
        _isFitted = false;
        _inputDim = X.Columns;
        _effectiveMaxSamples = Math.Min(_maxSamples, n);

        if (_effectiveMaxSamples < 2)
        {
            throw new ArgumentException(
                $"Fair-Cut Forest requires at least 2 samples. Got {n} samples.",
                nameof(X));
        }

        // Build trees
        int maxDepth = (int)Math.Ceiling(Math.Log(_effectiveMaxSamples) / Math.Log(2));
        _trees = new List<FCFTree>(_numTrees);
        var dataTensor = AnomalyTensorOps.ToTensor(X);

        for (int t = 0; t < _numTrees; t++)
        {
            BuildCancellation.ThrowIfRequested();
            // Sample data
            var sampleIndices = SampleIndices(n, _effectiveMaxSamples);
            var sample = AnomalyTensorOps.SelectRows(dataTensor, sampleIndices).ToMatrix();

            // Build tree with fair cuts
            var tree = BuildFairCutTreeRecursive(sample, 0, maxDepth);
            _trees.Add(tree);
        }

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _splitsAtMedians = false;
        _isFitted = true;
    }

    private int[] SampleIndices(int n, int sampleSize)
    {
        var indices = Enumerable.Range(0, n).ToArray();

        // Fisher-Yates shuffle for first sampleSize elements
        for (int i = 0; i < sampleSize; i++)
        {
            int j = _random.Next(i, n);
            (indices[i], indices[j]) = (indices[j], indices[i]);
        }

        return indices.Take(sampleSize).ToArray();
    }

    // Robust Random Cut Forest cut (Guha et al. 2016): feature j with probability proportional to its range
    // over the node's points, then a cut value uniform in [min_j, max_j).
    private FCFTree BuildFairCutTreeRecursive(Matrix<T> data, int currentDepth, int maxDepth)
    {
        var node = new FCFTree();

        if (data.Rows <= 1 || currentDepth >= maxDepth)
        {
            node.IsLeaf = true;
            node.Size = data.Rows;
            return node;
        }

        // The node's bounding box, in double: a narrow T such as Half overflows when wide ranges are summed (eight
        // ranges of 20000 total 160000, past Half's maximum), which would turn every node into a leaf.
        var engine = Engine;
        var dataTensor = AnomalyTensorOps.ToTensor(data);
        var wide = dataTensor.Cast<double>();
        var minimums = engine.TensorAmin(wide, new[] { 0 }, false);
        var ranges = engine.TensorSubtract(engine.ReduceMax(wide, new[] { 0 }, false), minimums);
        double largestRange = engine.TensorMaxValue(ranges);
        if (!(largestRange > 0) || double.IsInfinity(largestRange) || double.IsNaN(largestRange))
        {
            // Every point that reached this node is identical (or the box is not finite): nothing left to separate
            node.IsLeaf = true;
            node.Size = data.Rows;
            return node;
        }

        // Feature chosen in proportion to its range: the first whose running range total exceeds r. The ranges are
        // scaled by the largest one first so their sum stays finite.
        var weights = engine.TensorDivideScalar(ranges, largestRange);
        var cumulative = engine.TensorCumSum(weights, 0);
        double totalWeight = cumulative.ToArray()[data.Columns - 1];
        double r = _random.NextDouble() * totalWeight;
        var target = new Tensor<double>(new[] { r }, new[] { 1 });
        int selectedFeature = Math.Min(engine.TensorSearchSorted(cumulative, target, true).ToArray()[0], data.Columns - 1);

        double minD = minimums.ToArray()[selectedFeature];
        double rangeD = ranges.ToArray()[selectedFeature];
        T min = NumOps.FromDouble(minD);

        // Uniform cut in [min, max); values below it go left, so the minimum always goes left. A cut that rounds onto
        // the minimum in T is moved to the midpoint so both sides are non-empty.
        T splitValue = NumOps.FromDouble(minD + _random.NextDouble() * rangeD);
        if (!NumOps.GreaterThan(splitValue, min))
        {
            splitValue = NumOps.FromDouble(minD + 0.5 * rangeD);
        }

        var column = engine.TensorSliceAxis(dataTensor, 1, selectedFeature);

        node.SplitFeature = selectedFeature;
        node.SplitValue = splitValue;

        // Split data: values below the split go left (order preserved)
        var goesLeft = engine.TensorLessThan(column, splitValue);
        var leftIndices = AnomalyTensorOps.NonzeroIndices(goesLeft);
        var rightIndices = AnomalyTensorOps.NonzeroIndices(engine.ScalarMinusTensor(NumOps.One, goesLeft));

        if (leftIndices.Length == 0 || rightIndices.Length == 0)
        {
            node.IsLeaf = true;
            node.Size = data.Rows;
            return node;
        }

        var leftData = AnomalyTensorOps.SelectRows(dataTensor, leftIndices).ToMatrix();
        var rightData = AnomalyTensorOps.SelectRows(dataTensor, rightIndices).ToMatrix();

        node.Left = BuildFairCutTreeRecursive(leftData, currentDepth + 1, maxDepth);
        node.Right = BuildFairCutTreeRecursive(rightData, currentDepth + 1, maxDepth);

        return node;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);

        var trees = _trees;
        if (trees == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (X.Columns != _inputDim)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_inputDim} features.",
                nameof(X));
        }

        T cn = NumOps.FromDouble(ComputeCn(_effectiveMaxSamples));
        T nTreesT = NumOps.FromDouble(trees.Count);

        if (!NumOps.GreaterThan(cn, NumOps.Zero))
        {
            return Engine.Fill(X.Rows, NumOps.FromDouble(0.5));
        }

        // Average path length across all trees (summed in tree order for every point)
        var engine = Engine;
        var columns = AnomalyTensorOps.Columns(X);
        var allRows = AnomalyTensorOps.Range(X.Rows);
        var totalPathLength = Tensor<T>.CreateZeros(new[] { X.Rows });
        foreach (var tree in trees)
        {
            BuildCancellation.ThrowIfRequested();
            var leafRows = new List<Tensor<int>>();
            var leafValues = new List<Tensor<T>>();
            RoutePathLengths(columns, allRows, tree, 0, leafRows, leafValues);
            totalPathLength = engine.TensorAdd(totalPathLength, AnomalyTensorOps.AssembleByRow(leafRows, leafValues));
        }

        var avgPathLength = engine.TensorDivideScalar(totalPathLength, nTreesT);

        // Anomaly score: 2^(-avgPathLength / c(n))
        return engine.TensorExp2(engine.TensorNegate(engine.TensorDivideScalar(avgPathLength, cn))).ToVector();
    }

    // Routes the given rows down a tree as index sets; each leaf contributes depth + c(size) for the
    // rows that reach it.
    private void RoutePathLengths(Tensor<T>[] columns, Tensor<int> rows, FCFTree node, int currentDepth,
        List<Tensor<int>> leafRows, List<Tensor<T>> leafValues)
    {
        if (rows.Length == 0)
        {
            return;
        }

        if (node.IsLeaf)
        {
            leafRows.Add(rows);
            leafValues.Add(Engine.Fill(rows.Length, NumOps.FromDouble(currentDepth + ComputeCn(node.Size))).AsTensor());
            return;
        }

        var engine = Engine;
        var goesLeft = engine.TensorLessThan(engine.TensorGather(columns[node.SplitFeature], rows, 0), node.SplitValue);
        var leftRows = AnomalyTensorOps.SelectWhere(rows, goesLeft, NumOps.One);
        var rightRows = AnomalyTensorOps.SelectWhere(rows, goesLeft, NumOps.Zero);
        if (leftRows.Length > 0)
        {
            RoutePathLengths(columns, leftRows,
                node.Left ?? throw new InvalidOperationException("Corrupt tree: non-leaf node missing left child."),
                currentDepth + 1, leafRows, leafValues);
        }

        if (rightRows.Length > 0)
        {
            RoutePathLengths(columns, rightRows,
                node.Right ?? throw new InvalidOperationException("Corrupt tree: non-leaf node missing right child."),
                currentDepth + 1, leafRows, leafValues);
        }
    }

    private static double ComputeCn(int n)
    {
        if (n <= 1) return 0;
        if (n == 2) return 1;

        double h = Math.Log(n - 1) + 0.5772156649; // Euler-Mascheroni constant
        return 2 * h - 2.0 * (n - 1) / n;
    }

    private class FCFTree
    {
        public bool IsLeaf { get; set; }
        public int Size { get; set; }
        public int SplitFeature { get; set; }
        public T SplitValue { get; set; } = MathHelper.GetNumericOperations<T>().Zero;
        public FCFTree? Left { get; set; }
        public FCFTree? Right { get; set; }
    }
}
