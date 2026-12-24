using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.Hierarchical;

/// <summary>
/// Bisecting K-Means clustering algorithm implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Bisecting K-Means is a divisive hierarchical clustering algorithm that combines
/// the efficiency of K-Means with a top-down hierarchical approach. It starts with
/// all data in one cluster and recursively bisects until k clusters are achieved.
/// </para>
/// <para>
/// Algorithm steps:
/// 1. Start with all points in a single cluster
/// 2. Select a cluster to split (usually the largest or highest inertia)
/// 3. Bisect the selected cluster using K-Means with k=2
/// 4. Replace the original cluster with the two new clusters
/// 5. Repeat steps 2-4 until k clusters are formed
/// </para>
/// <para><b>For Beginners:</b> Bisecting K-Means is like chopping a log:
/// - Start with one big piece (all your data)
/// - Find the biggest piece and split it in half
/// - Keep splitting the biggest pieces
/// - Stop when you have k pieces
///
/// Why use this instead of regular K-Means?
/// - More consistent results (less affected by random starting points)
/// - Often finds better clusters for complex data
/// - Naturally creates a hierarchy (like a family tree of clusters)
/// - Each split is a small K-Means problem, so it's efficient
/// </para>
/// <para><b>Privacy:</b> a saved file leaves the training rows out unless
/// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set. Without them, a loaded model labels a training row by its
/// rule for new rows, which may differ from the row's label in <see cref="ClusteringBase{T}.Labels"/>. The center of a cluster with one row is that row.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new BisectingKMeans&lt;double&gt;(new BisectingKMeansOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Comparison of Document Clustering Techniques", "https://www.cs.cmu.edu/~dunja/KDDpapers/Steinbach_IR.pdf")]
public partial class BisectingKMeans<T> : ClusteringBase<T>, ISampleWeightedModel<T, Matrix<T>, Vector<T>>
{
    private readonly BisectingKMeansOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private IDistanceMetric<T> Metric => _options.DistanceMetric ?? new EuclideanDistance<T>();
    private List<BisectionNode>? _hierarchy;

    // The bisection tree (scikit-learn's _BisectingTree): node 0 is the root; an internal node has the two child
    // nodes its bisection produced, each with the center that 2-means found for it; a leaf carries its final label.
    // Predict walks it from the root, choosing the nearer child center at every split (issue #2825).
    private int[]? _treeLeft;
    private int[]? _treeRight;
    private Matrix<T>? _treeCenters;
    private int[]? _treeLeafLabels;

    /// <summary>
    /// Initializes a new BisectingKMeans instance with the specified options.
    /// </summary>
    /// <param name="options">The Bisecting K-Means configuration options.</param>
    public BisectingKMeans(BisectingKMeansOptions<T>? options = null)
        : base(options ??= new BisectingKMeansOptions<T>())
    {
        _options = options;
        NumClusters = _options.NumClusters;
    }

    /// <summary>
    /// Gets every node of the bisection tree if <see cref="BisectingKMeansOptions{T}.BuildHierarchy"/> is on, parents first.
    /// </summary>
    public IReadOnlyList<BisectionNode>? Hierarchy => _hierarchy?.AsReadOnly();

    /// <inheritdoc />
    private protected override void RegisterOlderFiles(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        ClearInOlderFiles(state, "BisectingKMeans._treeLeft", () => _treeLeft = null);
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (BisectingKMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <summary>Chooses the two starting centers of a bisection from its rows; tests set it to compare with a reference.</summary>
    internal Func<Matrix<T>, Matrix<T>>? StartCenters { get; set; }

    /// <inheritdoc />
    public bool SupportsSampleWeights => true;

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y) => Fit(x, null);

    /// <inheritdoc />
    public void Train(Matrix<T> x, Vector<T> y, Vector<T> sampleWeights)
        => Fit(x, TrainingWeights.Validate(sampleWeights, x.Rows, allowNegative: false));

    private void Fit(Matrix<T> x, double[]? weights)
    {
        x = TrainingColumns(x);
        int n = x.Rows, d = x.Columns;
        ValidateFit(n, d);
        HostDoubles.RequireFinite(HostDoubles.Of(x), "Input data contains NaN or Infinity values.");
        NumFeatures = d;
        RetainLabelledTrainingRows(x);
        var random = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        var nodes = new List<Node> { CreateNode(x, weights, -1, Enumerable.Range(0, n).ToArray(), ClusteringTensorOps.ColumnMeans(x)) };
        var leaves = new List<int> { 0 }; // from the left end of the tree to the right
        while (leaves.Count < _options.NumClusters)
        {
            int place = PlaceToSplit(nodes, leaves);
            if (place < 0) break;
            var node = nodes[leaves[place]];
            if (Bisect(x, weights, node.Rows, random.Next()) is not { } halves)
            {
                node.CanSplit = false;
                continue;
            }

            node.Left = nodes.Count;
            nodes.Add(CreateNode(x, weights, leaves[place], halves.Left, halves.LeftCenter));
            node.Right = nodes.Count;
            nodes.Add(CreateNode(x, weights, leaves[place], halves.Right, halves.RightCenter));
            leaves[place] = node.Left;
            leaves.Insert(place + 1, node.Right);
        }

        // Clusters are numbered from left to right, as in scikit-learn.
        var labels = new int[n];
        for (int label = 0; label < leaves.Count; label++)
        {
            nodes[leaves[label]].Label = label;
            foreach (int row in nodes[leaves[label]].Rows) labels[row] = label;
        }

        NumClusters = leaves.Count;
        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        ClusterCenters = Matrix<T>.FromRows(leaves.Select(leaf => (IEnumerable<T>)nodes[leaf].Center).ToArray());
        Inertia = NumOps.FromDouble(leaves.Sum(leaf => nodes[leaf].Inertia));
        _treeLeft = nodes.Select(node => node.Left).ToArray();
        _treeRight = nodes.Select(node => node.Right).ToArray();
        _treeCenters = Matrix<T>.FromRows(nodes.Select(node => (IEnumerable<T>)node.Center).ToArray());
        _treeLeafLabels = nodes.Select(node => node.Label).ToArray();
        _hierarchy = !_options.BuildHierarchy ? null : nodes.Select((node, index) => new BisectionNode
        {
            ClusterId = index,
            ParentId = node.Parent,
            Size = node.Rows.Length,
            Inertia = node.Inertia,
            Label = node.Label < 0 ? null : node.Label
        }).ToList();

        IsTrained = true;
    }

    private void ValidateFit(int n, int d)
    {
        if (n == 0 || d == 0) throw new ArgumentException("Bisecting k-means needs at least one row and one column.");
        if (_options.NumClusters < 1 || _options.NumClusters > n)
        {
            throw new ArgumentException(
                $"NumClusters must be between 1 and the number of rows ({n}), not {_options.NumClusters}.");
        }

        if (_options.MinClusterSizeForBisection < 2)
        {
            throw new ArgumentException(
                $"MinClusterSizeForBisection must be at least 2, not {_options.MinClusterSizeForBisection}.");
        }

        if (_options.InitMethod == KMeansInitMethod.Custom)
        {
            throw new ArgumentException("Bisecting k-means has no fixed centers to start from. Set InitMethod to Random or KMeansPlusPlus.");
        }

        if (_options.NumInitializations is < 1)
        {
            throw new ArgumentException($"NumInitializations must be at least 1, not {_options.NumInitializations}.");
        }
    }

    // The first leaf with the highest score, or -1 if none can be split.
    private int PlaceToSplit(List<Node> nodes, List<int> leaves)
    {
        int best = -1;
        for (int place = 0; place < leaves.Count; place++)
        {
            var node = nodes[leaves[place]];
            if (node.CanSplit && (best < 0 || Score(node) > Score(nodes[leaves[best]]))) best = place;
        }

        return best;
    }

    private double Score(Node node) => _options.ClusterSelection switch
    {
        BisectionClusterSelection.Largest => node.Rows.Length,
        BisectionClusterSelection.HighestInertia => node.Inertia,
        BisectionClusterSelection.LargestDiameter => node.Radius,
        _ => throw new ArgumentOutOfRangeException(nameof(node), _options.ClusterSelection, "Unknown cluster selection.")
    };

    private Node CreateNode(Matrix<T> x, double[]? weights, int parent, int[] rows, Vector<T> center)
    {
        var distances = HostDoubles.Of(
            ClusteringTensorOps.DistancesToPoint(Metric, ClusteringTensorOps.SelectRows(x, rows), center));
        double inertia = 0;
        for (int i = 0; i < rows.Length; i++) inertia += (weights?[rows[i]] ?? 1) * distances[i] * distances[i];
        return new Node(parent, rows, center, inertia, distances.Max(), rows.Length >= _options.MinClusterSizeForBisection
            && (weights is null || rows.Count(row => weights[row] > 0) >= 2));
    }

    // Two-means on the rows of one cluster, or null if it puts all of them on one side.
    private (int[] Left, int[] Right, Vector<T> LeftCenter, Vector<T> RightCenter)? Bisect(
        Matrix<T> x, double[]? weights, int[] rows, int seed)
    {
        var members = ClusteringTensorOps.SelectRows(x, rows);
        var split = new KMeans<T>(new KMeansOptions<T>
        {
            NumClusters = 2,
            InitMethod = _options.InitMethod,
            NumInitializations = _options.NumInitializations ?? 1,
            InitialCenters = StartCenters?.Invoke(members),
            MaxIterations = _options.MaxIterations,
            Tolerance = _options.Tolerance,
            ToleranceIsAbsolute = true,
            DistanceMetric = Metric,
            FeatureImportanceSampleSize = 1,
            Seed = seed
        });
        var none = new Vector<T>(rows.Length);
        if (weights is null) split.Train(members, none);
        else split.Train(members, none, HostDoubles.ToVector<T>(rows.Select(row => weights[row]).ToArray()));

        if (split.Labels is not { } labels || split.ClusterCenters is not { } centers)
        {
            throw new InvalidOperationException("The bisection gave no labels.");
        }

        var sides = ClusteringTensorOps.ToIntArray(labels);
        var left = rows.Where((_, i) => sides[i] == 0).ToArray();
        var right = rows.Where((_, i) => sides[i] == 1).ToArray();
        return left.Length == 0 || right.Length == 0 ? null : (left, right, centers.GetRow(0), centers.GetRow(1));
    }

    /// <summary>
    /// Walks the bisection tree from the root, at each split going to the child whose 2-means center is nearer (the
    /// first on ties), and returns the label of the leaf reached (scikit-learn's BisectingKMeans.predict).
    /// </summary>
    private int[] WalkBisectionTree(Matrix<T> x)
    {
        var left = _treeLeft ?? throw new InvalidOperationException("The model has no bisection tree.");
        var right = _treeRight ?? throw new InvalidOperationException("The model has no bisection tree.");
        var leafLabels = _treeLeafLabels ?? throw new InvalidOperationException("The model has no bisection tree.");
        var centers = _treeCenters ?? throw new InvalidOperationException("The model has no bisection tree.");

        // Distance of every row to every node's center, once; the walk then only compares entries
        var distances = Tensor<T>.FromMatrix(Metric.ComputePairwise(x, centers)).Cast<double>().ToArray();
        int nodes = centers.Rows;
        var assigned = new int[x.Rows];
        for (int i = 0; i < assigned.Length; i++)
        {
            int node = 0;
            while (left[node] >= 0)
            {
                node = distances[i * nodes + right[node]] < distances[i * nodes + left[node]] ? right[node] : left[node];
            }

            assigned[i] = leafLabels[node];
        }

        return assigned;
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();
        ValidatePredictInput(x);

        if (ClusterCenters is null || NumClusters == 0)
        {
            return new Vector<T>(x.Rows);
        }

        if (_treeLeft is null)
        {
            // Saved by an earlier release, which made no tree for as many clusters as rows
            var centers = ClusterCenters.Rows == NumClusters
                ? ClusterCenters
                : ClusterCenters.GetSubMatrix(0, 0, NumClusters, ClusterCenters.Columns);
            return PredictKeepingTrainingLabels(x, Metric, centers);
        }

        // Training rows keep their labels; any other row walks the bisection tree
        return PredictKeepingTrainingLabels(x, WalkBisectionTree);
    }

    private void ValidatePredictInput(Matrix<T> x)
    {
        if (x.Columns != NumFeatures)
        {
            throw new ArgumentException($"Expected {NumFeatures} features, got {x.Columns}.");
        }
    }

    private sealed class Node
    {
        public Node(int parent, int[] rows, Vector<T> center, double inertia, double radius, bool canSplit)
        {
            Parent = parent;
            Rows = rows;
            Center = center;
            Inertia = inertia;
            Radius = radius;
            CanSplit = canSplit;
        }

        public int Parent { get; }

        public int[] Rows { get; }

        public Vector<T> Center { get; }

        public double Inertia { get; }

        /// <summary>The largest distance of a row to the center.</summary>
        public double Radius { get; }

        public bool CanSplit { get; set; }

        public int Left { get; set; } = -1;

        public int Right { get; set; } = -1;

        public int Label { get; set; } = -1;
    }
}

/// <summary>
/// Represents a node in the bisection hierarchy tree.
/// </summary>
public class BisectionNode
{
    /// <summary>
    /// The number of this node in the hierarchy; 0 is the root.
    /// </summary>
    public int ClusterId { get; set; }

    /// <summary>
    /// The number of the parent node (-1 for the root).
    /// </summary>
    public int ParentId { get; set; }

    /// <summary>
    /// Number of points in this cluster.
    /// </summary>
    public int Size { get; set; }

    /// <summary>
    /// Inertia (sum of squared distances to center) of this cluster.
    /// </summary>
    public double Inertia { get; set; }

    /// <summary>
    /// The label of this cluster if it was not split further, otherwise null.
    /// </summary>
    public int? Label { get; set; }
}
