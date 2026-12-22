using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Hierarchical;

/// <summary>
/// Agglomerative Hierarchical Clustering implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Agglomerative clustering builds a hierarchy of clusters bottom-up. Starting with
/// each sample as its own cluster, it iteratively merges the closest pair of clusters
/// until the desired number of clusters is reached.
/// </para>
/// <para>
/// Gives the clusters of scikit-learn's AgglomerativeClustering, and those of SciPy for weighted, centroid and median
/// linkage. Fitting takes time proportional to the square of the number of rows, and memory for every pair of rows:
/// 400 MB for 10,000 rows. Single linkage needs far less.
/// </para>
/// <para><b>For Beginners:</b> Hierarchical clustering builds a "family tree" of your data.
///
/// Imagine sorting photos of animals:
/// 1. Start with each photo as its own group
/// 2. Find the two most similar photos and group them
/// 3. Keep grouping until you have the number of groups you want
///
/// The result can be shown as a dendrogram (tree diagram) where:
/// - Bottom: Each individual item
/// - Top: All items merged into one group
/// - Height: Shows how different merged groups are
///
/// Use Ward linkage for most cases - it creates nice, balanced clusters.
/// </para>
/// <para><b>Privacy:</b> a saved file leaves the training rows out unless
/// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set. Without them, a loaded model labels a training row by its
/// rule for new rows, which may differ from the row's label in <see cref="ClusteringBase{T}.Labels"/>. The center of a cluster with one row is that row. The dendrogram
/// is left out too, since its distances can reveal rows.</para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for agglomerative clustering
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new AgglomerativeClustering&lt;double&gt;(
///         new HierarchicalOptions&lt;double&gt;()));
///
/// var result = builder.Build(dataMatrix, labels);
/// var predictions = result.Predict(newData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Hierarchical Grouping to Optimize an Objective Function", "https://doi.org/10.1080/01621459.1963.10500845")]
public partial class AgglomerativeClustering<T> : ClusteringBase<T>
{
    private readonly HierarchicalOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.Scratch] // declared in RegisterState, which leaves it out of shared files
    private List<(int Cluster1, int Cluster2, T Distance, int Size)>? _dendrogram;

    /// <summary>
    /// Initializes a new AgglomerativeClustering instance.
    /// </summary>
    /// <param name="options">The clustering options.</param>
    public AgglomerativeClustering(HierarchicalOptions<T>? options = null)
        : base(options ??= new HierarchicalOptions<T>())
    {
        _options = options;

        if (_options.DistanceMetric is null)
        {
            _options.DistanceMetric = new EuclideanDistance<T>();
        }

        NumClusters = _options.NumClusters;
    }

    /// <summary>
    /// Gets the dendrogram: every merge up to one cluster, or up to the number of clusters if
    /// <see cref="HierarchicalOptions{T}.BuildFullTree"/> is off, with its distance and the size of the new cluster.
    /// Rows are numbered from 0, and merge i creates cluster n + i, where n is the number of rows.
    /// It is null after loading from a file, unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> was set.
    /// </summary>
    public List<(int Cluster1, int Cluster2, T Distance, int Size)>? Dendrogram => _dendrogram;

    /// <summary>
    /// Gets the number of separate parts of the neighbor graph before their closest rows were linked. Null without
    /// neighbor constraints.
    /// </summary>
    public int? ConnectedComponents { get; private set; }

    /// <summary>
    /// Gets the linkage method used.
    /// </summary>
    public LinkageMethod Linkage => _options.Linkage;

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (AgglomerativeClustering<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareObject<List<(int Cluster1, int Cluster2, T Distance, int Size)>>(
            "AgglomerativeClustering._dendrogram", () => WritesTrainingRows ? _dendrogram : null, value => _dendrogram = value);
        DistanceMetricState.Declare(state, () => _options);
        FitSeed.Declare(state, nameof(ConnectedComponents), () => ConnectedComponents, count => ConnectedComponents = count);
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows;
        ValidateFit(x);
        RetainLabelledTrainingRows(x);

        var tree = BuildTree(x);
        int clusters = _options.DistanceThreshold is { } threshold ? tree.ClustersBelow(threshold) : _options.NumClusters;
        _dendrogram = new List<(int, int, T, int)>(tree.Distances.Length);
        var heights = HostDoubles.ToVector<T>(tree.Distances).ToArray();
        for (int i = 0; i < heights.Length; i++)
        {
            _dendrogram.Add((tree.Left[i], tree.Right[i], heights[i], tree.Sizes[i]));
        }

        Labels = ClusteringTensorOps.FromIntArray<T>(CutTree(tree.Left, tree.Right, n, clusters));
        NumClusters = clusters;
        ComputeClusterCenters(x);
        IsTrained = true;
    }

    // A tree that stopped early has no top to open from, so its clusters are numbered by their last merges.
    private static int[] CutTree(IReadOnlyList<int> left, IReadOnlyList<int> right, int n, int clusters)
        => left.Count == n - 1 ? LinkageTree.Cut(left, right, n, clusters) : LinkageTree.CutForest(left, right, n, clusters);

    private void ValidateFit(Matrix<T> x)
    {
        if (x.Rows == 0) throw new ArgumentException("Hierarchical clustering needs at least one row.", nameof(x));
        if (_options.DistanceThreshold is { } threshold)
        {
            if (!(threshold >= 0)) throw new ArgumentException($"DistanceThreshold must be zero or more, not {threshold}.");
            if (!_options.BuildFullTree)
            {
                throw new ArgumentException("DistanceThreshold needs the complete tree. Set BuildFullTree to true.");
            }
        }
        else if (_options.NumClusters < 1 || _options.NumClusters > x.Rows)
        {
            throw new ArgumentException(
                $"NumClusters must be between 1 and the number of rows ({x.Rows}), not {_options.NumClusters}.");
        }

        if (_options.Linkage is LinkageMethod.Ward or LinkageMethod.Centroid or LinkageMethod.Median && !UsesEuclideanDistance)
        {
            throw new ArgumentException(
                $"{_options.Linkage} linkage is only defined for the Euclidean distance. Use another linkage with this metric.");
        }

        ValidateNeighbors(x.Rows);
    }

    private void ValidateNeighbors(int n)
    {
        int constraints = (_options.Connectivity is null ? 0 : 1) + (_options.ConnectivityPairs is null ? 0 : 1)
            + (_options.ConnectivityNeighbors is null ? 0 : 1);
        if (constraints == 0) return;
        if (constraints > 1)
        {
            throw new ArgumentException("Set only one of Connectivity, ConnectivityPairs and ConnectivityNeighbors.");
        }

        if (_options.Linkage is LinkageMethod.Weighted or LinkageMethod.Centroid or LinkageMethod.Median)
        {
            throw new ArgumentException($"{_options.Linkage} linkage does not work with neighbor constraints.");
        }

        if (_options.ConnectivityNeighbors is { } count && (count < 1 || count >= n))
        {
            throw new ArgumentException(
                $"ConnectivityNeighbors must be between 1 and the number of other rows ({n - 1}), not {count}.");
        }

        if (_options.ConnectivityPairs is { } pairs && pairs.Any(pair => Math.Min(pair.Row1, pair.Row2) < 0 || Math.Max(pair.Row1, pair.Row2) >= n))
        {
            throw new ArgumentException($"ConnectivityPairs has a row number outside 0 to {n - 1}.");
        }

        if (_options.Connectivity is { } graph)
        {
            if (graph.Rows != n || graph.Columns != n)
            {
                throw new ArgumentException(
                    $"Connectivity must have a row and a column for each of the {n} rows, not {graph.Rows} x {graph.Columns}.");
            }
        }
    }

    private bool UsesEuclideanDistance => _options.DistanceMetric is null or EuclideanDistance<T>;

    private LinkageTree BuildTree(Matrix<T> x)
    {
        int n = x.Rows, columns = x.Columns;
        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "Input data contains NaN or Infinity values.");

        ConnectedComponents = null;
        if (Neighbors(x, rows) is { } neighbors)
        {
            var constrained = HierarchicalLinkage.BuildConnected(
                rows, n, columns, neighbors, _options.Linkage, RowDistance(x, rows),
                _options.BuildFullTree ? 1 : _options.NumClusters, out int components);
            ConnectedComponents = components;
            return constrained;
        }

        if (_options.Linkage == LinkageMethod.Single)
        {
            return HierarchicalLinkage.SpanningTree(
                n, RowDistances.Of(x, rows, _options.DistanceMetric), smallerFirst: !RowDistances.IsTreeMetric(_options.DistanceMetric));
        }

        return HierarchicalLinkage.Build(
            UsesEuclideanDistance ? HierarchicalLinkage.CondensedEuclidean(rows, n, columns) : MetricDistances(x), n, _options.Linkage);
    }

    private Func<int, int, double> RowDistance(Matrix<T> x, double[] rows)
    {
        int columns = x.Columns;
        if (UsesEuclideanDistance) return (i, j) => HierarchicalLinkage.Euclidean(rows, columns, i, j);
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var vectors = Enumerable.Range(0, x.Rows).Select(x.GetRow).ToArray();
        return (i, j) => NumOps.ToDouble(metric.Compute(vectors[i], vectors[j]));
    }

    private double[] MetricDistances(Matrix<T> x)
    {
        int n = x.Rows;
        var result = new double[HierarchicalLinkage.CondensedLength(n)];
        var square = HostDoubles.Of((_options.DistanceMetric ?? new EuclideanDistance<T>()).ComputePairwise(x));
        for (int i = 0, at = 0; i < n - 1; at += n - i - 1, i++)
        {
            Array.Copy(square, i * n + i + 1, result, at, n - i - 1);
        }

        HostDoubles.RequireFinite(result, "The distance metric gives NaN or infinite distances for these rows.");
        return result;
    }

    // The neighbors of each row in both directions, or null without constraints.
    private SortedSet<int>[]? Neighbors(Matrix<T> x, double[] rows)
    {
        int n = x.Rows;
        IEnumerable<(int Row1, int Row2)> pairs;
        if (_options.ConnectivityPairs is { } listed) pairs = listed;
        else if (_options.Connectivity is { } graph) pairs = NonzeroEntries(HostDoubles.Of(graph), n);
        else if (_options.ConnectivityNeighbors is { } count)
        {
            pairs = RowDistances.Nearest(RowDistances.Of(x, rows, _options.DistanceMetric), n, count)
                .SelectMany((others, row) => others.Select(other => (row, other)));
        }
        else return null;

        var neighbors = Enumerable.Range(0, n).Select(_ => new SortedSet<int>()).ToArray();
        foreach (var (row, other) in pairs)
        {
            if (row == other) continue;
            neighbors[row].Add(other);
            neighbors[other].Add(row);
        }

        return neighbors;
    }

    private static IEnumerable<(int Row1, int Row2)> NonzeroEntries(double[] graph, int n)
        => Enumerable.Range(0, graph.Length).Where(at => graph[at] != 0).Select(at => (at / n, at % n));

    private void ComputeClusterCenters(Matrix<T> x)
    {
        if (Labels is null || NumClusters <= 0)
        {
            // No clusters: no centers, rather than the previous fit's
            ClusterCenters = null;
            return;
        }

        // Mean of each cluster's members (empty clusters stay at zero)
        ClusterCenters = ClusteringTensorOps.ClusterMeans(x, Labels, NumClusters, out _);
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        if (ClusterCenters is null || NumClusters == 0)
        {
            return new Vector<T>(x.Rows);
        }

        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var centers = ClusterCenters.Rows == NumClusters
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, ClusterCenters.Columns);
        return PredictKeepingTrainingLabels(x, metric, centers);
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets labels for a given number of clusters from the dendrogram.
    /// </summary>
    /// <param name="numClusters">The desired number of clusters.</param>
    /// <returns>Cluster labels for the specified number of clusters.</returns>
    public Vector<T> GetLabelsForNClusters(int numClusters)
    {
        ValidateIsTrained();
        if (_dendrogram is null || Labels is null)
        {
            throw new InvalidOperationException(
                "The model has no dendrogram. Saved files leave it out unless SaveTrainingRows is set in the options before saving.");
        }

        int n = Labels.Length;
        if (numClusters <= 0 || numClusters > n)
        {
            throw new ArgumentException($"Number of clusters must be between 1 and {n}.");
        }

        // Trees stop early with BuildFullTree off, and in files from earlier releases.
        int built = n - _dendrogram.Count;
        if (numClusters < built)
        {
            throw new InvalidOperationException(
                $"The tree stopped at {built} clusters, so it cannot give {numClusters}. Train again with BuildFullTree set to true.");
        }

        return ClusteringTensorOps.FromIntArray<T>(CutTree(
            _dendrogram.Select(merge => merge.Cluster1).ToArray(), _dendrogram.Select(merge => merge.Cluster2).ToArray(),
            n, numClusters));
    }
}
