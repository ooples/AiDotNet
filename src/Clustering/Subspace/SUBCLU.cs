using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Density;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.Subspace;

/// <summary>
/// SUBCLU (SUBspace CLUstering) density-connected subspace clustering algorithm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SUBCLU is a subspace clustering algorithm based on the DBSCAN density concept.
/// It exploits the monotonicity property: if a cluster exists in a k-dimensional
/// subspace, it must exist in all (k-1)-dimensional projections of that subspace.
/// </para>
/// <para>
/// Algorithm steps:
/// 1. Apply DBSCAN to each 1-D subspace
/// 2. Generate candidate 2-D subspaces from 1-D clusters
/// 3. Apply DBSCAN to candidate subspaces
/// 4. Use monotonicity to prune: no cluster in 2-D means skip higher dimensions
/// 5. Continue until no more candidates or max dimension reached
/// </para>
/// <para><b>For Beginners:</b> SUBCLU efficiently finds density-based clusters:
///
/// The key insight is "downward closure":
/// - If points are NOT a cluster in 2D, they can't be a cluster in 3D or higher
/// - So we can skip many subspace combinations!
///
/// Example:
/// - Check features 1 and 2: no cluster found
/// - Skip checking features 1, 2, and 3 (waste of time)
/// - Only check subspaces that might have clusters
///
/// This makes SUBCLU much faster than brute-force subspace search.
/// </para>
/// <para>
/// The rows are used in their own units, so scale the columns first if they are not comparable. The metric can be
/// Euclidean, Manhattan, Chebyshev or Minkowski: step 4 needs distances that never shrink when a column is added.
/// </para>
/// <para><b>Privacy:</b> a saved file contains the training rows in the dense parts of the clusters (the core points), because
/// the rule for new rows compares with them. Do not share the file if the data is private.</para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for subspace clustering
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SUBCLU&lt;double&gt;(new SUBCLUOptions&lt;double&gt;()));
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
[ResearchPaper("Density-Connected Subspace Clustering for High-Dimensional Data", "https://doi.org/10.1137/1.9781611972740.23", Year = 2004, Authors = "Karin Kailing, Hans-Peter Kriegel, Peer Kroger")]
public partial class SUBCLU<T> : ClusteringBase<T>
{
    private readonly SUBCLUOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    private List<SubspaceClusterInfo>? _subspaceClusterInfos;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _coreRows;

    /// <summary>The point label of each subspace cluster (indexed by ClusterId), or -1 for one that labels no point.</summary>
    private int[]? _clusterLabels;

    // Only in files of releases up to 0.236, which scaled the rows before the fit.
    private Vector<T>? _normMeans;
    private Vector<T>? _normStds;
    [AiDotNet.Attributes.TrainingRows]
    private Matrix<T>? _trainingData;

    /// <summary>
    /// Initializes a new SUBCLU instance.
    /// </summary>
    /// <param name="options">The SUBCLU configuration options.</param>
    public SUBCLU(SUBCLUOptions<T>? options = null)
        : base(options ??= new SUBCLUOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the discovered subspace clusters.
    /// </summary>
    public IReadOnlyList<SubspaceCluster>? SubspaceClusters =>
        _subspaceClusterInfos?.Select(c => new SubspaceCluster
        {
            ClusterId = c.ClusterId,
            Dimensions = OriginalFeatures(c.Dimensions),
            Points = c.Points,
            NumUnits = 1
        }).ToList().AsReadOnly();

    /// <inheritdoc />
    private protected override void RegisterOlderFiles(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        ClearInOlderFiles(state, "SUBCLU._coreRows", () => _coreRows = null);
        state.ResetWhenAbsent("SUBCLU._clusterLabels", () => _clusterLabels = null);
        state.ResetWhenAbsent("SUBCLU._normMeans", () => _normMeans = null);
        state.ResetWhenAbsent("SUBCLU._normStds", () => _normStds = null);
        state.ResetWhenAbsent("SUBCLU._trainingData", () => _trainingData = null);
        state.DeclareLayoutVersion("SUBCLU.Layout", 1, _ => KeepOnlyCoreRows());
    }

    // Older files have all scaled training rows. Keeps the core points. If the file has no labels, every cluster gets its own number as label.
    private void KeepOnlyCoreRows()
    {
        if (_trainingData is not { } rows) return;
        _trainingData = null;
        var clusters = _subspaceClusterInfos ?? new List<SubspaceClusterInfo>();
        var cores = clusters.SelectMany(cluster => cluster.CorePoints).Distinct().OrderBy(row => row).ToArray();
        _coreRows = ClusteringTensorOps.SelectRows(rows, cores);
        foreach (var cluster in clusters)
        {
            cluster.CorePoints = Array.ConvertAll(cluster.CorePoints, row => Array.BinarySearch(cores, row));
        }

        _clusterLabels ??= Enumerable.Range(0, clusters.Count == 0 ? 0 : clusters.Max(cluster => cluster.ClusterId) + 1).ToArray();
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (SUBCLU<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        ValidateFit(x);
        int n = x.Rows, d = x.Columns;
        NumFeatures = d;

        // Kailing, Kriegel and Kroeger (2004): the clusters of a subspace lie in the clusters of each subspace with one column
        // less, so a subspace is searched only if all of those have clusters, and only in the rows of the smallest of them.
        var found = new List<SubspaceClusterInfo>();
        int searched = 0;
        int most = _options.MaxSubspaceDimensions > 0 ? Math.Min(_options.MaxSubspaceDimensions, d) : d;
        var level = new Dictionary<string, (int[] Dimensions, int[] Rows)>();
        var candidates = Enumerable.Range(0, d).Select(c => (Dimensions: new[] { c }, Rows: Enumerable.Range(0, n).ToArray())).ToList();
        for (int size = 1; size <= most && candidates.Count > 0; size++)
        {
            searched += candidates.Count;
            if (_options.MaxSubspaces > 0 && searched > _options.MaxSubspaces)
            {
                throw new ArgumentException(
                    $"SUBCLU stopped: with {size} features at a time it has to search {searched} subspaces, more than MaxSubspaces " +
                    $"({_options.MaxSubspaces}). To train on this data, lower Epsilon, set MaxSubspaceDimensions to {size - 1} or less, use " +
                    "fewer features, or raise MaxSubspaces if there is time and memory for a longer search.");
            }

            var searches = new List<SubspaceClusterInfo>[candidates.Count];
            Parallel.For(0, searches.Length, i => searches[i] = Clusters(x, candidates[i].Dimensions, candidates[i].Rows));
            level = new Dictionary<string, (int[] Dimensions, int[] Rows)>();
            for (int i = 0; i < searches.Length; i++)
            {
                var clusters = searches[i];
                var dimensions = candidates[i].Dimensions;
                if (clusters.Count == 0) continue;
                foreach (var cluster in clusters)
                {
                    cluster.ClusterId = found.Count;
                    found.Add(cluster);
                }

                level[Key(dimensions)] = (dimensions, clusters.SelectMany(cluster => cluster.Points).OrderBy(row => row).ToArray());
            }

            candidates = Candidates(level);
        }

        _subspaceClusterInfos = found;
        Labels = ClusteringTensorOps.FromIntArray<T>(AssignLabels(n, found));
        NumClusters = (_clusterLabels ?? Array.Empty<int>()).Count(label => label >= 0);
        ComputeClusterCenters(x);

        // Only clusters that label a row take new rows.
        var cores = found.Where(cluster => _clusterLabels?[cluster.ClusterId] >= 0).SelectMany(cluster => cluster.CorePoints)
            .Distinct().OrderBy(row => row).ToArray();
        _coreRows = ClusteringTensorOps.SelectRows(x, cores);
        (_normMeans, _normStds) = (null, null);
        foreach (var cluster in found)
        {
            cluster.CorePoints = _clusterLabels?[cluster.ClusterId] >= 0
                ? cluster.CorePoints.Select(row => Array.BinarySearch(cores, row)).ToArray()
                : Array.Empty<int>();
        }

        IsTrained = true;
    }

    private static string Key(IEnumerable<int> dimensions) => string.Join(",", dimensions);

    // Joins the subspaces that differ only in their last column and keeps those whose parts all have clusters.
    private static List<(int[] Dimensions, int[] Rows)> Candidates(Dictionary<string, (int[] Dimensions, int[] Rows)> level)
    {
        var candidates = new List<(int[] Dimensions, int[] Rows)>();
        foreach (var group in level.Values.Select(subspace => subspace.Dimensions).GroupBy(dimensions => Key(dimensions.Take(dimensions.Length - 1))))
        {
            var members = group.ToArray();
            for (int i = 0; i < members.Length; i++)
            {
                for (int j = i + 1; j < members.Length; j++)
                {
                    var joined = members[i].Concat(new[] { members[j][members[j].Length - 1] }).OrderBy(column => column).ToArray();
                    var parts = joined.Select(left => Key(joined.Where(column => column != left))).ToArray();
                    if (parts.All(level.ContainsKey))
                    {
                        candidates.Add((joined, parts.Select(part => level[part].Rows).OrderBy(rows => rows.Length).First()));
                    }
                }
            }
        }

        return candidates;
    }

    // DBSCAN on some columns of some rows.
    private List<SubspaceClusterInfo> Clusters(Matrix<T> x, int[] dimensions, int[] rows)
    {
        var part = ClusteringTensorOps.SelectColumns(Tensor<T>.FromMatrix(ClusteringTensorOps.SelectRows(x, rows)), dimensions).ToMatrix();
        var model = new DBSCAN<T>(new DBSCANOptions<T>
        {
            Epsilon = _options.Epsilon, MinPoints = _options.MinPoints, DistanceMetric = _options.DistanceMetric
        });
        model.Train(part, new Vector<T>(part.Rows));
        var labels = ClusteringTensorOps.ToIntArray(model.Labels ?? throw new InvalidOperationException("DBSCAN returned no labels."));
        var core = new HashSet<int>(model.GetCoreSampleIndices());
        return Enumerable.Range(0, rows.Length).Where(i => labels[i] >= 0).GroupBy(i => labels[i]).OrderBy(cluster => cluster.Key)
            .Where(cluster => cluster.Count() >= _options.MinClusterSize)
            .Select(cluster => new SubspaceClusterInfo
            {
                Dimensions = dimensions,
                Points = new HashSet<int>(cluster.Select(i => rows[i])),
                CorePoints = cluster.Where(core.Contains).Select(i => rows[i]).ToArray()
            }).ToList();
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();
        ValidatePredictInput(x);
        if (_subspaceClusterInfos is null || _coreRows is null || _clusterLabels is null)
        {
            throw new InvalidOperationException("The model has no clusters. Train it first.");
        }

        if (_normMeans is not null && _normStds is not null) x = ClusteringTensorOps.Standardize(x, _normMeans, _normStds);

        // As in training: the first cluster of the largest subspace that reaches the row, with a core point within epsilon.
        var labels = Enumerable.Repeat(-1, x.Rows).ToArray();
        var rows = HostDoubles.Of(x);
        var cores = HostDoubles.Of(_coreRows);
        int d = x.Columns;
        foreach (var cluster in _subspaceClusterInfos.Where(c => _clusterLabels[c.ClusterId] >= 0).OrderByDescending(c => c.Dimensions.Length))
        {
            int size = cluster.Dimensions.Length;
            var distance = ClusterRowDistances.Between(_options.DistanceMetric, size);
            var points = cluster.CorePoints.SelectMany(core => cluster.Dimensions.Select(c => cores[core * d + c])).ToArray();
            Parallel.For(0, labels.Length, row =>
            {
                if (labels[row] >= 0) return;
                var values = cluster.Dimensions.Select(c => rows[row * d + c]).ToArray();
                for (int core = 0; core < cluster.CorePoints.Length; core++)
                {
                    if (!(distance(values, 0, points, core * size) <= _options.Epsilon)) continue;
                    labels[row] = _clusterLabels[cluster.ClusterId];
                    return;
                }
            });
        }

        return ClusteringTensorOps.FromIntArray<T>(labels);
    }

    // Each row gets its first cluster in the largest subspace that has one for it.
    private int[] AssignLabels(int n, List<SubspaceClusterInfo> clusters)
    {
        var owner = Enumerable.Repeat(-1, n).ToArray();
        foreach (var cluster in clusters.OrderByDescending(cluster => cluster.Dimensions.Length))
        {
            foreach (int row in cluster.Points)
            {
                if (owner[row] < 0) owner[row] = cluster.ClusterId;
            }
        }

        // Labels are 0..NumClusters-1 in order of first appearance; ClusterId numbers every subspace cluster,
        // including those that label no point
        _clusterLabels = Enumerable.Repeat(-1, clusters.Count).ToArray();
        int next = 0;
        for (int row = 0; row < n; row++)
        {
            if (owner[row] < 0) continue;
            if (_clusterLabels[owner[row]] < 0) _clusterLabels[owner[row]] = next++;
            owner[row] = _clusterLabels[owner[row]];
        }

        return owner;
    }

    private void ComputeClusterCenters(Matrix<T> x)
    {
        if (NumClusters == 0)
        {
            ClusterCenters = null;
            return;
        }

        // Mean of each cluster's members (labels outside [0, NumClusters) are ignored, empty clusters stay zero)
        ClusterCenters = ClusteringTensorOps.ClusterMeans(
            x, Labels ?? throw new InvalidOperationException("Labels has not been initialized."), NumClusters, out _);
    }

    private void ValidateFit(Matrix<T> x)
    {
        if (x.Rows == 0 || x.Columns == 0) throw new ArgumentException("Input data cannot be empty.");
        HostDoubles.RequireFinite(HostDoubles.Of(x), "Input data contains NaN or Infinity values.");
        if (!(_options.Epsilon > 0)) throw new ArgumentException($"Epsilon must be above 0, not {_options.Epsilon}.");
        if (_options.MinPoints < 1) throw new ArgumentException($"MinPoints must be at least 1, not {_options.MinPoints}.");
        if (_options.MinClusterSize < 1) throw new ArgumentException($"MinClusterSize must be at least 1, not {_options.MinClusterSize}.");
        if (_options.MaxSubspaceDimensions < 0)
        {
            throw new ArgumentException($"MaxSubspaceDimensions must be 0 (no limit) or more, not {_options.MaxSubspaceDimensions}.");
        }

        if (_options.MaxSubspaces < 0) throw new ArgumentException($"MaxSubspaces must be 0 (no limit) or more, not {_options.MaxSubspaces}.");

        if (_options.DistanceMetric is not (null or EuclideanDistance<T> or ManhattanDistance<T> or ChebyshevDistance<T> or MinkowskiDistance<T>))
        {
            throw new ArgumentException(
                $"SUBCLU cannot use {_options.DistanceMetric.Name}: it needs distances that never shrink when a column is added.");
        }
    }

    private void ValidatePredictInput(Matrix<T> x)
    {
        if (x.Columns != NumFeatures)
        {
            throw new ArgumentException($"Expected {NumFeatures} features, got {x.Columns}.");
        }
    }

    /// <summary>
    /// Internal cluster info including core points for prediction.
    /// </summary>
    private class SubspaceClusterInfo
    {
        public int ClusterId { get; set; }
        public int[] Dimensions { get; set; } = Array.Empty<int>();
        public HashSet<int> Points { get; set; } = new HashSet<int>();
        public int[] CorePoints { get; set; } = Array.Empty<int>(); // rows of _coreRows after the fit
    }
}
