using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.SpatialIndex;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Density;

/// <summary>
/// OPTICS (Ordering Points To Identify the Clustering Structure) implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// OPTICS is a density-based clustering algorithm that creates an ordering of points
/// based on their density-reachability. Unlike DBSCAN, it doesn't require a fixed
/// epsilon and can reveal hierarchical clustering structure.
/// </para>
/// <para>
/// Key concepts:
/// - Core distance: Minimum radius to include MinSamples points
/// - Reachability distance: max(core distance, distance to point)
/// - Cluster ordering: Sequence of points with reachability distances
/// </para>
/// <para><b>For Beginners:</b> OPTICS creates a "profile" of your data's cluster structure.
///
/// Imagine walking through a landscape:
/// - In dense areas (clusters), reachability is low
/// - At cluster boundaries, reachability spikes up
/// - This creates a "reachability plot" showing cluster structure
///
/// Benefits:
/// - No need to choose epsilon beforehand
/// - Can find clusters at multiple scales
/// - Better for clusters with varying densities
/// </para>
/// <para><b>Privacy:</b> a saved file contains all training rows, because the rule for new rows compares
/// with them. Do not share the file if the data is private.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new OPTICS&lt;double&gt;(new OPTICSOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("OPTICS: Ordering Points To Identify the Clustering Structure", "https://doi.org/10.1145/304181.304187", Year = 1999, Authors = "Mihael Ankerst, Markus M. Breunig, Hans-Peter Kriegel, Jorg Sander")]
public partial class OPTICS<T> : ClusteringBase<T>
{
    private readonly OPTICSOptions<T> _options;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _featureMeans;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _featureStds;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _normalizedClusterCenters;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _reachabilityDistances = new Vector<T>(0);
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _coreDistances = new Vector<T>(0);
    private int[] _ordering = Array.Empty<int>();
    private int[] _predecessor = Array.Empty<int>();

    // The clustered training points (standardized), their core distances and clusters: a new point joins the cluster
    // of the nearest of them whose core distance reaches it (issue #2825)
    private Matrix<T>? _clusteredRows;
    private Vector<T>? _clusteredCoreDistances;
    private int[]? _clusteredLabels;

    /// <summary>
    /// Noise label for points not in any cluster.
    /// </summary>
    public const int NoiseLabel = -1;

    /// <summary>
    /// Initializes a new OPTICS instance.
    /// </summary>
    /// <param name="options">The OPTICS options.</param>
    public OPTICS(OPTICSOptions<T>? options = null)
        : base(options ??= new OPTICSOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the reachability distances in ordering.
    /// </summary>
    public Vector<T> ReachabilityDistances => _reachabilityDistances;

    /// <summary>
    /// Gets the core distances for each point.
    /// </summary>
    public Vector<T> CoreDistances => _coreDistances;

    /// <summary>
    /// Gets the cluster ordering.
    /// </summary>
    public int[] Ordering => _ordering;

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (OPTICS<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    private protected override bool PredictsFromTrainingRows => true;

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int d = x.Columns;
        BuildCancellation.ThrowIfRequested();
        IsTrained = false;
        NumFeatures = d;

        if (n < _options.MinSamples)
        {
            throw new ArgumentException($"Need at least {_options.MinSamples} samples.");
        }

        RetainLabelledTrainingRows(x);

        // The rows as given, as in Ankerst et al. (1999) and scikit-learn. Files saved before this carry the means and
        // deviations their ordering was computed with, and keep them until they are trained again.
        _featureMeans = null;
        _featureStds = null;

        // Initialize arrays
        T infinity = NumOps.MaxValue;
        _reachabilityDistances = Engine.Fill(n, infinity);
        _ordering = new int[n];
        _predecessor = new int[n];
        var processed = new bool[n];

        for (int i = 0; i < n; i++)
        {
            _predecessor[i] = -1;
        }

        // Build spatial index
        var neighborFinder = CreateNeighborFinder(x);
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();

        // Compute core distances
        T maxEpsT = NumOps.FromDouble(_options.MaxEpsilon);
        var coreDistances = new List<T>(n);
        for (int i = 0; i < n; i++)
        {
            BuildCancellation.ThrowIfRequested();
            var query = GetRow(x, i);
            var neighbors = FindNeighbors(neighborFinder, x, query, maxEpsT);
            coreDistances.Add(neighbors.Count >= _options.MinSamples
                ? CoreDistance(x, query, neighbors, metric)
                : infinity);
        }

        _coreDistances = Rounded(Vector<T>.FromList(coreDistances).AsTensor()).ToVector();
        var isCore = ClusteringTensorOps.LessThanFlags(_coreDistances, infinity);

        // OPTICS ordering algorithm (seeds ordered by reachability, then index)
        int orderIndex = 0;
        var orderSeeds = new SortedSet<(T Reachability, int Index)>(
            Comparer<(T, int)>.Create(CompareSeeds));

        for (int i = 0; i < n; i++)
        {
            BuildCancellation.ThrowIfRequested();
            if (processed[i]) continue;

            processed[i] = true;
            _ordering[orderIndex++] = i;

            if (isCore[i])
            {
                UpdateSeeds(x, i, orderSeeds, processed, neighborFinder, maxEpsT);

                while (orderSeeds.Count > 0)
                {
                    BuildCancellation.ThrowIfRequested();
                    var (reachability, currentIdx) = orderSeeds.Min;
                    orderSeeds.Remove(orderSeeds.Min);

                    if (processed[currentIdx]) continue;

                    processed[currentIdx] = true;
                    _ordering[orderIndex++] = currentIdx;

                    if (isCore[currentIdx])
                    {
                        UpdateSeeds(x, currentIdx, orderSeeds, processed, neighborFinder, maxEpsT);
                    }
                }
            }
        }

        // Extract clusters
        ExtractClusters(n);
        var fitted = ClusteringTensorOps.ToIntArray(Labels ?? new Vector<T>(n));
        var clustered = Enumerable.Range(0, n).Where(i => fitted[i] >= 0 && isCore[i]).ToArray();
        _clusteredRows = ClusteringTensorOps.SelectRows(x, clustered);
        _clusteredCoreDistances = ClusteringTensorOps.SelectElements(_coreDistances, clustered);
        _clusteredLabels = clustered.Select(i => fitted[i]).ToArray();

        // Compute cluster centers (none when no cluster qualifies, so a refit never keeps the previous fit's centers)
        _normalizedClusterCenters = null;
        ComputeClusterCenters(x);

        IsTrained = true;
    }

    /// <summary>Distance from the query to its MinSamples-th nearest neighbor (or the farthest one when there are fewer).</summary>
    private T CoreDistance(Matrix<T> x, Vector<T> query, List<int> neighbors, IDistanceMetric<T> metric)
    {
        var rows = ClusteringTensorOps.SelectRows(x, neighbors.ToArray());
        var sorted = Engine.TensorMsort(ClusteringTensorOps.DistancesToPoint(metric, rows, query).AsTensor()).ToVector();
        return sorted[Math.Min(_options.MinSamples - 1, sorted.Length - 1)];
    }

    /// <summary>
    /// Distances to the decimals the type holds (15 for double, 6 for float), as scikit-learn rounds them: distances that are equal
    /// but for the rounding of their sums tie, and the row number decides the order.
    /// </summary>
    private static Tensor<T> Rounded(Tensor<T> distances)
    {
        int decimals = typeof(T) == typeof(Half) ? 3 : typeof(T) == typeof(float) ? 6 : 15;
        double[] values = AiDotNet.AnomalyDetection.AnomalyTensorOps.ToDoubles(distances);
        double undefined = Convert.ToDouble(MathHelper.GetNumericOperations<T>().MaxValue);
        for (int i = 0; i < values.Length; i++)
            if (values[i] < undefined) values[i] = Math.Round(values[i], decimals);
        return AiDotNet.AnomalyDetection.AnomalyTensorOps.FromDoubles<T>(values, distances.Shape.ToArray());
    }

    /// <summary>Seed order: reachability, then index.</summary>
    private int CompareSeeds((T Reachability, int Index) a, (T Reachability, int Index) b)
    {
        int cmp = NumOps.Compare(a.Reachability, b.Reachability);
        return cmp != 0 ? cmp : a.Index.CompareTo(b.Index);
    }

    private void UpdateSeeds(
        Matrix<T> x,
        int centerIdx,
        SortedSet<(T, int)> seeds,
        bool[] processed,
        object neighborFinder,
        T maxEps)
    {
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var centerPoint = GetRow(x, centerIdx);
        var candidates = FindNeighbors(neighborFinder, x, centerPoint, maxEps)
            .Where(neighborIdx => !processed[neighborIdx])
            .ToArray();
        if (candidates.Length == 0)
        {
            return;
        }

        // reach(o) = max(core(center), d(center, o)); keep the smaller of the old and new reachability
        T coreDist = _coreDistances[centerIdx];
        var distances = ClusteringTensorOps.DistancesToPoint(metric, ClusteringTensorOps.SelectRows(x, candidates), centerPoint);
        var reach = Rounded(Engine.TensorMax(distances.AsTensor(), coreDist));
        var current = ClusteringTensorOps.SelectElements(_reachabilityDistances, candidates).AsTensor();
        var improved = ClusteringTensorOps.ToBoolArray(Engine.TensorLessThan(reach, current).ToVector());

        var oldKeys = current.ToArray();
        var newKeys = reach.ToArray();
        for (int j = 0; j < candidates.Length; j++)
        {
            if (!improved[j]) continue;

            // Re-key the seed
            seeds.Remove((oldKeys[j], candidates[j]));
            _predecessor[candidates[j]] = centerIdx;
            seeds.Add((newKeys[j], candidates[j]));
        }

        _reachabilityDistances = Engine.Scatter(
            _reachabilityDistances.AsTensor(),
            Vector<int>.Wrap(candidates).AsTensor(),
            Engine.TensorWhere(Engine.TensorLessThan(reach, current), reach, current),
            0).ToVector();
    }

    private void ExtractClusters(int n)
    {
        int[] labels;
        int numClusters;
        if (_options.ExtractionMethod == OPTICSExtractionMethod.DbscanStyle)
        {
            labels = DbscanStyleLabels(NumOps.FromDouble(_options.ClusterEpsilon ?? _options.MaxEpsilon), out numClusters);
        }
        else
        {
            labels = XiLabels(n, out numClusters);
        }

        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        NumClusters = numClusters;
    }

    /// <summary>
    /// DBSCAN-style extraction along the ordering: a reachability jump above eps starts a cluster at a core point
    /// (core distance at most eps) and otherwise leaves noise; smaller reachabilities join the current cluster.
    /// </summary>
    private int[] DbscanStyleLabels(T eps, out int numClusters)
    {
        int n = _ordering.Length;
        var labels = new int[n];
        for (int i = 0; i < n; i++)
        {
            labels[i] = NoiseLabel;
        }

        if (n == 0)
        {
            numClusters = 0;
            return labels;
        }

        var reach = ClusteringTensorOps.SelectElements(_reachabilityDistances, _ordering).AsTensor();
        var core = ClusteringTensorOps.SelectElements(_coreDistances, _ordering).AsTensor();
        var jumps = ClusteringTensorOps.ToBoolArray(Engine.TensorGreaterThan(reach, eps).ToVector());
        var corePoints = ClusteringTensorOps.ToBoolArray(Engine.TensorMultiply(
            Engine.TensorLessThan(core, NumOps.MaxValue),
            Engine.ScalarMinusTensor(NumOps.One, Engine.TensorGreaterThan(core, eps))).ToVector());

        int currentCluster = 0;
        for (int i = 0; i < n; i++)
        {
            int pointIdx = _ordering[i];

            if (jumps[i])
            {
                // Start new cluster or noise
                if (corePoints[i])
                {
                    labels[pointIdx] = currentCluster;
                    currentCluster++;
                }
            }
            else if (currentCluster > 0)
            {
                // Assign to current cluster
                labels[pointIdx] = currentCluster - 1;
            }
        }

        numClusters = currentCluster;
        return labels;
    }

    /// <summary>Reachabilities in ordering order with undefined (infinite) values replaced by MaxEpsilon.</summary>
    private Tensor<T> OrderedReachability()
    {
        var reach = ClusteringTensorOps.SelectElements(_reachabilityDistances, _ordering).AsTensor();
        var defined = Engine.TensorLessThan(reach, NumOps.MaxValue);
        return Engine.TensorWhere(defined, reach, Engine.TensorFullLike(reach, NumOps.FromDouble(_options.MaxEpsilon)));
    }

    /// <summary>
    /// The ξ-steep cluster extraction of Ankerst et al. (1999, section 4.3), as scikit-learn's <c>cluster_optics_xi</c>
    /// implements it: steep down areas are kept with their maximum-in-between, each steep up area closes a cluster
    /// with every steep down area it can match (with the end-point adjustments and, when PredecessorCorrection is
    /// set, the predecessor correction), and clusters are labelled innermost first, a point keeping its first label.
    /// </summary>
    private int[] XiLabels(int n, out int numClusters)
    {
        var labels = new int[n];
        for (int i = 0; i < n; i++)
        {
            labels[i] = NoiseLabel;
        }

        numClusters = 0;
        if (n == 0)
        {
            return labels;
        }

        int minSamples = _options.MinSamples;
        // scikit-learn's min_cluster_size: unset (a fraction of 0) falls back to min_samples, the paper's MinPts; a
        // fraction is max(2, int(fraction * n)), truncated as scikit-learn truncates it, and a run qualifies when it
        // is at least that long (issue #2884).
        int minClusterSize = _options.MinClusterSizeFraction > 0
            ? Math.Max(2, (int)(n * _options.MinClusterSizeFraction))
            : Math.Max(2, minSamples);
        double xiComplement = 1 - _options.Xi;

        // Reachability plot with undefined reachability as infinity, and a closing infinity
        double undefined = NumOps.ToDouble(NumOps.MaxValue);
        var ordered = ClusteringTensorOps.SelectElements(_reachabilityDistances, _ordering).AsTensor().Contiguous().Cast<double>().ToArray();
        var plot = new double[n + 1];
        var predecessor = new int[n];
        for (int i = 0; i < n; i++)
        {
            plot[i] = ordered[i] >= undefined ? double.PositiveInfinity : ordered[i];
            predecessor[i] = _predecessor[_ordering[i]];
        }

        plot[n] = double.PositiveInfinity;

        var steepUp = new bool[n];
        var steepDown = new bool[n];
        var downward = new bool[n];
        var upward = new bool[n];
        for (int i = 0; i < n; i++)
        {
            double ratio = plot[i] / plot[i + 1];
            if (double.IsNaN(ratio)) continue;
            steepUp[i] = ratio <= xiComplement;
            steepDown[i] = ratio >= 1 / xiComplement;
            downward[i] = ratio > 1;
            upward[i] = ratio < 1;
        }

        var downAreas = new List<SteepDownArea>();
        var clusters = new List<(int Start, int End)>();
        int index = 0;
        double mib = 0.0;
        for (int steep = 0; steep < n; steep++)
        {
            if (!(steepUp[steep] || steepDown[steep]) || steep < index) continue;

            for (int i = index; i <= steep; i++) mib = Math.Max(mib, plot[i]);
            downAreas = FilterDownAreas(downAreas, mib, xiComplement, plot);
            if (steepDown[steep])
            {
                int end = ExtendRegion(steepDown, upward, steep, minSamples);
                downAreas.Add(new SteepDownArea(steep, end));
                index = end + 1;
                mib = plot[index];
                continue;
            }

            int upStart = steep;
            int upEnd = ExtendRegion(steepUp, downward, upStart, minSamples);
            index = upEnd + 1;
            mib = plot[index];

            var closed = new List<(int Start, int End)>();
            foreach (var down in downAreas)
            {
                int start = down.Start, end = upEnd;
                if (plot[end + 1] * xiComplement < down.Mib) continue;

                double downMax = plot[down.Start];
                if (downMax * xiComplement >= plot[end + 1])
                {
                    while (plot[start + 1] > plot[end + 1] && start < down.End) start++;
                }
                else if (plot[end + 1] * xiComplement >= downMax)
                {
                    while (plot[end - 1] > downMax && end > upStart) end--;
                }

                if (_options.PredecessorCorrection && !CorrectPredecessor(plot, predecessor, ref start, ref end)) continue;
                if (end - start + 1 < minClusterSize || start > down.End || end < upStart) continue;
                closed.Add((start, end));
            }

            closed.Reverse();
            clusters.AddRange(closed);
        }

        // Label clusters in order; a cluster overlapping an already labelled one is skipped
        var byPosition = new int[n];
        for (int i = 0; i < n; i++) byPosition[i] = NoiseLabel;
        foreach (var (start, end) in clusters)
        {
            bool free = true;
            for (int i = start; i <= end && free; i++) free = byPosition[i] == NoiseLabel;
            if (!free) continue;
            for (int i = start; i <= end; i++) byPosition[i] = numClusters;
            numClusters++;
        }

        for (int i = 0; i < n; i++) labels[_ordering[i]] = byPosition[i];
        return labels;
    }

    /// <summary>A steep down area of the reachability plot and the largest reachability seen since it.</summary>
    private sealed class SteepDownArea
    {
        public SteepDownArea(int start, int end)
        {
            Start = start;
            End = end;
        }

        public int Start { get; }

        public int End { get; }

        public double Mib { get; set; }
    }

    /// <summary>
    /// Extends a steep area from <paramref name="start"/>: steep points extend it, up to minSamples consecutive
    /// non-steep points in the same direction are tolerated, a point in the other direction ends it.
    /// </summary>
    private static int ExtendRegion(bool[] steep, bool[] otherWay, int start, int minSamples)
    {
        int nonSteep = 0, end = start;
        for (int index = start; index < steep.Length; index++)
        {
            if (steep[index])
            {
                nonSteep = 0;
                end = index;
            }
            else if (!otherWay[index])
            {
                if (++nonSteep > minSamples) break;
            }
            else
            {
                return end;
            }
        }

        return end;
    }

    /// <summary>Drops the steep down areas the maximum-in-between rose above and raises the others' maximum.</summary>
    private static List<SteepDownArea> FilterDownAreas(List<SteepDownArea> areas, double mib, double xiComplement, double[] plot)
    {
        if (double.IsInfinity(mib)) return new List<SteepDownArea>();
        var kept = areas.Where(area => mib <= plot[area.Start] * xiComplement).ToList();
        foreach (var area in kept) area.Mib = Math.Max(area.Mib, mib);
        return kept;
    }

    /// <summary>
    /// Shrinks a cluster's end until its last point's predecessor lies inside the cluster (or the end's reachability
    /// drops below the start's); false when nothing is left.
    /// </summary>
    private bool CorrectPredecessor(double[] plot, int[] predecessor, ref int start, ref int end)
    {
        while (start < end)
        {
            if (plot[start] > plot[end]) return true;
            int p = predecessor[end];
            for (int i = start; i < end; i++)
            {
                if (_ordering[i] == p) return true;
            }

            end--;
        }

        return false;
    }

    private object CreateNeighborFinder(Matrix<T> x)
    {
        var algorithm = _options.Algorithm;

        if (algorithm == NeighborAlgorithm.Auto)
        {
            if (x.Columns > 20)
            {
                algorithm = NeighborAlgorithm.BallTree;
            }
            else if (x.Rows < 50)
            {
                algorithm = NeighborAlgorithm.BruteForce;
            }
            else
            {
                algorithm = NeighborAlgorithm.KDTree;
            }
        }

        switch (algorithm)
        {
            case NeighborAlgorithm.KDTree:
                var kdTree = new KDTree<T>(_options.DistanceMetric, _options.LeafSize);
                kdTree.Build(x);
                return kdTree;

            case NeighborAlgorithm.BallTree:
                var ballTree = new BallTree<T>(_options.DistanceMetric, _options.LeafSize);
                ballTree.Build(x);
                return ballTree;

            case NeighborAlgorithm.BruteForce:
            default:
                return x;
        }
    }

    private List<int> FindNeighbors(object neighborFinder, Matrix<T> data, Vector<T> query, T epsilon)
    {
        if (neighborFinder is KDTree<T> kdTree)
        {
            var results = kdTree.QueryRadius(query, epsilon);
            return results.Select(r => r.Index).ToList();
        }
        else if (neighborFinder is BallTree<T> ballTree)
        {
            var results = ballTree.QueryRadius(query, epsilon);
            return results.Select(r => r.Index).ToList();
        }
        else
        {
            return FindNeighborsBruteForce(data, query, epsilon);
        }
    }

    private List<int> FindNeighborsBruteForce(Matrix<T> data, Vector<T> query, T epsilon)
    {
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var within = ClusteringTensorOps.LessOrEqualFlags(ClusteringTensorOps.DistancesToPoint(metric, data, query), epsilon);

        var neighbors = new List<int>();
        for (int i = 0; i < within.Length; i++)
        {
            if (within[i])
            {
                neighbors.Add(i);
            }
        }

        return neighbors;
    }

    private void ComputeClusterCenters(Matrix<T> x)
    {
        if (NumClusters <= 0 || Labels is null)
        {
            ClusterCenters = null;
            return;
        }

        // Mean of each cluster's members (noise is ignored; empty clusters stay at zero)
        ClusterCenters = ClusteringTensorOps.ClusterMeans(x, Labels, NumClusters, out _);
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();

        // A training row keeps its fitted label; any other row joins the cluster of the nearest clustered point whose
        // core distance reaches it, or is noise
        return PredictKeepingTrainingLabels(x, AssignByCoreReach);
    }

    /// <summary>
    /// OPTICS's rule for a new point: it is directly density-reachable from a clustered point p when it lies within
    /// p's core distance (p's MinSamples-neighbourhood), and joins the cluster of the nearest such p; with none it is
    /// noise. Distances are measured in the space the ordering was computed in.
    /// </summary>
    private int[] AssignByCoreReach(Matrix<T> x)
    {
        var assigned = Enumerable.Repeat(NoiseLabel, x.Rows).ToArray();
        if (_clusteredRows is null || _clusteredCoreDistances is null || _clusteredLabels is null
            || _clusteredRows.Rows == 0 || x.Rows == 0)
        {
            return assigned;
        }

        var rows = _featureMeans is not null && _featureStds is not null
            ? ClusteringTensorOps.Standardize(x, _featureMeans, _featureStds)
            : x;
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var distances = Tensor<T>.FromMatrix(metric.ComputePairwise(rows, _clusteredRows));

        // Distances beyond a point's core distance are pushed out of reach before taking the nearest
        var core = Engine.TensorBroadcastTo(
            Tensor<T>.FromVector(_clusteredCoreDistances, new[] { 1, _clusteredRows.Rows }), new[] { x.Rows, _clusteredRows.Rows });
        var outOfReach = Engine.TensorGreaterThan(distances, core);
        var reachable = Engine.TensorWhere(outOfReach, Engine.TensorFullLike(distances, NumOps.MaxValue), distances).ToMatrix();
        var nearest = ClusteringTensorOps.ArgMinRows(reachable);
        var reached = ClusteringTensorOps.LessThanFlags(ClusteringTensorOps.MinRows(reachable), NumOps.MaxValue);
        for (int i = 0; i < assigned.Length; i++)
        {
            if (reached[i]) assigned[i] = _clusteredLabels[nearest[i]];
        }

        return assigned;
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets the reachability plot data.
    /// </summary>
    /// <returns>Array of (ordering index, reachability distance) tuples.</returns>
    public (int Index, T Reachability)[] GetReachabilityPlot()
    {
        ValidateIsTrained();

        if (_ordering.Length == 0)
        {
            return Array.Empty<(int, T)>();
        }

        // Undefined (infinite) reachabilities are plotted at MaxEpsilon
        var reach = OrderedReachability().ToArray();
        return _ordering.Zip(reach, (pointIdx, r) => (pointIdx, r)).ToArray();
    }

    /// <summary>
    /// Extracts clusters at a different epsilon value.
    /// </summary>
    /// <param name="epsilon">New epsilon for cluster extraction.</param>
    /// <returns>New cluster labels.</returns>
    public Vector<T> ExtractClustersAtEpsilon(double epsilon)
    {
        ValidateIsTrained();

        return ClusteringTensorOps.FromIntArray<T>(DbscanStyleLabels(NumOps.FromDouble(epsilon), out _));
    }
}
