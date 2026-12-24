using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.SpatialIndex;
using AiDotNet.Enums;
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
/// <para>
/// The results are those of scikit-learn's OPTICS. Distances are in the units of the data, so scale the columns first
/// (<c>ConfigurePreprocessing</c>) if they have different units.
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
public partial class OPTICS<T> : ClusteringBase<T>, ITrainingNoticeSource
{
    private readonly OPTICSOptions<T> _options;
    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _reachabilityDistances;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _coreDistances;
    private int[] _ordering = Array.Empty<int>();
    private int[] _predecessor = Array.Empty<int>();
    private int[] _hierarchyStarts = Array.Empty<int>();
    private int[] _hierarchyEnds = Array.Empty<int>();

    // The clustered training points, their core distances and clusters: a new point joins the cluster of the nearest of
    // them whose core distance reaches it (issue #2825).
    private Matrix<T>? _clusterPoints;
    private Vector<T>? _clusteredCoreDistances;
    private int[]? _clusteredLabels;

    // Only in files of releases up to 0.236, which scaled the rows before the fit.
    private Vector<T>? _featureMeans;
    private Vector<T>? _featureStds;
    private Matrix<T>? _normalizedClusterCenters;

    // Only in files of versions between that release and this one: the clustered training points in the scaled space.
    private Matrix<T>? _clusteredRows;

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
    /// Gets the reachability distance of each training row. It is infinite for a row that no core point reaches.
    /// </summary>
    public Vector<T> ReachabilityDistances => _reachabilityDistances ?? new Vector<T>(0);

    /// <summary>
    /// Gets the core distance of each training row. It is infinite for a row that is not a core point.
    /// </summary>
    public Vector<T> CoreDistances => _coreDistances ?? new Vector<T>(0);

    /// <summary>
    /// Gets the cluster ordering.
    /// </summary>
    public int[] Ordering => _ordering;

    /// <summary>
    /// Gets the training row that each row was reached from, or -1.
    /// </summary>
    public int[] Predecessors => _predecessor;

    /// <summary>
    /// Gets all clusters of the ξ method, also those that contain others, as the first and last position in
    /// <see cref="Ordering"/>. A smaller cluster comes before the one that contains it.
    /// </summary>
    public (int Start, int End)[] ClusterHierarchy => _hierarchyStarts.Zip(_hierarchyEnds, (start, end) => (start, end)).ToArray();

    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices
        => _reachabilityDistances is { Length: > 1 } && HostDoubles.Of(_reachabilityDistances).All(double.IsInfinity)
            ? new[] { "OPTICS found no row within MaxEpsilon of a core point, so every row is noise. Increase MaxEpsilon or lower MinSamples." }
            : Array.Empty<string>();

    /// <inheritdoc />
    private protected override void RegisterOlderFiles(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        ClearInOlderFiles(state, "OPTICS._clusterPoints", () => _clusterPoints = null);
        state.ResetWhenAbsent("OPTICS._clusteredRows", () => _clusteredRows = null);
    }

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
        x = TrainingColumns(x);
        int n = x.Rows, d = x.Columns;
        NumFeatures = d;
        ValidateFit(n);
        RetainLabelledTrainingRows(x);

        var index = RowIndex.Create(x, _options.DistanceMetric, _options.Algorithm, _options.LeafSize);
        var rows = HostDoubles.Of(x);
        double[] core = FindCoreDistances(index, rows, n, d);
        double[] reachability = Order(index, rows, core, n, d);
        _coreDistances = HostDoubles.ToVector<T>(core);
        _reachabilityDistances = HostDoubles.ToVector<T>(reachability);

        ExtractClusters(n, reachability, core);
        var fitted = ClusteringTensorOps.ToIntArray(Labels ?? new Vector<T>(n));
        var clustered = Enumerable.Range(0, n).Where(i => fitted[i] >= 0 && !double.IsInfinity(core[i])).ToArray();
        (_featureMeans, _featureStds, _normalizedClusterCenters, _clusteredRows) = (null, null, null, null);
        _clusterPoints = ClusteringTensorOps.SelectRows(x, clustered);
        _clusteredCoreDistances = ClusteringTensorOps.SelectElements(_coreDistances, clustered);
        _clusteredLabels = clustered.Select(i => fitted[i]).ToArray();

        // Mean of each cluster's members, and none without clusters.
        ClusterCenters = NumClusters > 0 && Labels is not null
            ? ClusteringTensorOps.ClusterMeans(x, Labels, NumClusters, out _)
            : null;
        IsTrained = true;
    }

    private void ValidateFit(int n)
    {
        if (_options.MinSamples < 2) throw new ArgumentException($"MinSamples must be at least 2, not {_options.MinSamples}.");
        if (n < _options.MinSamples) throw new ArgumentException($"OPTICS needs at least MinSamples = {_options.MinSamples} rows, not {n}.");
        if (!(_options.MaxEpsilon >= 0)) throw new ArgumentException($"MaxEpsilon must be zero or more, not {_options.MaxEpsilon}.");
        if (!(_options.Xi >= 0 && _options.Xi < 1)) throw new ArgumentException($"Xi must be at least 0 and below 1, not {_options.Xi}.");
        if (!(_options.MinClusterSizeFraction >= 0 && _options.MinClusterSizeFraction <= 1))
        {
            throw new ArgumentException($"MinClusterSizeFraction must be between 0 and 1, not {_options.MinClusterSizeFraction}.");
        }

        if (_options.MinClusterSize is { } size)
        {
            if (size < 2 || size > n) throw new ArgumentException($"MinClusterSize must be between 2 and the number of rows ({n}), not {size}.");
            if (_options.MinClusterSizeFraction > 0) throw new ArgumentException("Set MinClusterSize or MinClusterSizeFraction, not both.");
        }

        if (_options.ClusterEpsilon is { } epsilon) ValidateEpsilon(epsilon);
    }

    // The ordering knows nothing beyond MaxEpsilon.
    private void ValidateEpsilon(double epsilon)
    {
        if (!(epsilon >= 0 && epsilon <= _options.MaxEpsilon))
        {
            throw new ArgumentException($"The epsilon for clusters must be between 0 and MaxEpsilon ({_options.MaxEpsilon}), not {epsilon}.");
        }
    }

    // The distance of each row to its MinSamples-th nearest one, counting itself.
    private double[] FindCoreDistances(RowIndex index, double[] rows, int n, int d)
    {
        var core = new double[n];
        var threads = new ParallelOptions { MaxDegreeOfParallelism = index.Threads(_options.NumJobs) };
        Parallel.For(0, n, threads, i =>
        {
            var nearest = index.NearestSorted(new ArraySegment<double>(rows, i * d, d).ToArray(), _options.MinSamples);
            double distance = nearest[nearest.Length - 1].Distance;
            core[i] = distance > _options.MaxEpsilon ? double.PositiveInfinity : Rounded(distance);
        });
        return core;
    }

    // Walks through the rows, next the one that is easiest to reach, and returns the reachabilities.
    private double[] Order(RowIndex index, double[] rows, double[] core, int n, int d)
    {
        var distance = ClusterRowDistances.Between(_options.DistanceMetric, d);
        var reachability = Enumerable.Repeat(double.PositiveInfinity, n).ToArray();
        _predecessor = Enumerable.Repeat(-1, n).ToArray();
        _ordering = new int[n];
        var left = Enumerable.Range(0, n).ToList();
        var processed = new bool[n];
        var near = new List<int>();
        bool all = double.IsPositiveInfinity(_options.MaxEpsilon);
        for (int position = 0; position < n; position++)
        {
            int next = 0;
            for (int i = 1; i < left.Count; i++)
            {
                if (reachability[left[i]] < reachability[left[next]]) next = i;
            }

            int point = left[next];
            left.RemoveAt(next);
            processed[point] = true;
            _ordering[position] = point;
            if (double.IsInfinity(core[point])) continue;

            near.Clear();
            if (!all) index.WithinRadius(rows, point * d, _options.MaxEpsilon, near);
            foreach (int row in all ? left : near)
            {
                if (processed[row]) continue;
                double reach = Rounded(Math.Max(core[point], distance(rows, point * d, rows, row * d)));
                if (!(reach < reachability[row])) continue;
                reachability[row] = reach;
                _predecessor[row] = point;
            }
        }

        return reachability;
    }

    // To 15 decimals like scikit-learn, so that equal distances calculated in another order stay equal.
    private static double Rounded(double distance)
    {
        double scaled = distance * 1e15;
        return double.IsInfinity(scaled) ? distance : Math.Round(scaled, MidpointRounding.ToEven) / 1e15;
    }

    private void ExtractClusters(int n, double[] reachability, double[] core)
    {
        int[] labels;
        int numClusters;
        if (_options.ExtractionMethod == OPTICSExtractionMethod.DbscanStyle)
        {
            labels = DbscanStyleLabels(_options.ClusterEpsilon ?? _options.MaxEpsilon, reachability, core, out numClusters);
            _hierarchyStarts = _hierarchyEnds = Array.Empty<int>();
        }
        else
        {
            labels = XiLabels(n, reachability, out numClusters);
        }

        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        NumClusters = numClusters;
    }

    /// <summary>
    /// DBSCAN-style extraction along the ordering: a reachability jump above eps starts a cluster at a core point
    /// (core distance at most eps) and otherwise leaves noise; smaller reachabilities join the current cluster.
    /// </summary>
    private int[] DbscanStyleLabels(double eps, double[] reachability, double[] core, out int numClusters)
    {
        var labels = Enumerable.Repeat(NoiseLabel, _ordering.Length).ToArray();
        numClusters = 0;
        foreach (int row in _ordering)
        {
            bool jump = reachability[row] > eps;
            if (jump && core[row] <= eps) numClusters++;
            else if (jump) continue;
            labels[row] = numClusters - 1;
        }

        return labels;
    }

    /// <summary>
    /// The ξ-steep cluster extraction of Ankerst et al. (1999, section 4.3), as scikit-learn's <c>cluster_optics_xi</c>
    /// implements it: steep down areas are kept with their maximum-in-between, each steep up area closes a cluster
    /// with every steep down area it can match (with the end-point adjustments and, when PredecessorCorrection is
    /// set, the predecessor correction), and clusters are labelled innermost first, a point keeping its first label.
    /// </summary>
    private int[] XiLabels(int n, double[] reachability, out int numClusters)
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
        int minClusterSize = _options.MinClusterSize ?? (_options.MinClusterSizeFraction > 0
            ? Math.Max(2, (int)(n * _options.MinClusterSizeFraction))
            : minSamples);
        double xiComplement = 1 - _options.Xi;

        // Reachability plot with undefined reachability as infinity, and a closing infinity
        var plot = new double[n + 1];
        var predecessor = new int[n];
        for (int i = 0; i < n; i++)
        {
            plot[i] = reachability[_ordering[i]];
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

        _hierarchyStarts = clusters.Select(cluster => cluster.Start).ToArray();
        _hierarchyEnds = clusters.Select(cluster => cluster.End).ToArray();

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

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        if (_clusterPoints is null && _clusteredRows is not null)
        {
            return PredictKeepingTrainingLabels(x, rows => AssignByCoreReach(
                _featureMeans is not null && _featureStds is not null ? ClusteringTensorOps.Standardize(rows, _featureMeans, _featureStds) : rows));
        }

        if (_clusterPoints is null) return PredictByCenters(x, _featureMeans, _featureStds, _normalizedClusterCenters);

        // A training row keeps its fitted label; any other row joins the cluster of the nearest clustered point whose
        // core distance reaches it, or is noise
        return PredictKeepingTrainingLabels(x, AssignByCoreReach);
    }

    /// <summary>
    /// OPTICS's rule for a new point: it is directly density-reachable from a clustered point p when it lies within
    /// p's core distance (p's MinSamples-neighbourhood), and joins the cluster of the nearest such p; with none it is
    /// noise.
    /// </summary>
    private int[] AssignByCoreReach(Matrix<T> x)
    {
        var assigned = Enumerable.Repeat(NoiseLabel, x.Rows).ToArray();
        if ((_clusterPoints ?? _clusteredRows) is not { Rows: > 0 } clustered || _clusteredCoreDistances is null || _clusteredLabels is not { } labels) return assigned;
        int d = x.Columns;
        double[] rows = HostDoubles.Of(x), points = HostDoubles.Of(clustered);
        double[] core = HostDoubles.Of(_clusteredCoreDistances).Select(Rounded).ToArray();
        var distance = ClusterRowDistances.Between(_options.DistanceMetric, d);
        Parallel.For(0, assigned.Length, i =>
        {
            double nearest = double.PositiveInfinity;
            for (int p = 0; p < core.Length; p++)
            {
                double between = Rounded(distance(rows, i * d, points, p * d));
                if (!(between <= core[p] && between < nearest)) continue;
                nearest = between;
                assigned[i] = labels[p];
            }
        });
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
    /// <returns>The training rows in the order they were visited, each with its reachability distance.</returns>
    public (int Index, T Reachability)[] GetReachabilityPlot()
    {
        ValidateIsTrained();

        var distances = ReachabilityDistances.ToArray();
        return _ordering.Select(row => (row, distances[row])).ToArray();
    }

    /// <summary>
    /// Extracts clusters at a different epsilon value.
    /// </summary>
    /// <param name="epsilon">New epsilon for cluster extraction.</param>
    /// <returns>New cluster labels.</returns>
    public Vector<T> ExtractClustersAtEpsilon(double epsilon)
    {
        ValidateIsTrained();

        ValidateEpsilon(epsilon);
        return ClusteringTensorOps.FromIntArray<T>(DbscanStyleLabels(
            epsilon, HostDoubles.Of(ReachabilityDistances), HostDoubles.Of(CoreDistances), out _));
    }
}
