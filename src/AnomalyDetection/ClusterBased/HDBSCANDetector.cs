using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.ClusterBased;

/// <summary>
/// Detects anomalies using HDBSCAN (Hierarchical DBSCAN).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> HDBSCAN is an improved version of DBSCAN that automatically
/// finds clusters of varying densities without requiring an epsilon parameter.
/// </para>
/// <para>
/// The algorithm works by (Campello, Moulavi and Sander 2013; Campello et al. 2015):
/// 1. Core distance of each point: the distance to its <c>minSamples</c>-th nearest other point
/// 2. Mutual reachability distance between two points: max(core distance of each, their distance divided by <c>alpha</c>)
/// 3. Minimum spanning tree of the mutual reachability graph, turned into a single-linkage tree
/// 4. Condensed tree: splits that leave fewer than <c>minClusterSize</c> points are points falling out of
///    their cluster, at lambda = 1 / distance
/// 5. GLOSH outlier score of each point: (lambda_max - lambda_point) / lambda_max, where lambda_point is the
///    lambda at which the point fell out of its cluster and lambda_max the largest lambda reached by any point
///    under that cluster. This matches <c>outlier_scores_</c> of the Python <c>hdbscan</c> package.
/// </para>
/// <para>
/// The contamination parameter only sets <see cref="AnomalyDetectorBase{T}.Threshold"/> from the GLOSH scores of
/// the training rows; it does not change the clustering. A new point is scored by the same rule
/// (<c>approximate_predict_scores</c> of <c>hdbscan</c>): it joins the training point with the smallest mutual
/// reachability distance to it at lambda = 1 / that distance and is scored against the cluster that point fell out
/// of; when the condensed tree has no cluster below the root, every new point scores 1. A row
/// identical to a training row gets that row's score.
/// </para>
/// <para>
/// Merges at the same distance are treated as one, as in the paper, so scores do not depend on the order of the rows and
/// identical rows score the same. The <c>hdbscan</c> package takes such ties in the order of a sort: there, a few scores
/// change when the rows are shuffled.
/// Scores are clamped to [0, 1].
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When clusters have varying densities
/// - When you don't want to tune epsilon
/// - Complex data structures with hierarchical cluster patterns
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Min cluster size: 5
/// - Min samples: the min cluster size
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Campello, R., et al. (2013). "Density-Based Clustering Based on Hierarchical Density Estimates." PAKDD.
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Clustering)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Density-Based Clustering Based on Hierarchical Density Estimates", "https://doi.org/10.1007/978-3-642-37456-2_14", Year = 2013, Authors = "Ricardo J. G. B. Campello, Davide Moulavi, Jörg Sander")]
public partial class HDBSCANDetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _minClusterSize;
    private readonly int? _minSamples;
    private readonly DistanceMetricType _metric;
    private readonly double _alpha;
    [Buffer]
    private Matrix<T>? _trainingData;
    // GLOSH score of every training row
    private Vector<T>? _outlierScores;
    // Core distance of every training row
    private Vector<T>? _coreDistances;
    // For each training row, the smallest exit distance of any point under the cluster it fell out of
    // (that cluster's lambda_max is 1 / this)
    private Vector<T>? _clusterDeathDistances;
    private int _nFeatures;
    // Index into a query's ascending distances to the training rows that gives its core distance, fixed at fit time
    // so a restored checkpoint scores the same whatever minSamples the receiving instance was constructed with
    private int _queryCoreIndex;
    // Whether the condensed tree has any cluster below the root (hdbscan's non-empty cluster_tree)
    private bool _hasClusters;

    // Scores are GLOSH since version 1; earlier versions scored nearest-neighbour distance over the max core
    // distance with a threshold calibrated on a different score, so their checkpoints are refused.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "The threshold was set on one score and applied to a different one; the score is now GLOSH.";

    /// <summary>
    /// Gets the minimum cluster size.
    /// </summary>
    public int MinClusterSize => _minClusterSize;

    /// <summary>
    /// Gets the minimum number of samples for core points, or null when it is the minimum cluster size.
    /// </summary>
    public int? MinSamples => _minSamples;

    /// <summary>
    /// Gets the distance between rows.
    /// </summary>
    public DistanceMetricType Metric => _metric;

    /// <summary>
    /// Gets the divisor of the distances between rows; core distances are not divided.
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Creates a new HDBSCAN anomaly detector.
    /// </summary>
    /// <param name="minClusterSize">Minimum size of clusters. Default is 5.</param>
    /// <param name="minSamples">
    /// The core distance of a row is the distance to its minSamples-th nearest other row. Null (default) uses
    /// <paramref name="minClusterSize"/>, as the hdbscan package does. Larger values call more rows noise.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="metric">The distance between rows. Default is Euclidean.</param>
    /// <param name="alpha">
    /// Divides the distances between rows, as in robust single linkage (Chaudhuri and Dasgupta 2010). Default is 1. It
    /// applies to new rows as well, where the hdbscan package leaves it out.
    /// </param>
    public HDBSCANDetector(int minClusterSize = 5, int? minSamples = null, double contamination = 0.1, int randomSeed = 42,
        DistanceMetricType metric = DistanceMetricType.Euclidean, double alpha = 1)
        : base(contamination, randomSeed)
    {
        if (minClusterSize < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(minClusterSize),
                "MinClusterSize must be at least 2. Recommended is 5.");
        }

        if (minSamples < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(minSamples),
                "MinSamples must be at least 1. Recommended is 5.");
        }

        if (!(alpha > 0) || double.IsInfinity(alpha))
        {
            throw new ArgumentOutOfRangeException(nameof(alpha), "Alpha must be positive and finite. Recommended is 1.");
        }

        _minClusterSize = minClusterSize;
        _minSamples = minSamples;
        _metric = RowDistances.Checked(metric);
        _alpha = alpha;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        var rows = RowDistances.Create(X, _metric);
        var core = new double[n];
        double[] exits = new double[n];
        double[] deaths = new double[n];
        double[] glosh = new double[n];
        bool hasClusters = false;
        if (n > 1)
        {
            int k = CoreNeighbourIndex(n);
            var nearest = rows.Nearest(rows.Fitted, k, true, out _);
            for (int i = 0; i < n; i++) core[i] = nearest[i * k + k - 1];
            var (left, right, linkDistances, sizes) = SingleLinkageTree(rows, core, _alpha);
            hasClusters = CondenseAndScore(left, right, linkDistances, sizes, n, exits, deaths, glosh);
        }

        var outlierScores = FromDoubles(glosh);

        // The threshold is a percentile of the fit-time GLOSH scores, which ScoreAnomalies reproduces exactly for
        // the training rows; contamination plays no part in the clustering above. Fitted state is replaced only
        // after every step above has succeeded, so a failed refit leaves the previous fit intact.
        SetThresholdFromContamination(outlierScores);

        _nFeatures = X.Columns;
        _trainingData = X;
        _queryCoreIndex = Math.Min(CoreNeighbourIndex(n), n - 1);
        _hasClusters = hasClusters;
        _coreDistances = FromDoubles(core);
        _clusterDeathDistances = FromDoubles(deaths);
        _outlierScores = outlierScores;
        _isFitted = true;
    }

    // hdbscan's neighbour count: min(minSamples, n - 1), at least 1. The core distance is the distance at this index
    // of a row's ascending distances, where index 0 is the point itself.
    private int CoreNeighbourIndex(int n) => Math.Max(1, Math.Min(_minSamples ?? _minClusterSize, n - 1));

    // Prim's algorithm on the dense mutual reachability graph (hdbscan's mst_linkage_core: starts at point 0, first
    // index on ties), edges sorted by weight (stable), then merged with union-find into a scipy-style linkage:
    // merge i joins clusters left[i] and right[i] at distance linkDistances[i] into node n + i of size sizes[i].
    private static (int[] Left, int[] Right, double[] LinkDistances, int[] Sizes) SingleLinkageTree(
        RowDistances rows, double[] core, double alpha)
    {
        int n = rows.Count;
        var distances = new double[n];
        var inTree = new bool[n];
        var current = new double[n];
        var source = new int[n];
        for (int j = 0; j < n; j++)
        {
            current[j] = double.PositiveInfinity;
        }

        var edgeFrom = new int[n - 1];
        var edgeTo = new int[n - 1];
        var edgeWeight = new double[n - 1];
        int currentNode = 0;
        for (int e = 0; e < n - 1; e++)
        {
            inTree[currentNode] = true;
            double newDistance = double.PositiveInfinity;
            int newNode = -1;
            int sourceNode = -1;
            rows.Fill(rows.Fitted, currentNode, distances);
            double coreCurrent = core[currentNode];
            for (int j = 0; j < n; j++)
            {
                if (inTree[j])
                {
                    continue;
                }

                double separation = distances[j];
                if (double.IsNaN(separation) || double.IsInfinity(separation))
                {
                    throw new ArgumentException(
                        $"The distance between training rows {currentNode} and {j} is not finite (the feature values are "
                        + "too large for their squared differences to be represented). Rescale the features before fitting.",
                        "X");
                }

                double mutualReachability = Math.Max(separation / alpha, Math.Max(coreCurrent, core[j]));
                if (mutualReachability < current[j])
                {
                    current[j] = mutualReachability;
                    source[j] = currentNode;
                }

                if (current[j] < newDistance)
                {
                    newDistance = current[j];
                    sourceNode = source[j];
                    newNode = j;
                }
            }

            if (newNode < 0)
            {
                // Unreachable with the finite distances Fit admits; never record a self-edge in its place
                throw new InvalidOperationException(
                    "HDBSCAN could not extend the minimum spanning tree: no finite mutual reachability distance.");
            }

            edgeFrom[e] = sourceNode;
            edgeTo[e] = newNode;
            edgeWeight[e] = newDistance;
            currentNode = newNode;
        }

        var order = new int[n - 1];
        for (int i = 0; i < order.Length; i++) order[i] = i;
        Array.Sort(order, (a, b) =>
        {
            int c = edgeWeight[a].CompareTo(edgeWeight[b]);
            return c != 0 ? c : a.CompareTo(b);
        });
        var parent = new int[2 * n - 1];
        var size = new int[2 * n - 1];
        for (int i = 0; i < parent.Length; i++)
        {
            parent[i] = -1;
            size[i] = i < n ? 1 : 0;
        }

        var left = new int[n - 1];
        var right = new int[n - 1];
        var linkDistances = new double[n - 1];
        var sizes = new int[n - 1];
        for (int i = 0; i < order.Length; i++)
        {
            int e = order[i];
            int a = FindRoot(parent, edgeFrom[e]);
            int b = FindRoot(parent, edgeTo[e]);
            int node = n + i;
            left[i] = a;
            right[i] = b;
            linkDistances[i] = edgeWeight[e];
            sizes[i] = size[a] + size[b];
            size[node] = sizes[i];
            parent[a] = node;
            parent[b] = node;
        }

        return (left, right, linkDistances, sizes);
    }

    private static int FindRoot(int[] parent, int x)
    {
        int root = x;
        while (parent[root] != -1)
        {
            root = parent[root];
        }

        while (x != root)
        {
            int next = parent[x];
            parent[x] = root;
            x = next;
        }

        return root;
    }

    // Condenses the single-linkage tree with minClusterSize (hdbscan's condense_tree), then fills, per point, the
    // distance at which it fell out of its cluster, that cluster's death distance (smallest exit distance anywhere
    // below it, i.e. 1 / lambda_max) and its GLOSH score. Returns whether any cluster below the root exists.
    // Distances are used instead of
    // lambdas so a zero distance (infinite lambda) needs no special value; 1 / distance is computed exactly as
    // hdbscan computes lambda.
    private bool CondenseAndScore(int[] left, int[] right, double[] linkDistances, int[] sizes, int n,
        double[] exits, double[] deaths, double[] glosh)
    {
        int root = 2 * n - 2;
        var relabel = new int[2 * n - 1];
        var ignore = new bool[2 * n - 1];
        relabel[root] = n;
        int nextLabel = n + 1;

        // Condensed tree rows: parent cluster, child (a point below n or a cluster from n on), distance
        var rowParent = new List<int>();
        var rowChild = new List<int>();
        var rowDistance = new List<double>();
        var pointCluster = new int[n];
        var pending = new Stack<int>();
        var parts = new List<int>();

        int Size(int node) => node < n ? 1 : sizes[node - n];

        void AddRow(int parentCluster, int child, double distance)
        {
            rowParent.Add(parentCluster);
            rowChild.Add(child);
            rowDistance.Add(distance);
        }

        // Every point under a runt subtree falls out of the cluster at this merge's distance
        void Drop(int subtree, int parentCluster, double distance)
        {
            pending.Push(subtree);
            while (pending.Count > 0)
            {
                int node = pending.Pop();
                if (node < n)
                {
                    exits[node] = distance;
                    pointCluster[node] = parentCluster;
                    AddRow(parentCluster, node, distance);
                }
                else
                {
                    ignore[node] = true;
                    pending.Push(left[node - n]);
                    pending.Push(right[node - n]);
                }
            }
        }

        // Merge nodes have larger ids than their children, so descending ids visit every parent before its children
        for (int node = root; node >= n; node--)
        {
            if (ignore[node])
            {
                continue;
            }

            // What is left of the cluster below this distance. Merges at the same distance happen at once (Campello et al.
            // 2013, section 3.2), so their parts are taken together instead of in the arbitrary order of a sort
            double distance = linkDistances[node - n];
            int cluster = relabel[node];
            parts.Clear();
            pending.Push(left[node - n]);
            pending.Push(right[node - n]);
            while (pending.Count > 0)
            {
                int part = pending.Pop();
                if (part >= n && linkDistances[part - n] == distance)
                {
                    ignore[part] = true;
                    pending.Push(left[part - n]);
                    pending.Push(right[part - n]);
                }
                else
                {
                    parts.Add(part);
                }
            }

            int clusters = parts.Count(part => Size(part) >= _minClusterSize);
            foreach (int part in parts)
            {
                if (Size(part) < _minClusterSize)
                {
                    Drop(part, cluster, distance);
                }
                else if (clusters == 1)
                {
                    relabel[part] = cluster;
                }
                else
                {
                    relabel[part] = nextLabel++;
                    AddRow(cluster, relabel[part], distance);
                }
            }
        }

        // Clusters are n .. nextLabel - 1 (index 0 = root). Death distance = smallest distance of any row under the
        // cluster (hdbscan's max lambda, propagated from descendants); a later row is never an ancestor's row.
        int clusterCount = nextLabel - n;
        var deathDistance = new double[clusterCount];
        for (int c = 0; c < clusterCount; c++)
        {
            deathDistance[c] = double.PositiveInfinity;
        }

        int rowCount = rowParent.Count;
        for (int t = 0; t < rowCount; t++)
        {
            int p = rowParent[t] - n;
            deathDistance[p] = Math.Min(deathDistance[p], rowDistance[t]);
        }

        for (int t = rowCount - 1; t >= 0; t--)
        {
            if (rowChild[t] >= n)
            {
                int p = rowParent[t] - n;
                deathDistance[p] = Math.Min(deathDistance[p], deathDistance[rowChild[t] - n]);
            }
        }

        for (int i = 0; i < n; i++)
        {
            deaths[i] = deathDistance[pointCluster[i] - n];
            glosh[i] = Glosh(exits[i], deaths[i]);
        }

        return clusterCount > 1;
    }

    // GLOSH (Campello et al. 2015, hdbscan's outlier_scores): (lambda_max - lambda) / lambda_max with
    // lambda = 1 / exitDistance and lambda_max = 1 / deathDistance; an infinite lambda scores 0, as in hdbscan.
    private static double Glosh(double exitDistance, double deathDistance)
    {
        if (exitDistance <= 0.0)
        {
            return 0.0;
        }

        if (deathDistance <= 0.0)
        {
            return 1.0;
        }

        double lambdaMax = 1.0 / deathDistance;
        double lambda = 1.0 / exitDistance;
        return Math.Min(1.0, Math.Max(0.0, (lambdaMax - lambda) / lambdaMax));
    }

    private static double[] ToDoubles(Vector<T> values) => AnomalyTensorOps.ToDoubles(values.AsTensor());

    private static Vector<T> FromDoubles(double[] values)
        => Tensor<double>.FromVector(Vector<double>.Wrap(values), new[] { values.Length }).Cast<T>().ToVector();

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        var trainingData = _trainingData;
        var outlierScores = _outlierScores;
        var coreDistances = _coreDistances;
        var clusterDeathDistances = _clusterDeathDistances;
        if (trainingData == null || outlierScores == null || coreDistances == null
            || clusterDeathDistances == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        int n = trainingData.Rows;
        var rows = RowDistances.Create(trainingData, _metric);
        var query = rows.Prepare(X);
        double[] core = ToDoubles(coreDistances);
        double[] deaths = ToDoubles(clusterDeathDistances);
        double[] glosh = ToDoubles(outlierScores);

        // A query's core distance counts the training points as if it were one of them (hdbscan's
        // approximate_predict: index minSamples of its ascending distances to the training rows); the index is
        // fitted state, not the live minSamples setting
        int k = _queryCoreIndex;
        bool hasClusters = _hasClusters;
        double alpha = _alpha;
        return FromDoubles(rows.Score(query, (_, distances) =>
        {
            // A training row (or an exact copy of one) gets its fit-time GLOSH score, which identical training rows share
            double exact = -1.0;
            for (int j = 0; j < n; j++)
            {
                if (distances[j] == 0.0) exact = Math.Max(exact, glosh[j]);
            }

            if (exact >= 0.0) return exact;

            // No cluster below the root: hdbscan's approximate_predict_scores scores every new point 1
            if (!hasClusters) return 1.0;

            double coreQuery = distances[RowDistances.Smallest(distances, n, k + 1, -1)[k]];

            // Training point with the smallest mutual reachability distance (closest raw distance, then first
            // index, on ties)
            int neighbour = 0;
            double bestReach = double.PositiveInfinity;
            double bestDistance = double.PositiveInfinity;
            for (int j = 0; j < n; j++)
            {
                double d = distances[j] / alpha;
                double reach = Math.Max(d, Math.Max(core[j], coreQuery));
                if (reach < bestReach || (reach == bestReach && d < bestDistance))
                {
                    bestReach = reach;
                    bestDistance = d;
                    neighbour = j;
                }
            }

            // The query joins the neighbour's cluster at lambda = 1 / bestReach and is scored against that cluster's
            // lambda_max, as approximate_predict_scores does (no cap at the neighbour's own exit); Glosh clamps the
            // score to [0, 1] where hdbscan would return a negative value for a query denser than the cluster
            return Glosh(bestReach, deaths[neighbour]);
        }));
    }
}
