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
/// 2. Mutual reachability distance between two points: max(core distance of each, their distance)
/// 3. Minimum spanning tree of the mutual reachability graph, turned into a single-linkage tree
/// 4. Condensed tree: splits that leave fewer than <c>minClusterSize</c> points are points falling out of
///    their cluster, at lambda = 1 / distance
/// 5. Flat clusters by excess-of-mass stability (the root is never selected)
/// 6. GLOSH outlier score of each point: (lambda_max - lambda_point) / lambda_max, where lambda_point is the
///    lambda at which the point fell out of its cluster and lambda_max the largest lambda reached by any point
///    under that cluster. This matches <c>outlier_scores_</c> of the Python <c>hdbscan</c> package.
/// </para>
/// <para>
/// The contamination parameter only sets <see cref="AnomalyDetectorBase{T}.Threshold"/> from the GLOSH scores of
/// the training rows; it does not change the clustering. A new point is scored by the same rule
/// (<c>approximate_predict_scores</c> of <c>hdbscan</c>): it joins the training point with the smallest mutual
/// reachability distance to it at lambda = 1 / that distance (no later than that point itself falls out), and is
/// scored against the cluster that point fell out of. A row identical to a training row gets that row's fit-time
/// score. Scores lie in [0, 1].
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
/// - Min samples: 5
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Campello, R., et al. (2013). "Density-Based Clustering Based on Hierarchical Density Estimates." PAKDD.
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
    private readonly int _minSamples;
    [Buffer]
    private Matrix<T>? _trainingData;
    // Flat clustering of the training rows by excess-of-mass selection, -1 for noise
    private int[]? _labels;
    // GLOSH score of every training row
    private Vector<T>? _outlierScores;
    // Core distance of every training row
    private Vector<T>? _coreDistances;
    // Mutual reachability distance at which each training row fell out of its condensed-tree cluster
    // (its lambda is 1 / this; 0 means it never fell out)
    private Vector<T>? _exitDistances;
    // For each training row, the smallest exit distance of any point under the cluster it fell out of
    // (that cluster's lambda_max is 1 / this)
    private Vector<T>? _clusterDeathDistances;
    private int _nFeatures;

    // Scores are GLOSH since version 1; earlier versions scored nearest-neighbour distance over the max core
    // distance with a threshold calibrated on a different score, so their checkpoints are refused.
    private protected override int ScoringVersion => 1;

    /// <summary>
    /// Gets the minimum cluster size.
    /// </summary>
    public int MinClusterSize => _minClusterSize;

    /// <summary>
    /// Gets the minimum number of samples for core points.
    /// </summary>
    public int MinSamples => _minSamples;

    /// <summary>
    /// Creates a new HDBSCAN anomaly detector.
    /// </summary>
    /// <param name="minClusterSize">Minimum size of clusters. Default is 5.</param>
    /// <param name="minSamples">Minimum number of samples for core points. Default is 5.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public HDBSCANDetector(int minClusterSize = 5, int minSamples = 5, double contamination = 0.1, int randomSeed = 42)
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

        _minClusterSize = minClusterSize;
        _minSamples = minSamples;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        _nFeatures = X.Columns;
        _trainingData = X;
        int n = X.Rows;

        var points = AnomalyTensorOps.ToTensor(X);
        double[] distances = ToDoubles(AnomalyTensorOps.PairwiseDistances(points, points));
        double[] core = new double[n];
        double[] exits = new double[n];
        double[] deaths = new double[n];
        double[] glosh = new double[n];
        int[] labels = new int[n];
        for (int i = 0; i < n; i++)
        {
            labels[i] = -1;
        }

        if (n > 1)
        {
            int k = CoreNeighbourIndex(n);
            double[] row = new double[n];
            for (int i = 0; i < n; i++)
            {
                Array.Copy(distances, (long)i * n, row, 0, n);
                Array.Sort(row);
                core[i] = row[k];
            }

            var (left, right, linkDistances, sizes) = SingleLinkageTree(distances, core, n);
            CondenseAndScore(left, right, linkDistances, sizes, n, exits, deaths, glosh, labels);
        }

        _coreDistances = FromDoubles(core);
        _exitDistances = FromDoubles(exits);
        _clusterDeathDistances = FromDoubles(deaths);
        _labels = labels;
        var outlierScores = FromDoubles(glosh);
        _outlierScores = outlierScores;

        // The threshold is a percentile of the fit-time GLOSH scores, which ScoreAnomalies reproduces exactly for
        // the training rows; contamination plays no part in the clustering above.
        SetThresholdFromContamination(outlierScores);

        _isFitted = true;
    }

    // hdbscan's neighbour count: min(minSamples, n - 1), at least 1. The core distance is the distance at this index
    // of a row's ascending distances, where index 0 is the point itself.
    private int CoreNeighbourIndex(int n) => Math.Max(1, Math.Min(_minSamples, n - 1));

    // Prim's algorithm on the dense mutual reachability graph (hdbscan's mst_linkage_core: starts at point 0, first
    // index on ties), edges sorted by weight (stable), then merged with union-find into a scipy-style linkage:
    // merge i joins clusters left[i] and right[i] at distance linkDistances[i] into node n + i of size sizes[i].
    private static (int[] Left, int[] Right, double[] LinkDistances, int[] Sizes) SingleLinkageTree(
        double[] distances, double[] core, int n)
    {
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
            double newDistance = double.MaxValue;
            int newNode = 0;
            int sourceNode = 0;
            long rowStart = (long)currentNode * n;
            double coreCurrent = core[currentNode];
            for (int j = 0; j < n; j++)
            {
                if (inTree[j])
                {
                    continue;
                }

                double mutualReachability = Math.Max(distances[rowStart + j], Math.Max(coreCurrent, core[j]));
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

            edgeFrom[e] = sourceNode;
            edgeTo[e] = newNode;
            edgeWeight[e] = newDistance;
            currentNode = newNode;
        }

        int[] order = Enumerable.Range(0, n - 1).OrderBy(e => edgeWeight[e]).ToArray();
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
    // below it, i.e. 1 / lambda_max), its GLOSH score and its excess-of-mass label. Distances are used instead of
    // lambdas so a zero distance (infinite lambda) needs no special value; 1 / distance is computed exactly as
    // hdbscan computes lambda.
    private void CondenseAndScore(int[] left, int[] right, double[] linkDistances, int[] sizes, int n,
        double[] exits, double[] deaths, double[] glosh, int[] labels)
    {
        int root = 2 * n - 2;
        var relabel = new int[2 * n - 1];
        var ignore = new bool[2 * n - 1];
        relabel[root] = n;
        int nextLabel = n + 1;

        // Condensed tree rows: parent cluster, child (a point below n or a cluster from n on), distance, child size
        var rowParent = new List<int>();
        var rowChild = new List<int>();
        var rowDistance = new List<double>();
        var rowSize = new List<int>();
        var pointCluster = new int[n];
        var pending = new Stack<int>();

        void AddRow(int parentCluster, int child, double distance, int childSize)
        {
            rowParent.Add(parentCluster);
            rowChild.Add(child);
            rowDistance.Add(distance);
            rowSize.Add(childSize);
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
                    AddRow(parentCluster, node, distance, 1);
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

            int merge = node - n;
            int l = left[merge];
            int r = right[merge];
            double distance = linkDistances[merge];
            int leftCount = l < n ? 1 : sizes[l - n];
            int rightCount = r < n ? 1 : sizes[r - n];
            int cluster = relabel[node];
            if (leftCount >= _minClusterSize && rightCount >= _minClusterSize)
            {
                relabel[l] = nextLabel++;
                AddRow(cluster, relabel[l], distance, leftCount);
                relabel[r] = nextLabel++;
                AddRow(cluster, relabel[r], distance, rightCount);
            }
            else
            {
                if (leftCount < _minClusterSize)
                {
                    Drop(l, cluster, distance);
                }
                else
                {
                    relabel[l] = cluster;
                }

                if (rightCount < _minClusterSize)
                {
                    Drop(r, cluster, distance);
                }
                else
                {
                    relabel[r] = cluster;
                }
            }
        }

        // Clusters are n .. nextLabel - 1 (index 0 = root). Death distance = smallest distance of any row under the
        // cluster (hdbscan's max lambda, propagated from descendants); a later row is never an ancestor's row.
        int clusterCount = nextLabel - n;
        var clusterParent = new int[clusterCount];
        var birthDistance = new double[clusterCount];
        var deathDistance = new double[clusterCount];
        for (int c = 0; c < clusterCount; c++)
        {
            clusterParent[c] = -1;
            birthDistance[c] = double.PositiveInfinity;
            deathDistance[c] = double.PositiveInfinity;
        }

        int rowCount = rowParent.Count;
        for (int t = 0; t < rowCount; t++)
        {
            int p = rowParent[t] - n;
            deathDistance[p] = Math.Min(deathDistance[p], rowDistance[t]);
            if (rowChild[t] >= n)
            {
                clusterParent[rowChild[t] - n] = p;
                birthDistance[rowChild[t] - n] = rowDistance[t];
            }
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

        SelectClusters(rowParent, rowDistance, rowSize, clusterParent, birthDistance, pointCluster, n, labels);
    }

    // Excess-of-mass selection (hdbscan's compute_stability + get_clusters with allow_single_cluster = false):
    // stability(C) = sum over C's rows of (lambda_row - lambda_birth(C)) * child size; a cluster is kept when its
    // stability is at least the summed stability of its selected descendants. Points are labelled by the selected
    // cluster above them, or -1.
    private static void SelectClusters(List<int> rowParent, List<double> rowDistance, List<int> rowSize,
        int[] clusterParent, double[] birthDistance, int[] pointCluster, int n, int[] labels)
    {
        int clusterCount = clusterParent.Length;
        var stability = new double[clusterCount];
        for (int t = 0; t < rowParent.Count; t++)
        {
            int p = rowParent[t] - n;
            double birthLambda = p == 0 ? 0.0 : Lambda(birthDistance[p]);
            stability[p] += (Lambda(rowDistance[t]) - birthLambda) * rowSize[t];
        }

        var children = new List<int>[clusterCount];
        for (int c = 0; c < clusterCount; c++)
        {
            children[c] = new List<int>();
        }

        for (int c = 1; c < clusterCount; c++)
        {
            children[clusterParent[c]].Add(c);
        }

        var selected = new bool[clusterCount];
        for (int c = 1; c < clusterCount; c++)
        {
            selected[c] = true;
        }

        var pending = new Stack<int>();
        for (int c = clusterCount - 1; c >= 1; c--)
        {
            double subtreeStability = 0.0;
            foreach (int child in children[c])
            {
                subtreeStability += stability[child];
            }

            if (subtreeStability > stability[c])
            {
                selected[c] = false;
                stability[c] = subtreeStability;
            }
            else
            {
                foreach (int child in children[c])
                {
                    pending.Push(child);
                }

                while (pending.Count > 0)
                {
                    int sub = pending.Pop();
                    selected[sub] = false;
                    foreach (int grandChild in children[sub])
                    {
                        pending.Push(grandChild);
                    }
                }
            }
        }

        var labelOf = new int[clusterCount];
        int nextLabel = 0;
        for (int c = 1; c < clusterCount; c++)
        {
            labelOf[c] = selected[c] ? nextLabel++ : -1;
        }

        for (int i = 0; i < n; i++)
        {
            int c = pointCluster[i] - n;
            while (c > 0 && !selected[c])
            {
                c = clusterParent[c];
            }

            labels[i] = c > 0 ? labelOf[c] : -1;
        }
    }

    private static double Lambda(double distance) => distance > 0.0 ? 1.0 / distance : double.PositiveInfinity;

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

    private static double[] ToDoubles(Tensor<T> values) => values.Contiguous().Cast<double>().ToArray();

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
        var exitDistances = _exitDistances;
        var clusterDeathDistances = _clusterDeathDistances;
        if (trainingData == null || outlierScores == null || coreDistances == null || exitDistances == null
            || clusterDeathDistances == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        int n = trainingData.Rows;
        int q = X.Rows;
        double[] distances = ToDoubles(AnomalyTensorOps.PairwiseDistances(
            AnomalyTensorOps.ToTensor(X), AnomalyTensorOps.ToTensor(trainingData)));
        double[] core = ToDoubles(coreDistances.AsTensor());
        double[] exits = ToDoubles(exitDistances.AsTensor());
        double[] deaths = ToDoubles(clusterDeathDistances.AsTensor());
        double[] glosh = ToDoubles(outlierScores.AsTensor());

        // A query's core distance counts the training points as if it were one of them (hdbscan's
        // approximate_predict: index minSamples of its ascending distances to the training rows)
        int k = Math.Min(CoreNeighbourIndex(n), n - 1);
        var row = new double[n];
        var scores = new double[q];
        for (int r = 0; r < q; r++)
        {
            long start = (long)r * n;
            int nearest = 0;
            double nearestDistance = double.PositiveInfinity;
            for (int j = 0; j < n; j++)
            {
                if (distances[start + j] < nearestDistance)
                {
                    nearestDistance = distances[start + j];
                    nearest = j;
                }
            }

            // A training row (or an exact copy of one) gets its fit-time GLOSH score
            if (nearestDistance == 0.0)
            {
                scores[r] = glosh[nearest];
                continue;
            }

            Array.Copy(distances, start, row, 0, n);
            Array.Sort(row);
            double coreQuery = row[k];

            // Training point with the smallest mutual reachability distance (closest raw distance, then first
            // index, on ties)
            int neighbour = 0;
            double bestReach = double.PositiveInfinity;
            double bestDistance = double.PositiveInfinity;
            for (int j = 0; j < n; j++)
            {
                double d = distances[start + j];
                double reach = Math.Max(d, Math.Max(core[j], coreQuery));
                if (reach < bestReach || (reach == bestReach && d < bestDistance))
                {
                    bestReach = reach;
                    bestDistance = d;
                    neighbour = j;
                }
            }

            // The query joins the neighbour's cluster at lambda = 1 / bestReach, but no later than the neighbour
            // itself falls out of it (min of the two lambdas = max of the two distances)
            scores[r] = Glosh(Math.Max(bestReach, exits[neighbour]), deaths[neighbour]);
        }

        return FromDoubles(scores);
    }
}
