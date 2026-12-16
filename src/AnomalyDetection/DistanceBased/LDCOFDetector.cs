using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using LDCOF (Local Density Cluster-Based Outlier Factor).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> LDCOF clusters the data, then measures how far a point is from its
/// cluster center relative to how far that cluster's members are on average. A score near 1
/// is typical for the cluster; a score well above 1 marks a point that is unusually far out.
/// Points that land in a small cluster are measured against the nearest large cluster instead,
/// because a small cluster is itself suspicious.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Cluster the data using k-means
/// 2. Split the clusters into large and small (He et al. 2003): sorted by size, the large
///    clusters are the first b, where b is the first boundary at which the large clusters hold
///    at least alpha of the points or the size drops by a factor of at least beta
/// 3. For a point p whose nearest cluster C is large: LDCOF(p) = d(p, C) / avg_{q in C} d(q, C)
/// 4. For a point p whose nearest cluster is small: LDCOF(p) = d(p, C_L) / avg_{q in C_L} d(q, C_L),
///    with C_L the nearest large cluster
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When data has natural cluster structure
/// - For detecting local outliers within clusters of different spreads
/// - When global methods miss cluster-specific anomalies
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Number of clusters: 8
/// - Alpha: 0.9, Beta: 5 (the large/small split of He et al. 2003)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Amer, M., Goldstein, M. (2012). "Nearest-Neighbor and Clustering based
/// Anomaly Detection Algorithms for RapidMiner." Workshop on Open Source Data Mining Software.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Clustering)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Enhancing the Effectiveness of Clustering-Based Outlier Detection", "https://goldstein.center/publications.html", Year = 2012, Authors = "Mennatallah Amer, Markus Goldstein")]
public partial class LDCOFDetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _numClusters;
    private readonly double _alpha;
    private readonly double _beta;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _clusterCenters;
    // 1 for a large cluster, 0 for a small one.
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _isLargeCluster;
    // Mean distance of a large cluster's members to its center (1 for small clusters, never used).
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _averageDistances;

    /// <inheritdoc/>
    /// <remarks>Version 1: the score is Amer and Goldstein's LDCOF (was a k-NN density ratio).</remarks>
    private protected override int ScoringVersion => 1;

    /// <summary>
    /// Gets the number of clusters.
    /// </summary>
    public int NumClusters => _numClusters;

    /// <summary>
    /// Gets the fraction of the points the large clusters must hold together (He et al.'s alpha).
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Gets the size ratio between consecutive clusters that marks the large/small boundary (He et al.'s beta).
    /// </summary>
    public double Beta => _beta;

    /// <summary>
    /// Creates a new LDCOF anomaly detector.
    /// </summary>
    /// <param name="numClusters">Number of clusters. Default is 8.</param>
    /// <param name="alpha">
    /// Fraction of the points the large clusters hold together, in (0, 1]. Default is 0.9.
    /// </param>
    /// <param name="beta">
    /// Size ratio |C_b| / |C_(b+1)| between consecutive clusters (sorted by size) that marks the boundary
    /// between large and small clusters; at least 1. Default is 5.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public LDCOFDetector(int numClusters = 8, double alpha = 0.9, double beta = 5,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (numClusters < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(numClusters),
                "NumClusters must be at least 1. Recommended is 8.");
        }

        if (double.IsNaN(alpha) || alpha <= 0 || alpha > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(alpha),
                "Alpha must be in (0, 1]. Recommended is 0.9.");
        }

        if (double.IsNaN(beta) || beta < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(beta),
                "Beta must be at least 1. Recommended is 5.");
        }

        _numClusters = numClusters;
        _alpha = alpha;
        _beta = beta;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        var engine = Engine;
        var points = AnomalyTensorOps.ToTensor(X);

        // Run k-means clustering, then assign every point to its nearest final center (first on ties), the
        // same rule ScoreAnomalies uses for new points.
        int k = Math.Min(_numClusters, n);
        var (centers, _) = KMeansClustering(X, k);
        var centerTensor = AnomalyTensorOps.ToTensor(centers);
        var distances = AnomalyTensorOps.PairwiseDistances(points, centerTensor);
        var assignments = AnomalyTensorOps.FirstArgMinRows(distances).ToArray();

        var sizes = new int[k];
        foreach (int c in assignments)
        {
            sizes[c]++;
        }

        var isLarge = LargeClusters(sizes, n);

        // Average distance of each cluster's members to its center
        var membership = ClusterMembership(assignments, k);
        var nearestDistance = engine.TensorAmin(distances, new[] { 1 }, false);
        var totals = engine.Reshape(engine.TensorMatMul(membership, engine.Reshape(nearestDistance, new[] { n, 1 })),
            new[] { k });
        var counts = Tensor<int>.FromVector(Vector<int>.Wrap(sizes), new[] { k }).Cast<T>();
        var average = engine.TensorDivide(totals, engine.TensorMax(counts, NumOps.One));
        var largeMask = Tensor<int>.FromVector(Vector<int>.Wrap(isLarge), new[] { k }).Cast<T>();

        // A large cluster whose members all sit on its center has average 0; use 1 so the ratio stays finite
        // (its members then score their plain distance, 0).
        var usable = engine.TensorGreaterThan(engine.TensorMultiply(average, largeMask), NumOps.Zero);
        _averageDistances = engine.TensorWhere(usable, average, Tensor<T>.CreateOnes(new[] { k })).ToVector();
        _isLargeCluster = largeMask.ToVector();
        _clusterCenters = centers;

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    // He et al. (2003) large/small split: with clusters sorted by size, |C_1| >= ... >= |C_k|, the large
    // clusters are C_1..C_b for the first b with |C_1| + ... + |C_b| >= alpha * n or |C_b| / |C_(b+1)| >= beta
    // (all clusters when no boundary qualifies). Returns 1 for large, 0 for small, by cluster index.
    private int[] LargeClusters(int[] sizes, int n)
    {
        int k = sizes.Length;
        var order = Enumerable.Range(0, k).OrderByDescending(c => sizes[c]).ThenBy(c => c).ToArray();
        int boundary = k;
        long cumulative = 0;
        for (int b = 0; b < k - 1; b++)
        {
            int current = sizes[order[b]];
            int next = sizes[order[b + 1]];
            cumulative += current;
            if (cumulative >= _alpha * n || (double)current >= _beta * next)
            {
                boundary = b + 1;
                break;
            }
        }

        var isLarge = new int[k];
        for (int b = 0; b < boundary; b++)
        {
            isLarge[order[b]] = 1;
        }

        return isLarge;
    }

    private (Matrix<T> centers, int[] assignments) KMeansClustering(Matrix<T> data, int k)
    {
        int n = data.Rows;
        var random = RandomHelper.CreateSeededRandom(_randomSeed);
        var engine = Engine;
        var points = AnomalyTensorOps.ToTensor(data);

        // Initialize centers randomly
        var indices = Enumerable.Range(0, n).OrderBy(_ => random.NextDouble()).Take(k).ToArray();
        var centers = AnomalyTensorOps.SelectRows(points, indices);

        var assignments = new int[n];
        int maxIterations = 100;

        for (int iter = 0; iter < maxIterations; iter++)
        {
            // Assign points to nearest center (first on ties)
            var nearest = AnomalyTensorOps.FirstArgMinRows(AnomalyTensorOps.PairwiseDistances(points, centers)).ToArray();
            bool changed = false;
            for (int i = 0; i < n; i++)
            {
                if (assignments[i] != nearest[i])
                {
                    assignments[i] = nearest[i];
                    changed = true;
                }
            }

            if (!changed) break;

            // Update centers: cluster means, empty clusters re-initialized from a random point
            var counts = new int[k];
            foreach (int c in assignments)
            {
                counts[c]++;
            }

            var replacement = new int[k];
            var empty = new int[k];
            for (int c = 0; c < k; c++)
            {
                if (counts[c] == 0)
                {
                    replacement[c] = random.Next(n);
                    empty[c] = 1;
                }
            }

            var membership = ClusterMembership(assignments, k);
            var means = AnomalyTensorOps.DivideColumn(engine.TensorMatMul(membership, points),
                engine.TensorMax(engine.ReduceSum(membership, new[] { 1 }, false), NumOps.One));
            var emptyMask = AnomalyTensorOps.BroadcastColumn(
                Tensor<int>.FromVector(Vector<int>.Wrap(empty), new[] { k }).Cast<T>(), data.Columns);
            centers = engine.TensorWhere(emptyMask, AnomalyTensorOps.SelectRows(points, replacement), means);
        }

        return (centers.ToMatrix(), assignments);
    }

    // [k, n] 0/1 membership of point i in cluster c.
    private Tensor<T> ClusterMembership(int[] assignments, int k)
    {
        var engine = Engine;
        int n = assignments.Length;
        var labels = Tensor<int>.FromVector(Vector<int>.Wrap(assignments), new[] { n }).Cast<T>();
        return engine.TensorEquals(
            AnomalyTensorOps.BroadcastColumn(engine.TensorArange<T>(0, k, 1), n),
            AnomalyTensorOps.BroadcastRow(labels, k));
    }

    // [k, n] 0/1 membership of point i in cluster c.
    private Tensor<T> ClusterMembership(int[] assignments, int k)
    {
        var engine = Engine;
        int n = assignments.Length;
        var labels = Tensor<int>.FromVector(Vector<int>.Wrap(assignments), new[] { n }).Cast<T>();
        return engine.TensorEquals(
            AnomalyTensorOps.BroadcastColumn(engine.TensorArange<T>(0, k, 1), n),
            AnomalyTensorOps.BroadcastRow(labels, k));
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

        var clusterCenters = _clusterCenters;
        var isLargeCluster = _isLargeCluster;
        var averageDistances = _averageDistances;
        if (clusterCenters == null || isLargeCluster == null || averageDistances == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        var engine = Engine;
        int rows = X.Rows;
        int k = clusterCenters.Rows;
        var distances = AnomalyTensorOps.PairwiseDistances(AnomalyTensorOps.ToTensor(X),
            AnomalyTensorOps.ToTensor(clusterCenters));
        var large = isLargeCluster.AsTensor();

        // Nearest cluster, and nearest large cluster (first on ties)
        var nearestCluster = AnomalyTensorOps.FirstArgMinRows(distances);
        var smallColumns = engine.TensorEqScalar(AnomalyTensorOps.BroadcastRow(large, rows), NumOps.Zero);
        var nearestLarge = AnomalyTensorOps.FirstArgMinRows(
            engine.TensorMaskedFill(distances, smallColumns, NumOps.MaxValue));

        // The reference cluster is the nearest cluster when it is large, else the nearest large cluster
        var reference = engine.TensorWhere(engine.TensorGather(large, nearestCluster, 0),
            nearestCluster.Cast<T>(), nearestLarge.Cast<T>()).Cast<int>();
        var referenceDistance = engine.Reshape(engine.TensorTakeAlongDim(distances,
            engine.Reshape(reference, new[] { rows, 1 }), 1), new[] { rows });
        return engine.TensorDivide(referenceDistance,
            engine.TensorGather(averageDistances.AsTensor(), reference, 0)).ToVector();
    }
}
