using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.ClusterBased;

/// <summary>
/// Detects anomalies using Cluster-Based Local Outlier Factor (CBLOF).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> CBLOF combines clustering with local outlier detection.
/// It first clusters the data, then scores each point based on its distance to
/// its cluster center, weighted by the cluster size.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Cluster the data with k-means and sort the clusters by size
/// 2. Split them into large and small: the large ones end at the first boundary where they hold alpha of the rows
///    together, or where the next cluster is beta times smaller
/// 3. A row in a large cluster scores its distance to that cluster's center, a row in a small cluster its distance to
///    the nearest large cluster's center
/// 4. Multiply the score by the number of training rows in the row's own cluster
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When anomalies are expected in small clusters or far from large clusters
/// - Faster than LOF for large datasets
/// - When cluster structure is meaningful
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - K (clusters): 8
/// - Alpha: 0.9 (the large clusters hold 90% of the data)
/// - Beta: 5 (a large cluster is 5 times the size of the next one)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// These are the rules of the paper. PyOD differs in two of them: with <c>useWeights: false</c> and
/// <c>firstBoundary: false</c> the scores are PyOD's.
/// </para>
/// <para>
/// Reference: He, Z., et al. (2003). "Discovering Cluster-Based Local Outliers." Pattern Recognition Letters.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Clustering)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Discovering Cluster-Based Local Outliers", "https://doi.org/10.1016/S0167-8655(03)00003-5", Year = 2003, Authors = "Zengyou He, Xiaofei Xu, Shengchun Deng")]
public partial class CBLOFDetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _nClusters;
    private readonly double _alpha;
    private readonly double _beta;
    private bool _useWeights;
    private readonly int _nInit;
    private readonly bool _firstBoundary;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _centroids;
    private int[]? _clusterSizes;
    private bool[]? _isLargeCluster;

    /// <inheritdoc/>
    /// <remarks>Version 1: beta is a ratio of cluster sizes (was a minimum size).</remarks>
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The scores were always weighted by the size of the cluster.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        _useWeights = true;
        AllowForRounding();
    }

    /// <summary>
    /// Gets the number of clusters.
    /// </summary>
    public int NClusters => _nClusters;

    /// <summary>
    /// Gets the alpha parameter (proportion for large clusters).
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Gets how many times larger the last large cluster is than the next one.
    /// </summary>
    public double Beta => _beta;

    /// <summary>
    /// Gets whether the distance is multiplied by the size of the row's cluster.
    /// </summary>
    public bool UseWeights => _useWeights;

    /// <summary>
    /// Gets the number of k-means++ starts, of which the one with the smallest sum of squared distances is kept.
    /// </summary>
    public int NInit => _nInit;

    /// <summary>
    /// Gets whether the first boundary that meets alpha or beta splits the clusters, as in the paper.
    /// </summary>
    public bool FirstBoundary => _firstBoundary;

    /// <summary>
    /// Creates a new CBLOF anomaly detector.
    /// </summary>
    /// <param name="nClusters">Number of clusters. Default is 8.</param>
    /// <param name="alpha">
    /// Share of the training rows that the large clusters hold together, in (0, 1]. Default is 0.9 (90%).
    /// </param>
    /// <param name="beta">
    /// How many times larger a cluster must be than the next one to end the large clusters, at least 1. Default is 5.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="useWeights">
    /// Whether the distance is multiplied by the size of the row's cluster, as in the paper. Default is true; PyOD's is
    /// false.
    /// </param>
    /// <param name="nInit">Number of k-means++ starts, of which the best is kept. Default is 10.</param>
    /// <param name="firstBoundary">
    /// True (default) ends the large clusters at the first boundary that meets alpha or beta, as in the paper. False
    /// prefers the first boundary that meets both, then the first that meets alpha, then the first that meets beta, as
    /// PyOD does. Without any such boundary every cluster is large; PyOD throws an error there.
    /// </param>
    public CBLOFDetector(int nClusters = 8, double alpha = 0.9, double beta = 5,
        double contamination = 0.1, int randomSeed = 42, bool useWeights = true, int nInit = 10, bool firstBoundary = true)
        : base(contamination, randomSeed)
    {
        if (nClusters < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nClusters),
                "NClusters must be at least 1.");
        }

        if (!(alpha > 0 && alpha <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(alpha),
                "Alpha must be between 0 (exclusive) and 1 (inclusive). Recommended is 0.9.");
        }

        if (!(beta >= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(beta),
                "Beta must be at least 1. Recommended is 5.");
        }

        if (nInit < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nInit), "NInit must be at least 1.");
        }

        _nClusters = nClusters;
        _alpha = alpha;
        _beta = beta;
        _useWeights = useWeights;
        _nInit = nInit;
        _firstBoundary = firstBoundary;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        BuildCancellation.ThrowIfRequested();

        if (X.Rows < _nClusters)
        {
            throw new ArgumentException(
                $"Number of samples ({X.Rows}) must be at least nClusters ({_nClusters}).",
                nameof(X));
        }

        var rows = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));
        var (centers, _, sizes) = ClusterCenters.Fit(rows, X.Rows, X.Columns, _nClusters, _nInit, 100,
            RandomHelper.CreateSeededRandom(_randomSeed));
        _isFitted = false;
        _centroids = ClusterCenters.ToMatrix<T>(centers, Enumerable.Range(0, _nClusters).ToArray(), X.Columns);
        _clusterSizes = sizes;
        _isLargeCluster = ClusterCenters.Large(sizes, _alpha, _beta, _firstBoundary);

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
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

        var centroids = _centroids;
        var isLargeCluster = _isLargeCluster;
        var clusterSizes = _clusterSizes;
        if (centroids == null || isLargeCluster == null || clusterSizes == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        bool weighted = _useWeights;
        return ClusterCenters.Score(X, centroids, isLargeCluster,
            (own, distance) => weighted ? distance * clusterSizes[own] : distance);
    }
}
