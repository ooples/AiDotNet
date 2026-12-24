using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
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
/// 1. Cluster the data using k-means, keeping the best of several starts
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
    private readonly int _nInit;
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
    /// Gets the number of k-means++ starts, of which the one with the smallest sum of squared distances is kept.
    /// </summary>
    public int NInit => _nInit;

    /// <summary>
    /// Creates a new LDCOF anomaly detector.
    /// </summary>
    /// <param name="options">
    /// The detector settings (clusters, the large/small split's alpha and beta, contamination and seed, k-means starts); null uses
    /// the defaults (8 clusters, alpha 0.9, beta 5, contamination 0.1, seed 42).
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range (see <see cref="LDCOFDetectorOptions.Validate"/>).</exception>
    public LDCOFDetector(LDCOFDetectorOptions? options = null)
        : this(Validated(options ?? new LDCOFDetectorOptions()), options?.Seed ?? 42)
    {
    }

    // options has already passed Validate(); seed is its Seed, or 42 when it sets none.
    private LDCOFDetector(LDCOFDetectorOptions options, int seed)
        : base(options.Contamination, seed)
    {
        _numClusters = options.NumClusters;
        _alpha = options.Alpha;
        _beta = options.Beta;
        _nInit = options.NInit;
    }

    private static LDCOFDetectorOptions Validated(LDCOFDetectorOptions options)
    {
        options.Validate();
        return options;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int k = Math.Min(_numClusters, X.Rows);
        var rows = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));
        var (centers, _, sizes) = ClusterCenters.Fit(rows, X.Rows, X.Columns, k, _nInit, 100,
            RandomHelper.CreateSeededRandom(_randomSeed));
        var isLarge = ClusterCenters.Large(sizes, _alpha, _beta, true);
        var totals = new double[k];
        var counts = new int[k];
        var firstMember = new int[k];
        var spreads = new bool[k];
        for (int i = 0; i < X.Rows; i++)
        {
            int c = ClusterCenters.Nearest(rows, i * X.Columns, centers, k, X.Columns, null, out double distance);
            totals[c] += distance;
            if (counts[c]++ == 0) firstMember[c] = i;
            for (int j = 0; j < X.Columns && !spreads[c]; j++)
            {
                spreads[c] = !rows[i * X.Columns + j].Equals(rows[firstMember[c] * X.Columns + j]);
            }
        }

        // A large cluster of copies of one row has average 0, up to the rounding of its center; use 1 so the ratio stays
        // finite (its members then score their plain distance, 0). Any other average is a real spread, however small it is
        // next to the coordinates.
        _averageDistances = RowDistances.ToVector<T>(Enumerable.Range(0, k)
            .Select(c => isLarge[c] && spreads[c] && totals[c] > 0.0 ? totals[c] / counts[c] : 1.0).ToArray());
        _isLargeCluster = RowDistances.ToVector<T>(isLarge.Select(l => l ? 1.0 : 0.0).ToArray());
        _clusterCenters = ClusterCenters.ToMatrix<T>(centers, Enumerable.Range(0, k).ToArray(), X.Columns);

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

        var clusterCenters = _clusterCenters;
        var isLargeCluster = _isLargeCluster;
        var averageDistances = _averageDistances;
        if (clusterCenters == null || isLargeCluster == null || averageDistances == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        var averages = AnomalyTensorOps.ToDoubles(averageDistances.AsTensor());
        var large = AnomalyTensorOps.ToDoubles(isLargeCluster.AsTensor()).Select(v => v > 0).ToArray();
        return ClusterCenters.Score(X, clusterCenters, large, (_, measured, distance) => distance / averages[measured]);
    }
}
