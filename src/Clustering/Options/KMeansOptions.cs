using AiDotNet.Attributes;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options specific to KMeans clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// KMeans is a centroid-based clustering algorithm that partitions n observations
/// into k clusters where each observation belongs to the cluster with the nearest centroid.
/// </para>
/// <para><b>For Beginners:</b> KMeans works by:
/// 1. Choosing k initial center points
/// 2. Assigning each data point to its nearest center
/// 3. Recalculating centers as the mean of assigned points
/// 4. Repeating steps 2-3 until centers stabilize
///
/// The key settings are:
/// - Number of clusters (k): How many groups to find
/// - Initialization method: How to choose starting centers
/// - Number of runs: How many times to try different starting points
/// </para>
/// </remarks>
[PaperDefault(nameof(MaxIterations), 300, Source = "scikit-learn 1.10.0, KMeans: max_iter=300")]
[PaperDefault(nameof(Tolerance), 1e-4, Source = "scikit-learn 1.10.0, KMeans: tol=1e-4")]
public class KMeansOptions<T> : IterativeClusteringOptions<T>
{
    /// <summary>
    /// Gets or sets the number of clusters to find.
    /// </summary>
    /// <value>The number of clusters. Must be positive.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the "k" in KMeans - how many groups
    /// you want the algorithm to find. If you're not sure, try different values
    /// and compare results using the elbow method or silhouette score.
    /// </para>
    /// </remarks>
    [PaperDefault(8, Source = "scikit-learn 1.10.0, KMeans: n_clusters=8")]
    public int NumClusters { get; set; } = 8;

    /// <summary>
    /// Gets or sets the initialization method for cluster centers.
    /// </summary>
    /// <value>The initialization method. Default is KMeansPlusPlus.</value>
    [PaperDefault(KMeansInitMethod.KMeansPlusPlus, Source = "scikit-learn 1.10.0, KMeans: init='k-means++'")]
    public KMeansInitMethod InitMethod { get; set; } = KMeansInitMethod.KMeansPlusPlus;

    /// <summary>
    /// Gets or sets how many candidates k-means++ draws for each new center, keeping the one that lowers the total
    /// squared distance most.
    /// </summary>
    /// <value>The candidates per center, or null for <c>2 + floor(ln NumClusters)</c>. Default is null.</value>
    /// <remarks>
    /// <para>
    /// Null is the greedy k-means++ of Arthur and Vassilvitskii (2007), the default of scikit-learn's KMeans. 1 is the
    /// classic k-means++, which takes each drawn point as the next center. Only <see cref="KMeansInitMethod.KMeansPlusPlus"/>
    /// reads it.
    /// </para>
    /// <para><b>For Beginners:</b> Trying a few candidate centers and keeping the best usually gives a better starting
    /// point, so the algorithm needs fewer iterations and more often finds every group.
    /// </para>
    /// </remarks>
    public int? KMeansPlusPlusLocalTrials { get; set; }

    /// <summary>
    /// Gets or sets custom initial cluster centers.
    /// </summary>
    /// <value>Matrix where each row is a cluster center, or null to use InitMethod.</value>
    /// <remarks>
    /// <para>
    /// When set, this overrides the InitMethod setting and the fit runs once, whatever NumInitializations says. The
    /// matrix must have NumClusters rows and the same number of columns as the input data. With InitMethod set to
    /// Custom it is required.
    /// </para>
    /// </remarks>
    public Matrix<T>? InitialCenters { get; set; }

    /// <summary>
    /// Gets or sets the algorithm variant to use.
    /// </summary>
    /// <value>The algorithm variant. Default is Lloyd.</value>
    /// <remarks>
    /// Both variants take the same steps and give the same clusters. Elkan skips distances it can prove unnecessary, at
    /// the cost of memory for one bound per row and cluster, and needs Euclidean distance.
    /// </remarks>
    [PaperDefault(KMeansAlgorithm.Lloyd, Source = "scikit-learn 1.10.0, KMeans: algorithm='lloyd'")]
    public KMeansAlgorithm Algorithm { get; set; } = KMeansAlgorithm.Lloyd;

    /// <summary>Whether the tolerance is used as it is and not multiplied by the variance (scikit-learn's bisections).</summary>
    [Newtonsoft.Json.JsonIgnore]
    internal bool ToleranceIsAbsolute { get; set; }
}

/// <summary>
/// Methods for initializing KMeans cluster centers.
/// </summary>
public enum KMeansInitMethod
{
    /// <summary>
    /// Random selection from data points.
    /// Fast but may produce suboptimal results.
    /// </summary>
    Random,

    /// <summary>
    /// KMeans++ smart initialization.
    /// Spreads initial centers apart for better convergence.
    /// This is the recommended default.
    /// </summary>
    KMeansPlusPlus,

    /// <summary>
    /// Custom initial centers provided in InitialCenters.
    /// </summary>
    Custom
}

/// <summary>
/// KMeans algorithm variants.
/// </summary>
public enum KMeansAlgorithm
{
    /// <summary>
    /// Standard Lloyd's algorithm (expectation-maximization).
    /// Most common, works well for most cases.
    /// </summary>
    Lloyd,

    /// <summary>
    /// Elkan's algorithm using triangle inequality.
    /// Faster for well-clustered data with Euclidean distance.
    /// Uses more memory for distance bounds.
    /// </summary>
    Elkan
}
