using AiDotNet.Attributes;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options specific to MiniBatch K-Means clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MiniBatch K-Means is a variant of KMeans that uses mini-batches (random samples)
/// to reduce computation time for large datasets while producing similar results.
/// </para>
/// <para><b>For Beginners:</b> MiniBatch K-Means is like regular K-Means but faster.
///
/// Instead of using all data points in every step, it uses a random sample (mini-batch).
/// This makes it:
/// - Much faster for large datasets (millions of points)
/// - Uses less memory
/// - Produces slightly less optimal clusters (but usually very close)
///
/// Use MiniBatch K-Means when:
/// - Your dataset has more than ~10,000 points
/// - Speed is more important than perfect clustering
/// - You're doing online/streaming clustering
/// </para>
/// </remarks>
[PaperDefault(nameof(MaxIterations), 100, Source = "scikit-learn MiniBatchKMeans default (max_iter=100)")]
[PaperDefault(nameof(Tolerance), 0.0, Source = "scikit-learn MiniBatchKMeans default (tol=0.0)")]
public class MiniBatchKMeansOptions<T> : ClusteringOptions<T>
{
    /// <summary>
    /// Initializes a new instance with scikit-learn's defaults for MiniBatchKMeans: at most 100 passes over the data, and no stop on
    /// small center changes (tol=0), only on <see cref="MaxNoImprovement"/>.
    /// </summary>
    public MiniBatchKMeansOptions()
    {
        MaxIterations = 100;
        Tolerance = 0;
    }

    // scikit-learn's n_init='auto': 1 for k-means++ and given centers, 3 for random ones
    private protected override int DefaultNumInitializations => InitMethod == KMeansInitMethod.Random ? 3 : 1;

    /// <summary>
    /// Gets or sets the number of clusters to find.
    /// </summary>
    /// <value>The number of clusters. Must be positive.</value>
    public int NumClusters { get; set; } = 8;

    /// <summary>
    /// Gets or sets the size of the mini-batches.
    /// </summary>
    /// <value>The batch size. Default is 1024.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The batch size controls the trade-off between
    /// speed and quality:
    /// - Smaller batches: Faster iterations but more noise
    /// - Larger batches: Better quality but slower
    ///
    /// 1024 is a good default for most cases.
    /// </para>
    /// </remarks>
    public int BatchSize { get; set; } = 1024;

    /// <summary>
    /// Gets or sets the initialization method for cluster centers.
    /// </summary>
    /// <value>The initialization method. Default is KMeansPlusPlus.</value>
    public KMeansInitMethod InitMethod { get; set; } = KMeansInitMethod.KMeansPlusPlus;

    /// <summary>
    /// Gets or sets custom initial cluster centers.
    /// </summary>
    /// <value>Matrix where each row is a cluster center, or null to use InitMethod.</value>
    public Matrix<T>? InitialCenters { get; set; }

    /// <summary>
    /// Gets or sets the number of iterations with no improvement to wait before stopping.
    /// </summary>
    /// <value>Number of iterations with no improvement. Default is 10.</value>
    /// <remarks>
    /// <para>
    /// Early stopping helps prevent overfitting and saves computation time.
    /// Set to 0 to disable early stopping.
    /// </para>
    /// </remarks>
    public int MaxNoImprovement { get; set; } = 10;

    /// <summary>
    /// Gets or sets the count ratio below which a center is moved to a random point.
    /// </summary>
    /// <value>The reassignment ratio. Default is 0.01 (1%).</value>
    /// <remarks>
    /// <para>
    /// Every 10 * NumClusters points processed, a center that has been assigned fewer than this fraction of the
    /// points of the most-used center is moved to a random point of the current batch (scikit-learn's
    /// reassignment_ratio). Zero turns this off.
    /// </para>
    /// </remarks>
    public double ReassignmentRatio { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets whether to reassign empty clusters.
    /// </summary>
    /// <value>When true, a center no point has been assigned to is moved to a random point of the current batch,
    /// also when ReassignmentRatio is zero. Default is true.</value>
    public bool ReassignEmptyClusters { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of random samples used to initialize centers.
    /// </summary>
    /// <value>Number of samples for initialization. Default is 3 times batch size.</value>
    public int? InitSize { get; set; }
}
