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
/// <para>
/// The defaults are scikit-learn's: MaxIterations is 100 passes over the data, Tolerance is 0 (only
/// <see cref="MaxNoImprovement"/> stops training early), and NumInitializations left null is 3 starts from random rows and
/// 1 from k-means++ or given centers.
/// </para>
/// </remarks>
[PaperDefault(nameof(MaxIterations), 100, Source = "scikit-learn 1.10.0, MiniBatchKMeans: max_iter=100")]
[PaperDefault(nameof(Tolerance), 0.0, Source = "scikit-learn 1.10.0, MiniBatchKMeans: tol=0.0")]
public class MiniBatchKMeansOptions<T> : IterativeClusteringOptions<T>
{
    /// <summary>
    /// Initializes the options with scikit-learn's defaults.
    /// </summary>
    public MiniBatchKMeansOptions()
    {
        MaxIterations = 100;
        Tolerance = 0.0;
    }

    /// <summary>
    /// Gets or sets the number of clusters to find.
    /// </summary>
    /// <value>The number of clusters. Must be positive.</value>
    [PaperDefault(8, Source = "scikit-learn 1.10.0, MiniBatchKMeans: n_clusters=8")]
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
    [PaperDefault(1024, Source = "scikit-learn 1.10.0, MiniBatchKMeans: batch_size=1024")]
    public int BatchSize { get; set; } = 1024;

    /// <summary>
    /// Gets or sets the initialization method for cluster centers.
    /// </summary>
    /// <value>The initialization method. Default is KMeansPlusPlus.</value>
    [PaperDefault(KMeansInitMethod.KMeansPlusPlus, Source = "scikit-learn 1.10.0, MiniBatchKMeans: init='k-means++'")]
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
    [PaperDefault(10, Source = "scikit-learn 1.10.0, MiniBatchKMeans: max_no_improvement=10")]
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
    [PaperDefault(0.01, Source = "scikit-learn 1.10.0, MiniBatchKMeans: reassignment_ratio=0.01")]
    public double ReassignmentRatio { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets whether a center that has been given no rows is moved even when <see cref="ReassignmentRatio"/> is 0.
    /// </summary>
    /// <value>Default is false, as in scikit-learn, where only the ratio decides.</value>
    /// <remarks>
    /// <para>
    /// Any ratio above 0 already moves such centers. Set this with a ratio of 0 to restart unused centers and leave small
    /// clusters where they are.
    /// </para>
    /// </remarks>
    [PaperDefault(false, Source = "scikit-learn 1.10.0, MiniBatchKMeans: only reassignment_ratio moves centers")]
    public bool ReassignEmptyClusters { get; set; }

    /// <summary>
    /// Gets or sets the number of random rows the initial centers are chosen from.
    /// </summary>
    /// <value>Number of rows, or null for 3 times the batch size. A value below NumClusters is raised to 3 times
    /// NumClusters, and all rows are used when there are no more than this.</value>
    public int? InitSize { get; set; }
}
