using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for Mean Shift clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Mean Shift is a non-parametric clustering algorithm that doesn't require
/// specifying the number of clusters. It finds clusters by iteratively shifting
/// points toward the mode (densest area) of the local density.
/// </para>
/// <para><b>For Beginners:</b> Mean Shift finds the "peaks" in your data.
///
/// Imagine your data as a landscape with hills:
/// - Each point starts at its location
/// - Points "roll uphill" toward the nearest peak
/// - Points that end up at the same peak form a cluster
///
/// Key features:
/// - Automatically determines number of clusters
/// - Works well for finding dense regions
/// - Good for image segmentation
///
/// Main parameter: bandwidth (how wide the "hills" are)
/// - Small bandwidth: Many small clusters
/// - Large bandwidth: Few large clusters
/// </para>
/// </remarks>
public class MeanShiftOptions<T> : ClusteringOptions<T>
{
    /// <summary>
    /// Gets or sets how often a point moves at most.
    /// </summary>
    /// <value>Default is 300.</value>
    [PaperDefault(300, Source = "scikit-learn 1.10.0, MeanShift: max_iter=300")]
    public int MaxIterations { get; set; } = 300;

    /// <summary>
    /// Gets or sets how little a point moves when it stops, as a part of the bandwidth.
    /// </summary>
    /// <value>Default is 0.001.</value>
    [PaperDefault(1e-3, Source = "scikit-learn 1.10.0, MeanShift: the points stop below 1e-3 * bandwidth")]
    public double Tolerance { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets the bandwidth parameter.
    /// </summary>
    /// <value>Kernel bandwidth, or null for automatic estimation.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Bandwidth controls how far each point "looks"
    /// for neighbors. Larger values mean smoother density and fewer clusters.
    /// If null, bandwidth is estimated automatically from data.
    /// </para>
    /// </remarks>
    public double? Bandwidth { get; set; }

    /// <summary>
    /// Gets or sets the points that move to the centers, one per row.
    /// </summary>
    /// <value>Default is null: every row of the data, or the cells of <see cref="BinSeeding"/>.</value>
    [Newtonsoft.Json.JsonIgnore]
    public Matrix<T>? Seeds { get; set; }

    /// <summary>
    /// Gets or sets the quantile for automatic bandwidth estimation.
    /// </summary>
    /// <value>Quantile (0 to 1). Default is 0.3.</value>
    [PaperDefault(0.3, Source = "scikit-learn 1.10.0, estimate_bandwidth: quantile=0.3")]
    public double BandwidthQuantile { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the minimum distance between cluster centers.
    /// </summary>
    /// <value>Minimum distance to merge centers. Default is computed from bandwidth.</value>
    public double? ClusterMergeThreshold { get; set; }

    /// <summary>
    /// Gets or sets whether the starting points are the occupied cells of a grid, not every row.
    /// </summary>
    /// <value>Default is false.</value>
    /// <remarks>
    /// True is much faster on large data, because far fewer points move. The clusters can differ slightly, because the points
    /// start elsewhere.
    /// </remarks>
    [PaperDefault(false, Source = "scikit-learn 1.10.0, MeanShift: bin_seeding=False")]
    public bool BinSeeding { get; set; } = false;

    /// <summary>
    /// Gets or sets whether to cluster all points or just the seeds.
    /// </summary>
    /// <value>True to cluster all points. Default is true.</value>
    [PaperDefault(true, Source = "scikit-learn 1.10.0, MeanShift: cluster_all=True")]
    public bool ClusterAll { get; set; } = true;

    /// <summary>
    /// Gets or sets the minimum number of points to consider a cluster.
    /// </summary>
    /// <value>Minimum cluster size. Default is 1.</value>
    [PaperDefault(1, Source = "scikit-learn 1.10.0, MeanShift: min_bin_freq=1")]
    public int MinBinFrequency { get; set; } = 1;

    /// <summary>
    /// Gets or sets the neighbor finding algorithm.
    /// </summary>
    /// <value>Algorithm type. Default is Auto.</value>
    [PaperDefault(NeighborAlgorithm.Auto, Source = "scikit-learn 1.10.0, NearestNeighbors as MeanShift uses it: algorithm='auto'")]
    public NeighborAlgorithm Algorithm { get; set; } = NeighborAlgorithm.Auto;

    /// <summary>
    /// Gets or sets the leaf size for tree algorithms.
    /// </summary>
    /// <value>Leaf size. Default is 30.</value>
    [PaperDefault(30, Source = "scikit-learn 1.10.0, NearestNeighbors as MeanShift uses it: leaf_size=30")]
    public int LeafSize { get; set; } = 30;

    /// <summary>
    /// Gets or sets the number of threads that move the starting points.
    /// </summary>
    /// <value>
    /// A positive number of threads, -1 for every processor, -2 for all but one, and so on. Default is 1. The result does
    /// not depend on it.
    /// </value>
    [PaperDefault(1, Source = "scikit-learn 1.10.0, MeanShift: n_jobs=None, one thread")]
    public int NumJobs { get; set; } = 1;
}
