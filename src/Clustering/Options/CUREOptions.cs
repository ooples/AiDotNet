using AiDotNet.Attributes;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for CURE clustering algorithm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CURE (Clustering Using REpresentatives) is a hierarchical clustering algorithm
/// that represents each cluster by a set of well-scattered representative points,
/// which are then shrunk toward the cluster center.
/// </para>
/// <para><b>For Beginners:</b> CURE is designed to find non-spherical clusters:
/// - Uses multiple "representative" points per cluster instead of just a center
/// - These points are pulled slightly toward the center (shrinking)
/// - This helps find oddly-shaped clusters (like bananas or spirals)
///
/// It's like describing a cluster by several key locations within it,
/// rather than just one center point.
/// </para>
/// </remarks>
public class CUREOptions<T> : ClusteringOptions<T>
{
    /// <summary>
    /// Gets or sets the number of clusters to find.
    /// </summary>
    /// <value>The number of clusters. Default is 8.</value>
    public int NumClusters { get; set; } = 8;

    /// <summary>
    /// Gets or sets the number of representative points per cluster.
    /// </summary>
    /// <value>
    /// Number of representatives. Default is 10.
    /// More representatives = better capture of cluster shape but slower.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Representatives are scattered points
    /// that describe the cluster's shape. More representatives can
    /// capture complex shapes but increase computation time.
    /// </para>
    /// </remarks>
    [PaperDefault(10, Source = "Guha, Rastogi and Shim 1998, table 1: c")]
    public int NumRepresentatives { get; set; } = 10;

    /// <summary>
    /// Gets or sets the shrink factor for representative points.
    /// </summary>
    /// <value>
    /// Shrink factor between 0 and 1. Default is 0.3.
    /// 0 = no shrinking, 1 = all representatives at center.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The shrink factor controls how much
    /// representatives are pulled toward the center:
    /// - Low value (0.1): Representatives stay near edges (good for chains)
    /// - High value (0.5): Representatives move more toward center
    /// - Too high: Loses cluster shape information
    /// </para>
    /// </remarks>
    [PaperDefault(0.3, Source = "Guha, Rastogi and Shim 1998, table 1: shrink factor")]
    public double ShrinkFactor { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the sample fraction for large datasets.
    /// </summary>
    /// <value>
    /// Fraction of data to sample. Default is 1.0 (use all data).
    /// The other rows join the cluster of their nearest representative. The paper samples about 2.5% of very large datasets.
    /// </value>
    public double SampleFraction { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets whether to cluster random parts of the data first and then their partial clusters together.
    /// </summary>
    /// <value>Default is false, which is one part.</value>
    /// <remarks>
    /// This is faster for large datasets, and the parts are clustered in parallel. The result can differ from the one
    /// without partitions.
    /// </remarks>
    [PaperDefault(false, Source = "Guha, Rastogi and Shim 1998, table 1: p = 1")]
    public bool UsePartitioning { get; set; } = false;

    /// <summary>
    /// Gets or sets the number of parts when <see cref="UsePartitioning"/> is on.
    /// </summary>
    /// <value>Number of partitions. Default is 4.</value>
    public int NumPartitions { get; set; } = 4;

    /// <summary>
    /// Gets or sets how far each part is clustered before the parts are joined, or before the first outliers are removed.
    /// </summary>
    /// <value>
    /// Default is 3: merging stops at a third of the rows. Has no effect without <see cref="UsePartitioning"/> and
    /// <see cref="RemoveOutliers"/>.
    /// </value>
    [PaperDefault(3.0, Source = "Guha, Rastogi and Shim 1998, section 5: q")]
    public double PartitionReduction { get; set; } = 3;

    /// <summary>
    /// Gets or sets whether outliers are left out while merging.
    /// </summary>
    /// <value>Default is true.</value>
    /// <remarks>
    /// <para>
    /// Rows still alone after the first step (see <see cref="PartitionReduction"/>) are removed, and later groups of up to
    /// <see cref="MaxOutlierGroupSize"/> rows, when twice the wanted number of clusters is left. Removed rows shape no
    /// cluster, but still get a label, never -1: that of the cluster with the nearest representative point. Predict labels
    /// new rows by the same rule. The training notices of the build say how many rows were removed.
    /// </para>
    /// <para><b>For Beginners:</b> This keeps a few odd rows from becoming clusters of their own. Turn it off if very small
    /// groups matter to you.
    /// </para>
    /// </remarks>
    [PaperDefault(true, Source = "Guha, Rastogi and Shim 1998, section 5: outliers are removed in two steps")]
    public bool RemoveOutliers { get; set; } = true;

    /// <summary>
    /// Gets or sets the largest group of rows that counts as outliers close to the end of the merging.
    /// </summary>
    /// <value>Default is 5. Only used with <see cref="RemoveOutliers"/>.</value>
    [PaperDefault(5, Source = "Guha, Rastogi and Shim 1998, section 5: clusters containing as many as 5 points")]
    public int MaxOutlierGroupSize { get; set; } = 5;
}
