using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for OPTICS clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// OPTICS (Ordering Points To Identify the Clustering Structure) is a density-based
/// algorithm similar to DBSCAN but doesn't require a specific epsilon value upfront.
/// Instead, it creates an ordering of points and their reachability distances.
/// </para>
/// <para><b>For Beginners:</b> OPTICS is like DBSCAN but smarter about finding clusters.
///
/// The problem with DBSCAN:
/// - You must choose epsilon carefully
/// - One epsilon might not work for all clusters
///
/// OPTICS solves this by:
/// - Computing "reachability distances" for all points
/// - Creating an ordering that reveals cluster structure
/// - Allowing you to extract clusters at different density levels
///
/// Think of it like hiking through mountains:
/// - Valleys are dense clusters
/// - Peaks are boundaries between clusters
/// - You can see the structure at different altitudes
/// </para>
/// </remarks>
public class OPTICSOptions<T> : ClusteringOptions<T>
{
    /// <summary>
    /// Gets or sets the minimum number of samples in a neighborhood.
    /// </summary>
    /// <value>Minimum samples. Default is 5.</value>
    [PaperDefault(5, Source = "scikit-learn 1.10.0, OPTICS: min_samples=5")]
    public int MinSamples { get; set; } = 5;

    /// <summary>
    /// Gets or sets the maximum epsilon distance.
    /// </summary>
    /// <value>Maximum distance for neighbors. Default is infinity.</value>
    /// <remarks>
    /// Unlike DBSCAN, this is just an upper bound for efficiency.
    /// Setting a reasonable maximum improves performance.
    /// </remarks>
    [PaperDefault(double.PositiveInfinity, Source = "scikit-learn 1.10.0, OPTICS: max_eps=inf")]
    public double MaxEpsilon { get; set; } = double.PositiveInfinity;

    /// <summary>
    /// Gets or sets the cluster extraction method.
    /// </summary>
    /// <value>Extraction method. Default is Xi.</value>
    [PaperDefault(OPTICSExtractionMethod.Xi, Source = "scikit-learn 1.10.0, OPTICS: cluster_method='xi'")]
    public OPTICSExtractionMethod ExtractionMethod { get; set; } = OPTICSExtractionMethod.Xi;

    /// <summary>
    /// Gets or sets the xi parameter for Xi extraction method.
    /// </summary>
    /// <value>Xi value (0 to 1). Default is 0.05.</value>
    /// <remarks>
    /// <para>
    /// Controls cluster steepness. Higher values create fewer, larger clusters.
    /// Lower values create more, smaller clusters.
    /// </para>
    /// </remarks>
    [PaperDefault(0.05, Source = "scikit-learn 1.10.0, OPTICS: xi=0.05")]
    public double Xi { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets the epsilon for DBSCAN-style extraction.
    /// </summary>
    /// <value>Epsilon for cluster extraction, or null to use Xi method.</value>
    public double? ClusterEpsilon { get; set; }

    /// <summary>
    /// Gets or sets the minimum cluster size as fraction of total points.
    /// </summary>
    /// <value>
    /// Minimum cluster size fraction. Default is 0, which uses <see cref="MinSamples"/> as the minimum cluster size,
    /// as scikit-learn's <c>OPTICS(min_cluster_size=None)</c> does. A positive fraction gives
    /// <c>max(2, (int)(fraction * n))</c>, truncated as scikit-learn truncates it.
    /// </value>
    [PaperDefault(0.0, Source = "scikit-learn 1.10.0, OPTICS: min_cluster_size=None")]
    public double MinClusterSizeFraction { get; set; }

    /// <summary>
    /// Gets or sets the smallest number of rows in a cluster of the ξ method.
    /// </summary>
    /// <value>Default is null: <see cref="MinClusterSizeFraction"/> applies, or <see cref="MinSamples"/> if that is 0.</value>
    public int? MinClusterSize { get; set; }

    /// <summary>
    /// Gets or sets the number of threads that calculate the core distances.
    /// </summary>
    /// <value>
    /// A positive number of threads, -1 for every processor, -2 for all but one, and so on. Default is 1. The result does
    /// not depend on it.
    /// </value>
    [PaperDefault(1, Source = "scikit-learn 1.10.0, OPTICS: n_jobs=None, one thread")]
    public int NumJobs { get; set; } = 1;

    /// <summary>
    /// Gets or sets the neighbor finding algorithm.
    /// </summary>
    /// <value>The algorithm to use. Default is Auto.</value>
    [PaperDefault(NeighborAlgorithm.Auto, Source = "scikit-learn 1.10.0, OPTICS: algorithm='auto'")]
    public NeighborAlgorithm Algorithm { get; set; } = NeighborAlgorithm.Auto;

    /// <summary>
    /// Gets or sets the leaf size for tree algorithms.
    /// </summary>
    /// <value>Leaf size. Default is 30.</value>
    [PaperDefault(30, Source = "scikit-learn 1.10.0, OPTICS: leaf_size=30")]
    public int LeafSize { get; set; } = 30;

    /// <summary>
    /// Gets or sets the predecessor correction setting.
    /// </summary>
    /// <value>True to apply correction. Default is true.</value>
    [PaperDefault(true, Source = "scikit-learn 1.10.0, OPTICS: predecessor_correction=True")]
    public bool PredecessorCorrection { get; set; } = true;
}

/// <summary>
/// Methods for extracting clusters from OPTICS output.
/// </summary>
public enum OPTICSExtractionMethod
{
    /// <summary>
    /// Xi method: Finds steep areas in the reachability plot.
    /// Best for hierarchical cluster structures.
    /// </summary>
    Xi,

    /// <summary>
    /// DBSCAN-style: Cuts the reachability plot at a fixed epsilon.
    /// Produces flat clusters like DBSCAN.
    /// </summary>
    DbscanStyle
}
