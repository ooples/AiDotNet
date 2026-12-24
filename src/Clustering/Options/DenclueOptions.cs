using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for DENCLUE clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DENCLUE (DENsity-based CLUstEring) uses kernel density estimation
/// to find clusters. Points are attracted to density maxima using
/// gradient ascent, and clusters are formed by grouping points that
/// converge to the same attractor.
/// </para>
/// <para><b>For Beginners:</b> DENCLUE sees data as a "landscape" where
/// dense areas form "mountains" (attractors).
///
/// Imagine pouring water on a terrain:
/// - Water flows downhill to valleys
/// - In DENCLUE, points "flow uphill" to peaks
/// - Points reaching the same peak form a cluster
///
/// Key parameters:
/// - Bandwidth (h): Controls how wide the "mountains" are
///   - Small h: Many narrow peaks (more clusters)
///   - Large h: Few wide peaks (fewer clusters)
/// - MinDensity: Minimum density for a peak to be a cluster center
/// </para>
/// </remarks>
public class DenclueOptions<T> : ClusteringOptions<T>
{
    /// <summary>
    /// Gets or sets how many steps a point climbs at most.
    /// </summary>
    /// <value>Default is 100.</value>
    public int MaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets whether clusters are joined when their attractors are linked by a path along which the density stays at
    /// <see cref="MinDensity"/> or above.
    /// </summary>
    /// <value>
    /// Default is false: every attractor has its own cluster, which the paper calls center-defined. True gives the paper's
    /// clusters of arbitrary shape, such as a ring.
    /// </value>
    [PaperDefault(false, Source = "Hinneburg and Keim 1998: a cluster has one density attractor (center-defined)")]
    public bool ConnectAttractors { get; set; }

    /// <summary>
    /// Gets or sets the bandwidth parameter for the Gaussian kernel.
    /// </summary>
    /// <value>
    /// Bandwidth (h) in the units of the data. Default is null: chosen from the data. As the paper advises, the fit takes the middle of
    /// the longest range of bandwidths, by their ratio, over which the number of clusters stays the same. It tries 28 values from 2
    /// down to 0.05 standard deviations on at most 500 rows. <c>Denclue.FittedBandwidth</c> has the result.
    /// </value>
    /// <remarks>
    /// <para>
    /// Controls the width of the Gaussian kernel used for density estimation.
    /// Smaller values make the density function more peaked; larger values
    /// smooth it out.
    /// </para>
    /// </remarks>
    public double? Bandwidth { get; set; }

    /// <summary>
    /// Gets or sets the minimum density threshold for cluster attractors.
    /// </summary>
    /// <value>
    /// Minimum density. Default is null: the density of three training rows in the same place, which works for any number of columns
    /// and any scale.
    /// </value>
    /// <remarks>
    /// <para>
    /// Points converging to attractors with density below this threshold
    /// are considered noise and not assigned to any cluster.
    /// </para>
    /// </remarks>
    public double? MinDensity { get; set; }

    /// <summary>
    /// Gets or sets the convergence threshold for hill climbing, as a part of the bandwidth.
    /// </summary>
    /// <value>Convergence threshold. A point stops climbing after a step shorter than this times the bandwidth. Default is 1e-6.</value>
    public double ConvergenceThreshold { get; set; } = 1e-6;

    /// <summary>
    /// Gets or sets the distance threshold for merging attractors.
    /// </summary>
    /// <value>Attractor merge threshold in the units of the data. Default is null: a tenth of the bandwidth.</value>
    /// <remarks>
    /// <para>
    /// Attractors closer than this threshold are merged into a single cluster.
    /// This helps avoid creating many tiny clusters from nearly identical attractors.
    /// </para>
    /// </remarks>
    public double? AttractorMergeThreshold { get; set; }
}
