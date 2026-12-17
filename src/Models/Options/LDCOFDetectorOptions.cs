using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for <see cref="AiDotNet.AnomalyDetection.DistanceBased.LDCOFDetector{T}"/>, the Local
/// Density Cluster-Based Outlier Factor of Amer and Goldstein (2012).
/// </summary>
/// <remarks>
/// <para>
/// LDCOF clusters the data with k-means, splits the clusters into large and small with the rule of He et al. (2003),
/// and scores a point by its distance to its (nearest large) cluster center divided by that cluster's average
/// member distance.
/// </para>
/// <para>
/// <b>For Beginners:</b> <see cref="NumClusters"/> is how many groups the data is split into. <see cref="Alpha"/>
/// and <see cref="Beta"/> decide which groups count as "large" (normal); points in the remaining small groups are
/// measured against the nearest large group. <see cref="Contamination"/> is the share of points you expect to be
/// anomalies, which sets the decision threshold.
/// </para>
/// <para>
/// <b>Paper settings.</b> The paper states no recommended defaults. Its experiments (Sec. 5, p. 10) cluster with k-means
/// at k = 30 and set beta to infinity, so that only alpha decides the split, and those two settings ship here. Sec. 3
/// adds that overestimating the number of clusters generally works better. The paper's best alpha depends on the
/// data (0.9, 1.0 and 0.8 across its three datasets, Sec. 5), so <see cref="Alpha"/> keeps He et al.'s 0.9 and
/// declares no paper value. On data with no more rows than <see cref="NumClusters"/>, the detector clusters into
/// n - 1 groups (at least 2) instead.
/// </para>
/// </remarks>
public class LDCOFDetectorOptions : ModelOptions
{
    /// <summary>
    /// Gets or sets the number of k-means clusters. Default is 30, the paper's setting. A fit on n &lt;= k rows uses
    /// n - 1 clusters (at least 2).
    /// </summary>
    [PaperDefault(30, Source = "Sec. 5, p. 10: the algorithms operate on the output of k-means with k set to 30")]
    public int NumClusters { get; set; } = 30;

    /// <summary>
    /// Gets or sets the fraction of the points the large clusters hold together (He et al.'s alpha), in (0, 1].
    /// Default is 0.9.
    /// </summary>
    public double Alpha { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets the minimum size ratio between the last large cluster and the next one (He et al.'s beta), at
    /// least 1. Default is positive infinity, the paper's setting, under which only <see cref="Alpha"/> decides the
    /// split.
    /// </summary>
    [PaperDefault(double.PositiveInfinity, Source = "Sec. 5, p. 10: beta was set to infinity such that the partitioning is only determined by the choice of alpha")]
    public double Beta { get; set; } = double.PositiveInfinity;

    /// <summary>
    /// Gets or sets the expected proportion of anomalies, in (0, 0.5]. Default is 0.1 (10%).
    /// </summary>
    public double Contamination { get; set; } = 0.1;

    /// <summary>
    /// Checks every setting and throws <see cref="ArgumentOutOfRangeException"/> naming the first invalid one.
    /// </summary>
    public void Validate()
    {
        if (NumClusters < 1)
            throw new ArgumentOutOfRangeException(nameof(NumClusters), "NumClusters must be at least 1. The paper uses 30.");
        if (double.IsNaN(Alpha) || Alpha <= 0 || Alpha > 1)
            throw new ArgumentOutOfRangeException(nameof(Alpha), "Alpha must be in (0, 1]. Recommended is 0.9.");
        if (double.IsNaN(Beta) || Beta < 1)
            throw new ArgumentOutOfRangeException(nameof(Beta), "Beta must be at least 1. The paper uses positive infinity.");
        if (double.IsNaN(Contamination) || Contamination <= 0 || Contamination > 0.5)
            throw new ArgumentOutOfRangeException(nameof(Contamination), "Contamination must be in (0, 0.5]. Recommended is 0.1.");
    }
}
