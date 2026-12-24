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
/// </remarks>
public class LDCOFDetectorOptions : ModelOptions
{
    /// <summary>Gets or sets the number of k-means clusters. Default is 8.</summary>
    public int NumClusters { get; set; } = 8;

    /// <summary>
    /// Gets or sets the fraction of the points the large clusters hold together (He et al.'s alpha), in (0, 1].
    /// Default is 0.9.
    /// </summary>
    [PaperDefault(0.9, Source = "He, Xu and Deng 2003, Sec. 5 (the large/small split LDCOF adopts): alpha = 90%")]
    public double Alpha { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets the size ratio |C_b| / |C_(b+1)| between consecutive clusters (sorted by size) that marks the
    /// boundary between large and small clusters (He et al.'s beta); at least 1. Default is 5.
    /// </summary>
    [PaperDefault(5.0, Source = "He, Xu and Deng 2003, Sec. 5 (the large/small split LDCOF adopts): beta = 5")]
    public double Beta { get; set; } = 5;

    /// <summary>
    /// Gets or sets the number of k-means++ starts; the one with the smallest sum of squared distances is kept.
    /// Default is 10.
    /// </summary>
    /// <value>The number of starts, at least 1. The time to train grows in proportion to it.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each start tries a different first guess for the clusters, and the best grouping is kept.
    /// More starts take longer and can find a better grouping.</para>
    /// </remarks>
    public int NInit { get; set; } = 10;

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
            throw new ArgumentOutOfRangeException(nameof(NumClusters), "NumClusters must be at least 1. Recommended is 8.");
        if (double.IsNaN(Alpha) || Alpha <= 0 || Alpha > 1)
            throw new ArgumentOutOfRangeException(nameof(Alpha), "Alpha must be in (0, 1]. Recommended is 0.9.");
        if (double.IsNaN(Beta) || Beta < 1)
            throw new ArgumentOutOfRangeException(nameof(Beta), "Beta must be at least 1. Recommended is 5.");
        if (NInit < 1)
            throw new ArgumentOutOfRangeException(nameof(NInit), "NInit must be at least 1. Recommended is 10.");
        if (double.IsNaN(Contamination) || Contamination <= 0 || Contamination > 0.5)
            throw new ArgumentOutOfRangeException(nameof(Contamination), "Contamination must be in (0, 0.5]. Recommended is 0.1.");
    }
}
