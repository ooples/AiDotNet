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
    /// <value>A positive integer, default 8.</value>
    /// <remarks><para><b>For Beginners:</b> More clusters let the model distinguish smaller groups of similar observations.</para></remarks>
    public int NumClusters { get; set; } = 8;

    /// <summary>
    /// Gets or sets the fraction of the points the large clusters hold together (He et al.'s alpha), in (0, 1].
    /// Default is 0.9.
    /// </summary>
    /// <value>A fraction in (0, 1], default 0.9.</value>
    /// <remarks><para><b>For Beginners:</b> This sets how much of the data the large groups should cover.</para></remarks>
    [PaperDefault(0.9, Source = "He, Xu and Deng 2003, Sec. 5 (the large/small split LDCOF adopts): alpha = 90%")]
    public double Alpha { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets the size ratio |C_b| / |C_(b+1)| between consecutive clusters (sorted by size) that marks the
    /// boundary between large and small clusters (He et al.'s beta); at least 1. Default is 5.
    /// </summary>
    /// <value>A ratio of at least 1, default 5.</value>
    /// <remarks><para><b>For Beginners:</b> A larger ratio requires a bigger drop in size to separate small groups from large ones.</para></remarks>
    [PaperDefault(5.0, Source = "He, Xu and Deng 2003, Sec. 5 (the large/small split LDCOF adopts): beta = 5")]
    public double Beta { get; set; } = 5;

    /// <summary>
    /// Gets or sets the number of k-means++ starts; the one with the smallest sum of squared distances is kept.
    /// Default is 10.
    /// </summary>
    /// <value>A positive integer, default 10.</value>
    /// <remarks><para><b>For Beginners:</b> Each start runs k-means from different initial centers. More starts cost more fitting time and can find a better grouping.</para></remarks>
    public int NInit { get; set; } = 10;

    /// <summary>
    /// Gets or sets the expected proportion of anomalies, in (0, 0.5]. Default is 0.1 (10%).
    /// </summary>
    /// <value>A fraction in (0, 0.5], default 0.1.</value>
    /// <remarks><para><b>For Beginners:</b> This fraction sets the score threshold used to label unusual rows.</para></remarks>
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
