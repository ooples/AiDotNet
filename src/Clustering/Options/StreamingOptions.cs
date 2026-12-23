using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for Online/Streaming K-Means.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Online K-Means processes data points one at a time or in small batches,
/// making it suitable for streaming data or datasets too large to fit in memory.
/// </para>
/// <para><b>For Beginners:</b> Regular clustering loads ALL data at once.
/// That's a problem when:
/// - Data is too big to fit in memory
/// - Data arrives continuously (streaming)
/// - You need real-time updates
///
/// Online K-Means solves this by:
/// - Processing one point (or small batch) at a time
/// - Incrementally updating cluster centers
/// - Never needing to see all data at once
///
/// The learning rate controls how much new data affects existing clusters.
/// </para>
/// </remarks>
[PaperDefault(nameof(MaxIterations), 1, Source = "MacQueen 1967: each point is used once, in the order given")]
public class OnlineKMeansOptions<T> : IterativeClusteringOptions<T>
{
    /// <summary>
    /// Initializes OnlineKMeansOptions with appropriate defaults.
    /// </summary>
    public OnlineKMeansOptions()
    {
        MaxIterations = 1;
    }

    /// <summary>
    /// Gets or sets the number of clusters.
    /// </summary>
    /// <value>Number of clusters. Default is 3.</value>
    public int NumClusters { get; set; } = 3;

    /// <summary>
    /// Gets or sets a fixed learning rate for center updates, or <c>null</c> for Sculley's per-center rate.
    /// </summary>
    /// <value>Learning rate in (0, 1], or <c>null</c>. Default is <c>null</c>.</value>
    /// <remarks>
    /// <para>
    /// With the default <c>null</c>, every center moves with its own rate 1/v[c], where v[c] is the number of
    /// points that center has absorbed (Sculley 2010, "Web-Scale K-Means Clustering"; MacQueen's running mean
    /// for a batch of one, and scikit-learn's <c>MiniBatchKMeans</c> update). Each center is then exactly the
    /// mean of the points assigned to it so far.
    /// </para>
    /// <para>
    /// Set a value to use one shared, fixed rate instead (an exponentially weighted center that keeps adapting
    /// to drift in a non-stationary stream); <see cref="DecayLearningRate"/> and <see cref="MinLearningRate"/>
    /// apply only to this fixed rate.
    /// </para>
    /// </remarks>
    public double? LearningRate { get; set; }

    /// <summary>
    /// Gets or sets whether to decay the fixed <see cref="LearningRate"/> over time.
    /// </summary>
    /// <value>True to decay learning rate. Default is true.</value>
    public bool DecayLearningRate { get; set; } = true;

    /// <summary>
    /// Gets or sets the minimum learning rate when decaying the fixed <see cref="LearningRate"/>.
    /// </summary>
    /// <value>Minimum learning rate. Default is 0.0001.</value>
    public double MinLearningRate { get; set; } = 0.0001;
}
