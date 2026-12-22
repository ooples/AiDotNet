namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options shared by the clustering algorithms that repeat a step until it converges.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Algorithms that make one pass over the data, such as DBSCAN, OPTICS and agglomerative clustering, have no iterations to
/// limit and derive from <see cref="ClusteringOptions{T}"/> directly.
/// </para>
/// <para><b>For Beginners:</b> These settings decide how long the algorithm keeps improving its answer:
/// at most <see cref="MaxIterations"/> times, stopping early once a round changes less than <see cref="Tolerance"/>.
/// </para>
/// </remarks>
public class IterativeClusteringOptions<T> : ClusteringOptions<T>
{
    /// <summary>
    /// Gets or sets the maximum number of iterations.
    /// </summary>
    /// <value>The maximum iterations. Default is 300.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Clustering algorithms iterate (repeat steps) until they
    /// find a good solution or reach this limit. Higher values allow more refinement
    /// but take longer to run.
    /// </para>
    /// </remarks>
    public int MaxIterations { get; set; } = 300;

    /// <summary>
    /// Gets or sets the convergence tolerance.
    /// </summary>
    /// <value>The tolerance for declaring convergence. Default is 1e-4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When changes between iterations become smaller than
    /// this value, the algorithm stops. Smaller values mean more precise results
    /// but potentially more iterations.
    /// </para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the number of times to run with different random initializations; the best run is kept.
    /// </summary>
    /// <value>
    /// The number of runs, or null for the algorithm's own rule. Default is null. For <see cref="KMeansOptions{T}"/>
    /// that is 1 run from k-means++ or given centers and 10 from random rows (scikit-learn's <c>n_init='auto'</c>); for
    /// <see cref="MiniBatchKMeansOptions{T}"/> it is 1 and 3;
    /// every other algorithm that restarts runs 10 times unless its own options say otherwise.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Since random starting points can lead to different
    /// results, running multiple times and keeping the best result helps find
    /// a better solution. Higher values improve quality but take longer.
    /// </para>
    /// </remarks>
    public int? NumInitializations { get; set; }
}
