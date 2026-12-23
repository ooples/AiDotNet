using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for K-Medoids (PAM) clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// K-Medoids is similar to K-Means but uses actual data points (medoids) as
/// cluster centers instead of means. This makes it more robust to outliers
/// and allows use of any distance metric.
/// </para>
/// <para><b>For Beginners:</b> K-Medoids uses real data points as cluster centers.
///
/// K-Means vs K-Medoids:
/// - K-Means: Centers are averages (may not be real points)
/// - K-Medoids: Centers are actual data points (medoids)
///
/// When to use K-Medoids:
/// - Data has outliers (medoids are more robust)
/// - Need interpretable cluster representatives
/// - Distance metric isn't Euclidean
/// - Categorical or mixed data
///
/// PAM (Partitioning Around Medoids) is the classic algorithm:
/// 1. Initialize with random medoids
/// 2. Assign points to nearest medoid
/// 3. Try swapping medoids with non-medoids
/// 4. Keep swaps that reduce total cost
/// 5. Repeat until no improvement
/// </para>
/// </remarks>
public class KMedoidsOptions<T> : ClusteringOptions<T>
{
    /// <summary>
    /// Gets or sets the number of clusters.
    /// </summary>
    /// <value>Number of clusters. Default is 8.</value>
    public int NumClusters { get; set; } = 8;

    /// <summary>
    /// Gets or sets the initialization method.
    /// </summary>
    /// <value>Default is Random. <see cref="InitialMedoids"/> takes precedence.</value>
    [PaperDefault(KMedoidsInit.Random, Source = "kmedoids 0.5.5 (Schubert and Lenssen), KMedoids: init='random'")]
    public KMedoidsInit Init { get; set; } = KMedoidsInit.Random;

    /// <summary>
    /// Gets or sets the rows to start with.
    /// </summary>
    /// <value>One row number per cluster. Default is null.</value>
    public int[]? InitialMedoids { get; set; }

    /// <summary>
    /// Gets or sets how many random starts are run. The one with the smallest sum of distances is kept.
    /// </summary>
    /// <value>Default is 1. A start with <see cref="InitialMedoids"/> or Build is not random and runs once.</value>
    [PaperDefault(1, Source = "kmedoids 0.5.5 (Schubert and Lenssen), KMedoids: one start")]
    public int NumInitializations { get; set; } = 1;

    /// <summary>
    /// Gets or sets how often the algorithm goes through the rows at most.
    /// </summary>
    /// <value>Default is 300.</value>
    [PaperDefault(300, Source = "kmedoids 0.5.5 (Schubert and Lenssen), KMedoids: max_iter=300")]
    public int MaxIterations { get; set; } = 300;

    /// <summary>
    /// Gets or sets the algorithm variant.
    /// </summary>
    /// <value>Default is FasterPAM.</value>
    [PaperDefault(KMedoidsAlgorithm.FasterPAM, Source = "kmedoids 0.5.5 (Schubert and Lenssen), KMedoids: method='fasterpam'")]
    public KMedoidsAlgorithm Algorithm { get; set; } = KMedoidsAlgorithm.FasterPAM;

    /// <summary>
    /// Gets or sets whether the data are the distances between the rows, a square matrix, instead of the rows.
    /// </summary>
    /// <value>Default is false. When true, <c>Predict</c> takes the distances of the new rows to every training row.</value>
    public bool PrecomputedDistances { get; set; }
}

/// <summary>
/// Initialization methods for K-Medoids.
/// </summary>
public enum KMedoidsInit
{
    /// <summary>
    /// Random initialization.
    /// </summary>
    Random,

    /// <summary>
    /// K-Medoids++ initialization (like K-Means++).
    /// </summary>
    KMedoidsPlusPlus,

    /// <summary>
    /// BUILD heuristic from original PAM paper.
    /// </summary>
    Build
}

/// <summary>
/// Algorithm variants for K-Medoids.
/// </summary>
public enum KMedoidsAlgorithm
{
    /// <summary>
    /// Partitioning Around Medoids: makes the best of all swaps, and tries each one on its own.
    /// </summary>
    PAM,

    /// <summary>
    /// The same swaps as PAM, but all medoids are tried at once, which is faster with many clusters.
    /// </summary>
    FastPAM,

    /// <summary>
    /// Makes the most central row of each cluster its medoid and assigns the rows again. Often finds worse clusters.
    /// </summary>
    Alternate,

    /// <summary>
    /// Makes every swap that helps at once, instead of only the best one. By far the fastest, with results as good as PAM's.
    /// </summary>
    FasterPAM
}
