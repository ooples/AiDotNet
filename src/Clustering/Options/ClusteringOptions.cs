using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Base configuration options for clustering algorithms.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This class provides common configuration options shared by most clustering algorithms.
/// Specific clustering implementations may extend this with algorithm-specific options.
/// Inherits from ModelOptions to provide the standard Seed property for reproducibility.
/// </para>
/// <para><b>For Beginners:</b> These are the settings you can adjust to control
/// how the clustering algorithm works.
///
/// Common options include:
/// - How many iterations to run
/// - When to stop (convergence threshold)
/// - Random seed for reproducibility (inherited Seed property)
/// - Which distance metric to use
/// </para>
/// </remarks>
public class ClusteringOptions<T> : ModelOptions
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
    [PaperDefault(300, Source = "scikit-learn KMeans default (max_iter=300)")]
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
    [PaperDefault(1e-4, Source = "scikit-learn KMeans default (tol=1e-4)")]
    public double Tolerance { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the number of times to run with different random initializations.
    /// </summary>
    /// <value>
    /// Number of initializations. Default is 1, as in scikit-learn (n_init='auto'); with random starting centers k-means has 10 and
    /// mini-batch k-means 3, also as there.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Since random starting points can lead to different
    /// results, running multiple times and keeping the best result helps find
    /// a better solution. Higher values improve quality but take longer.
    /// </para>
    /// </remarks>
    [PaperDefault(1, Source = "scikit-learn KMeans default (n_init='auto', 1 for k-means++)")]
    public int NumInitializations
    {
        get => _numInitializations ?? DefaultNumInitializations;
        set => _numInitializations = value;
    }

    private int? _numInitializations;

    // The number for the other settings as they are now.
    private protected virtual int DefaultNumInitializations => 1;

    /// <summary>
    /// Gets or sets the verbosity level for logging.
    /// </summary>
    /// <value>0 for silent, 1 for progress, 2 for detailed. Default is 0.</value>
    [PaperDefault(0, Source = "scikit-learn clustering default (verbose=0, silent)")]
    public int Verbose { get; set; } = 0;

    /// <summary>
    /// Gets or sets the distance metric to use.
    /// </summary>
    /// <value>The distance metric, or null to use algorithm default (typically Euclidean).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Different distance metrics are better for different
    /// types of data. Euclidean is the most common, but Cosine is better for text,
    /// and Manhattan can be better for high-dimensional data.
    /// </para>
    /// </remarks>
    public IDistanceMetric<T>? DistanceMetric { get; set; }

    /// <summary>
    /// Gets or sets whether saved files may contain training rows that new predictions do not need.
    /// </summary>
    /// <value>Defaults to false. Models that need training rows for prediction still save those rows.</value>
    /// <remarks>
    /// <para>
    /// With true, a loaded model has the training rows and the results that rows could be worked out from: affinity and similarity
    /// matrices, spectral embeddings, dendrograms and memberships.
    /// </para>
    /// <para>
    /// With false, a loaded model still gives training rows their fitted labels: of the rows that its rule for new rows
    /// would label otherwise, it has hashes. The fitted labels themselves are always saved. Clones in memory always have everything. Models whose rule compares new
    /// rows with training rows, such as DBSCAN, save those in both cases; their documentation says so.
    /// </para>
    /// <para>
    /// This option is for saving the model itself. To save a result from <c>AiModelBuilder</c> with its training data,
    /// set <see cref="AiDotNet.Models.Options.ModelSaveOptions.IncludeTrainingData"/>; it covers the model as well.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this off if anyone else gets the file and your data is private.</para>
    /// </remarks>
    [PaperDefault(false, Source = "Library serialization default: omit training rows not required for prediction")]
    public bool SaveTrainingRows { get; set; }
}
