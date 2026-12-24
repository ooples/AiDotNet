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
/// - Random seed for reproducibility (inherited Seed property)
/// - Which distance metric to use
///
/// Algorithms that repeat steps until they settle add how often and how long to repeat them: see
/// <see cref="IterativeClusteringOptions{T}"/>.
/// </para>
/// </remarks>
public class ClusteringOptions<T> : ModelOptions
{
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
    /// Gets or sets how often each feature is shuffled when its importance is measured.
    /// </summary>
    /// <value>Default is 5. More shuffles give a steadier value and take proportionally longer.</value>
    public int FeatureImportanceShuffles { get; set; } = 5;

    /// <summary>
    /// Gets or sets how many training rows, drawn at random, the model keeps in memory to measure feature importance on.
    /// </summary>
    /// <value>Default is 1000. Saved files leave the rows out unless <see cref="SaveTrainingRows"/> is set.</value>
    public int FeatureImportanceSampleSize { get; set; } = 1000;

    /// <summary>
    /// Gets or sets how rows are assigned to the fitted clusters.
    /// </summary>
    /// <value>Default is null: the model's own rule, or <see cref="ClusterPredictionRule.RepresentativePoints"/> if it has none.</value>
    /// <remarks>
    /// <para>
    /// Agglomerative, spectral, consensus and CURE clustering use this option. CURE starts from its own representatives when
    /// it is null. Every other model has a rule of its own and refuses to train with any value but null.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this unset. See <see cref="ClusterPredictionRule"/> for when to change it.</para>
    /// </remarks>
    public ClusterPredictionRule? PredictionRule { get; set; }

    /// <summary>
    /// Gets or sets how many points <see cref="ClusterPredictionRule.RepresentativePoints"/> starts with, for all clusters together.
    /// </summary>
    /// <value>
    /// Default is 10, at least 1. Every cluster gets at least one, and more are added until each training row gets its fitted
    /// label. More points follow the shape of the clusters more closely and make predictions slower.
    /// </value>
    public int NumPredictionPoints { get; set; } = 10;

    /// <summary>
    /// Gets or sets whether saved files may contain training rows that new predictions do not need.
    /// </summary>
    /// <value>Defaults to false. Models that need training rows for prediction still save those rows.</value>
    /// <remarks>
    /// <para>
    /// With true, a loaded model can still measure feature importance on its own sample, recognizes training rows and
    /// gives them their fitted labels, and has the results that rows could be worked out from: affinity and similarity
    /// matrices, spectral embeddings, dendrograms and memberships.
    /// </para>
    /// <para>
    /// With false, a loaded model labels a training row like any other row, which may differ from its fitted label unless
    /// <see cref="PredictionRule"/> keeps it. The fitted labels themselves are always saved. Clones in memory always have everything. Models whose rule compares new
    /// rows with training rows, such as DBSCAN, save those in both cases; their documentation says so.
    /// </para>
    /// <para>
    /// This option is for saving the model itself. To save a result from <c>AiModelBuilder</c> with its training data,
    /// set <see cref="AiDotNet.Models.Options.ModelSaveOptions.IncludeTrainingData"/>; it covers the model as well.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this off if anyone else gets the file and your data is private.</para>
    /// </remarks>
    public bool SaveTrainingRows { get; set; }
}
