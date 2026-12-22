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
}
