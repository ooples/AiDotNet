using AiDotNet.Attributes;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.Options;

/// <summary>
/// Configuration options for Gaussian Mixture Model clustering.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// GMM assumes data is generated from a mixture of several Gaussian distributions.
/// It finds the parameters of these distributions using the Expectation-Maximization (EM) algorithm.
/// </para>
/// <para><b>For Beginners:</b> GMM is like finding overlapping groups in data.
///
/// Imagine drops of different colored paint on paper:
/// - K-Means: Draws hard boundaries between colors
/// - GMM: Allows colors to blend, giving probability of belonging to each
///
/// Key features:
/// - Soft clustering: Each point has probabilities for all clusters
/// - Captures different cluster shapes and sizes
/// - Based on statistical modeling
///
/// When to use GMM:
/// - Clusters have different sizes or shapes
/// - You need probability of cluster membership
/// - Data might have overlapping clusters
/// </para>
/// </remarks>
[PaperDefault(nameof(MaxIterations), 100, Source = "scikit-learn 1.10.0, GaussianMixture: max_iter=100")]
[PaperDefault(nameof(Tolerance), 1e-3, Source = "scikit-learn 1.10.0, GaussianMixture: tol=1e-3")]
[PaperDefault(nameof(NumInitializations), 1, Source = "scikit-learn 1.10.0, GaussianMixture: n_init=1")]
public class GMMOptions<T> : GaussianMixtureOptions<T>
{
    /// <summary>
    /// Gets or sets the weights to start from, instead of those of the starting responsibilities.
    /// </summary>
    /// <value>One value per component, each between 0 and 1 and together 1, or null (the default).</value>
    public Vector<T>? InitialWeights { get; set; }

    /// <summary>
    /// Gets or sets the means to start from, instead of those of the starting responsibilities.
    /// </summary>
    /// <value>One row per component, or null (the default).</value>
    public Matrix<T>? InitialMeans { get; set; }

    /// <summary>
    /// Gets or sets the precisions (inverse covariances) to start from, instead of those of the starting responsibilities.
    /// </summary>
    /// <value>
    /// Null (the default), or a tensor whose shape depends on <see cref="CovarianceType"/>: [components, features, features]
    /// for Full, [features, features] for Tied, [components, features] for Diagonal and [components] for Spherical.
    /// </value>
    public Tensor<T>? InitialPrecisions { get; set; }
}
