using AiDotNet.Attributes;
using AiDotNet.Classification.Neighbors;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for K-Nearest Neighbors classifiers.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// K-Nearest Neighbors (KNN) is a simple, instance-based learning algorithm that classifies
/// samples based on the majority class among their k nearest neighbors in the feature space.
/// </para>
/// <para><b>For Beginners:</b> KNN is like asking your neighbors for advice!
///
/// When you need to classify a new sample:
/// 1. Find the k training samples closest to it
/// 2. Look at what classes those neighbors belong to
/// 3. Predict the most common class among those neighbors
///
/// Example: To predict if a movie is "Action" or "Comedy":
/// - Find 5 similar movies (based on runtime, budget, etc.)
/// - If 4 are Action and 1 is Comedy, predict "Action"
///
/// Key settings:
/// - K (N_Neighbors): How many neighbors to consider (default: 5)
/// - Metric: How to measure distance (Euclidean, Manhattan, etc.)
/// </para>
/// </remarks>
public class KNeighborsOptions<T> : ClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the number of neighbors to use for classification.
    /// </summary>
    /// <value>
    /// The number of neighbors (k). Default is 5.
    /// </value>
    /// <remarks>
    /// <para>
    /// Smaller values of k make the model more sensitive to noise but can capture
    /// local patterns. Larger values provide smoother decision boundaries but may
    /// miss local patterns.
    /// </para>
    /// <para><b>For Beginners:</b> K is the number of neighbors to ask for their opinion.
    ///
    /// - K = 1: Only look at the single closest neighbor (very sensitive to noise)
    /// - K = 5: Look at 5 closest neighbors (good balance)
    /// - K = 20: Look at 20 neighbors (smoother but may ignore local patterns)
    ///
    /// Odd values are often preferred to avoid ties in binary classification.
    /// </para>
    /// </remarks>
    public int NNeighbors { get; set; } = 5;

    /// <summary>
    /// Gets or sets the distance metric used to find nearest neighbors.
    /// </summary>
    /// <value>
    /// The distance metric. Default is Euclidean.
    /// </value>
    /// <remarks>
    /// <para>
    /// The choice of metric affects which points are considered "nearest."
    /// Euclidean distance works well for continuous features with similar scales.
    /// Manhattan distance can be better for high-dimensional data.
    /// </para>
    /// <para><b>For Beginners:</b> This determines how we measure "closeness."
    ///
    /// - Euclidean: Straight-line distance (like a bird flying)
    /// - Manhattan: Distance along axes (like walking city blocks)
    /// - Minkowski: Generalization of both (with parameter p)
    ///
    /// Euclidean is the most common choice for most problems.
    /// </para>
    /// </remarks>
    public DistanceMetric Metric { get; set; } = DistanceMetric.Euclidean;

    /// <summary>
    /// Gets or sets the weight function used in prediction.
    /// </summary>
    /// <value>
    /// The weighting scheme. Default is Uniform.
    /// </value>
    /// <remarks>
    /// <para>
    /// Uniform weighting treats all neighbors equally. Distance weighting gives
    /// closer neighbors more influence on the prediction.
    /// </para>
    /// <para><b>For Beginners:</b> Should all neighbors have equal say?
    ///
    /// - Uniform: Every neighbor's vote counts equally
    /// - Distance: Closer neighbors count more (weight = 1/distance)
    ///
    /// Distance weighting often works better because the closest neighbors
    /// are usually more relevant.
    /// </para>
    /// </remarks>
    public WeightingScheme Weights { get; set; } = WeightingScheme.Uniform;

    /// <summary>
    /// Gets or sets the power parameter for the Minkowski metric.
    /// </summary>
    /// <value>
    /// The Minkowski power parameter. Default is 2 (Euclidean).
    /// </value>
    /// <remarks>
    /// <para>
    /// Only used when Metric is Minkowski.
    /// p = 1 is equivalent to Manhattan distance.
    /// p = 2 is equivalent to Euclidean distance.
    /// </para>
    /// </remarks>
    public double P { get; set; } = 2.0;

    /// <summary>
    /// Gets or sets the algorithm used to compute nearest neighbors.
    /// </summary>
    /// <value>
    /// The search algorithm. Default is Auto.
    /// </value>
    /// <remarks>
    /// <para>
    /// Auto uses a k-d tree up to 15 features when fewer than half of the rows are neighbors, else brute force.
    /// BruteForce computes all pairwise distances (O(n*d) per query).
    /// KDTree uses a tree structure for faster queries in low dimensions.
    /// BallTree is better for high-dimensional data.
    /// </para>
    /// <para><b>For Beginners:</b> How to find neighbors efficiently.
    ///
    /// - Auto: Let the algorithm choose (recommended)
    /// - BruteForce: Compare to every training sample (slow but accurate)
    /// - KDTree: Use a tree structure (fast for small dimensions)
    /// - BallTree: Better for many dimensions
    /// </para>
    /// </remarks>
    [OptionBehaviourExempt("Chooses how the neighbors are searched for; every algorithm returns the same neighbors, so predictions cannot show it.")]
    public KNNAlgorithm Algorithm { get; set; } = KNNAlgorithm.Auto;

    /// <summary>
    /// Gets or sets the leaf size for tree-based algorithms.
    /// </summary>
    /// <value>
    /// The leaf size for KDTree or BallTree. Default is 30.
    /// </value>
    /// <remarks>
    /// <para>
    /// This affects the speed of tree construction and query, as well as
    /// memory requirements. Larger values create shallower trees.
    /// </para>
    /// </remarks>
    [OptionBehaviourExempt("Sets the leaf size of the k-d or ball tree; every leaf size returns the same neighbors, so predictions cannot show it.")]
    public int LeafSize { get; set; } = 30;

    /// <summary>
    /// Gets or sets how fast the weight falls with the distance, for <see cref="WeightingScheme.Softmax"/>.
    /// </summary>
    /// <value>Default is 1. A small value lets the nearest neighbor decide, a large one makes the neighbors count alike.</value>
    public double Temperature { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the width of the kernel weights, from <see cref="WeightingScheme.Gaussian"/> to <see cref="WeightingScheme.Cosine"/>.
    /// </summary>
    /// <value>
    /// Null (the default) uses the distance to the first row that is not a neighbor, so the width adapts to the data, as in
    /// the R package kknn. A positive value is the distance at which the weight reaches zero, or the standard deviation of
    /// the Gaussian.
    /// </value>
    public double? Bandwidth { get; set; }

    /// <summary>
    /// Gets or sets your own weighting, for <see cref="WeightingScheme.Custom"/>.
    /// </summary>
    /// <value>Null (the default) for none. It is not saved with a model; set it again after loading.</value>
    [Newtonsoft.Json.JsonIgnore]
    public INeighborWeighting? CustomWeighting { get; set; }

    /// <summary>
    /// Gets or sets how much each feature counts in the distance.
    /// </summary>
    /// <value>
    /// Null (the default) when all count alike, else one weight of zero or more per feature. As in SciPy, a weight multiplies
    /// the squared difference of the Euclidean distance, the absolute one of Manhattan, its power P of Minkowski, and the
    /// products of Cosine. For Chebyshev it multiplies the absolute difference, where SciPy only tells zero from the rest.
    /// </value>
    public double[]? FeatureWeights { get; set; }

    /// <summary>
    /// Checks that the options are usable.
    /// </summary>
    /// <exception cref="InvalidOperationException">An option is out of range.</exception>
    public void Validate() => Settings().Validate(nameof(NNeighbors));

    internal NeighborSettings Settings() => new()
    {
        Count = NNeighbors, Metric = Metric, P = P, Algorithm = Algorithm, LeafSize = LeafSize, Weights = Weights,
        Temperature = Temperature, Bandwidth = Bandwidth, Custom = CustomWeighting, FeatureWeights = FeatureWeights,
    };
}

/// <summary>
/// Distance metrics for measuring similarity between samples.
/// </summary>
public enum DistanceMetric
{
    /// <summary>
    /// Euclidean (L2) distance - straight-line distance.
    /// </summary>
    Euclidean = 0,

    /// <summary>
    /// Manhattan (L1) distance - sum of absolute differences.
    /// </summary>
    Manhattan = 1,

    /// <summary>
    /// Minkowski distance - generalized form with parameter p.
    /// </summary>
    Minkowski = 2,

    /// <summary>
    /// Chebyshev (L-infinity) distance - maximum absolute difference.
    /// </summary>
    Chebyshev = 3,

    /// <summary>
    /// Cosine distance - angle between feature vectors.
    /// </summary>
    Cosine = 4
}

/// <summary>
/// How much each neighbor counts, by its distance.
/// </summary>
/// <remarks>
/// <para>Uniform and Distance are those of scikit-learn. The others follow Hechenbichler and Schliep, "Weighted
/// k-Nearest-Neighbor Techniques and Ordinal Classification" (2004), except Softmax and Tricube. With a kernel and a bandwidth
/// that no neighbor is within, the nearest neighbor decides.</para>
/// <para><b>For Beginners:</b> Uniform is the usual choice. Distance and the others let closer neighbors count more, which
/// often helps when some of the neighbors are far away.</para>
/// </remarks>
public enum WeightingScheme
{
    /// <summary>
    /// All neighbors contribute equally.
    /// </summary>
    Uniform = 0,

    /// <summary>
    /// Closer neighbors contribute more (weight = 1/distance).
    /// </summary>
    Distance = 1,

    /// <summary>
    /// Weight exp(-distance / Temperature): it falls smoothly, and a neighbor at distance zero does not decide alone.
    /// </summary>
    Softmax = 2,

    /// <summary>
    /// The bell curve exp(-u^2 / 2). With a bandwidth u = distance / bandwidth. Without one u is the relative distance times
    /// the normal quantile at 1 - 1 / (2 (k + 1)), as in the R package kknn.
    /// </summary>
    Gaussian = 3,

    /// <summary>Weight 1 - u, where u is the distance divided by the bandwidth.</summary>
    Triangular = 4,

    /// <summary>Weight 1 - u^2.</summary>
    Epanechnikov = 5,

    /// <summary>Weight (1 - u^2)^2.</summary>
    Biweight = 6,

    /// <summary>Weight (1 - u^2)^3.</summary>
    Triweight = 7,

    /// <summary>Weight (1 - u^3)^3.</summary>
    Tricube = 8,

    /// <summary>Weight cos(u * pi / 2).</summary>
    Cosine = 9,

    /// <summary>
    /// The nearest of k neighbors counts k, the next k - 1, and so on. Equal distances share the mean of their ranks.
    /// </summary>
    Rank = 10,

    /// <summary>The weights come from <c>CustomWeighting</c>.</summary>
    Custom = 11
}

/// <summary>
/// Algorithms for finding nearest neighbors.
/// </summary>
public enum KNNAlgorithm
{
    /// <summary>
    /// Automatically choose the best algorithm.
    /// </summary>
    Auto = 0,

    /// <summary>
    /// Compute all pairwise distances (O(n*d) per query).
    /// </summary>
    BruteForce = 1,

    /// <summary>
    /// K-D tree for faster queries in low dimensions.
    /// </summary>
    KDTree = 2,

    /// <summary>
    /// Ball tree for higher-dimensional data.
    /// </summary>
    BallTree = 3
}
