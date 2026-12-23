using AiDotNet.Attributes;
using AiDotNet.Classification.Neighbors;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the K-Nearest Neighbors algorithm, which makes predictions based on the
/// values of the K closest data points in the training set.
/// </summary>
/// <remarks>
/// <para>
/// K-Nearest Neighbors (KNN) is a simple but powerful non-parametric algorithm that can be used for both
/// classification and regression. For regression, it predicts the value of a new data point by averaging
/// the values of its K nearest neighbors in the training data. The algorithm doesn't build an explicit
/// model during training - instead, it stores the training data and performs calculations at prediction time,
/// making it an example of "lazy learning."
/// </para>
/// <para><b>For Beginners:</b> K-Nearest Neighbors (KNN) is one of the simplest machine learning algorithms
/// to understand. It works on a very intuitive principle: things that are similar tend to have similar
/// outcomes.
/// 
/// Imagine you want to predict the price of a house. With KNN, you would:
/// 1. Find the K houses in your training data that are most similar to the house you're trying to price
///    (based on features like size, location, number of bedrooms, etc.)
/// 2. Take the average price of those K houses as your prediction
/// 
/// The "K" in KNN is simply how many neighbors you consider when making your prediction. If K=5, you look
/// at the 5 most similar houses.
/// 
/// KNN is different from many other algorithms because it doesn't build a complex model during training.
/// Instead, it simply remembers all the training examples and uses them directly when making predictions.
/// This makes it easy to understand but can make it slower for predictions on large datasets.
/// 
/// The settings this class inherits from NonLinearRegressionOptions belong to kernel models and have no effect here.</para>
/// </remarks>
public class KNearestNeighborsOptions : NonLinearRegressionOptions
{
    /// <summary>
    /// Gets or sets the number of nearest neighbors to consider when making predictions.
    /// </summary>
    /// <value>The number of neighbors, defaulting to 5.</value>
    /// <remarks>
    /// <para>
    /// This parameter defines how many of the closest training examples are used to generate a prediction.
    /// A smaller K value makes the model more sensitive to local patterns but may lead to overfitting and
    /// sensitivity to noise. A larger K value produces smoother predictions but may miss important local
    /// patterns in the data.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how many "neighbors" (similar data points) the
    /// algorithm considers when making a prediction. With the default value of 5, the algorithm will find
    /// the 5 most similar examples in your training data and average their values to make its prediction.
    /// 
    /// Choosing the right value for K involves a trade-off:
    /// 
    /// - Smaller K values (like 1 or 3): The model becomes more detailed and can capture very specific
    ///   patterns in your data. However, it also becomes more sensitive to noise or unusual data points.
    ///   Think of it like asking just a few neighbors about local restaurants - you might get very specific
    ///   recommendations, but if one neighbor has unusual tastes, it could skew your results.
    /// 
    /// - Larger K values (like 10 or 20): The model makes smoother, more generalized predictions that are
    ///   less affected by individual outliers. However, it might miss important local patterns. This is like
    ///   asking many neighbors about restaurants - you'll get a more general consensus, but might miss some
    ///   hidden gems that only a few people know about.
    /// 
    /// The default value of 5 is a good starting point for many problems. You might want to try different
    /// values and see which gives the best performance for your specific dataset. As a rule of thumb, an
    /// odd number for K can be helpful when doing classification (to avoid ties in voting), but for
    /// regression tasks like predicting continuous values, both even and odd values work fine.</para>
    /// </remarks>
    public int K { get; set; } = 5;

    /// <summary>
    /// Gets or sets how the K neighbors' target values are combined into a prediction.
    /// </summary>
    /// <value>
    /// <see cref="WeightingScheme.Uniform"/> (default): the plain average of the K neighbors' targets.
    /// <see cref="WeightingScheme.Distance"/>: a weighted average with weight 1/distance; if any neighbors are
    /// at zero distance, only those are averaged. Both match scikit-learn's <c>KNeighborsRegressor</c>
    /// <c>weights="uniform"</c> and <c>weights="distance"</c>.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With Uniform every one of the K neighbors counts the same. With Distance,
    /// neighbors that are closer to the new point count more than ones further away.</para>
    /// </remarks>
    public WeightingScheme Weights { get; set; } = WeightingScheme.Uniform;

    /// <summary>
    /// Gets or sets how the distance between two rows is measured.
    /// </summary>
    /// <value>Default is <see cref="DistanceMetric.Euclidean"/>.</value>
    public DistanceMetric Metric { get; set; } = DistanceMetric.Euclidean;

    /// <summary>
    /// Gets or sets the power of the <see cref="DistanceMetric.Minkowski"/> distance.
    /// </summary>
    /// <value>Default is 2, which equals the Euclidean distance; 1 equals Manhattan.</value>
    public double P { get; set; } = 2.0;

    /// <summary>
    /// Gets or sets how the neighbors are searched for.
    /// </summary>
    /// <value>
    /// <see cref="KNNAlgorithm.Auto"/> (default) uses a k-d tree up to 15 features when fewer than half of the rows are
    /// neighbors, else brute force. The choice changes only the speed.
    /// </value>
    [OptionBehaviourExempt("Chooses how the neighbors are searched for; every algorithm returns the same neighbors, so predictions cannot show it.")]
    public KNNAlgorithm Algorithm { get; set; } = KNNAlgorithm.Auto;

    /// <summary>
    /// Gets or sets the most rows in a leaf of the search tree.
    /// </summary>
    /// <value>Default is 30. It changes only the speed.</value>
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
    public void Validate() => Settings().Validate(nameof(K));

    internal NeighborSettings Settings() => new()
    {
        Count = K, Metric = Metric, P = P, Algorithm = Algorithm, LeafSize = LeafSize, Weights = Weights,
        Temperature = Temperature, Bandwidth = Bandwidth, Custom = CustomWeighting, FeatureWeights = FeatureWeights,
    };
}
