using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// The options that every linear classifier has.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Linear classifiers learn a linear decision boundary to separate classes.
/// They are simple, interpretable, and often very effective.
/// </para>
/// <para><b>For Beginners:</b> Linear classifiers draw a straight line (or hyperplane in
/// higher dimensions) to separate different classes of data.
///
/// Key concepts:
/// - They learn weights for each feature
/// - Prediction is: sign(weight * features + bias)
/// - Training adjusts weights to minimize errors
///
/// Linear classifiers are great when:
/// - You have many features (high-dimensional data)
/// - Data is approximately linearly separable
/// - You need fast training and prediction
/// - You want interpretable models (feature importance = weight magnitude)
/// </para>
/// </remarks>
public class LinearClassifierOptions<T> : ClassifierOptions<T>, IClassWeightOptions
{
    /// <summary>
    /// Gets or sets whether to fit an intercept term (bias).
    /// </summary>
    /// <value>
    /// True (default) to include an intercept; false to pass through origin.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The intercept (also called bias) allows the
    /// decision boundary to not pass through the origin.
    ///
    /// Almost always set to true unless you specifically know your data
    /// should be classified through the origin.
    /// </para>
    /// </remarks>
    public bool FitIntercept { get; set; } = true;

    /// <summary>
    /// Gets or sets how the classes are weighted.
    /// </summary>
    /// <value>Default is <see cref="Enums.ClassWeightMode.None"/>.</value>
    /// <remarks>
    /// A class weight counts like the same sample weight on every row of the class. <c>Balanced</c> gives a class the weight
    /// rows / (classes * rows of the class). With three or more classes scikit-learn's SGDClassifier and Perceptron apply a class
    /// weight only in the machine of that class; here it counts in every machine, as in RidgeClassifier.
    /// </remarks>
    public ClassWeightMode ClassWeightMode { get; set; } = ClassWeightMode.None;

    /// <summary>
    /// Gets or sets the weight per class label, for <see cref="Enums.ClassWeightMode.Custom"/>.
    /// </summary>
    /// <remarks>Labels that are not listed weigh 1. A listed label that is not in the training data is an error.</remarks>
    public Dictionary<double, double>? ClassWeights { get; set; }

    /// <summary>
    /// Checks that the options are usable.
    /// </summary>
    /// <exception cref="InvalidOperationException">An option is out of range, or would have no effect.</exception>
    public virtual void Validate() => TrainingWeights.ValidateOptions(this);
}

/// <summary>
/// Penalty types for linear classifiers.
/// </summary>
public enum LinearPenalty
{
    /// <summary>
    /// No regularization.
    /// </summary>
    None,

    /// <summary>
    /// L1 (Lasso) regularization - promotes sparsity.
    /// </summary>
    L1,

    /// <summary>
    /// L2 (Ridge) regularization - prevents large weights.
    /// </summary>
    L2,

    /// <summary>
    /// Elastic Net - combination of L1 and L2.
    /// </summary>
    ElasticNet
}

/// <summary>
/// Loss functions for linear classifiers.
/// </summary>
public enum LinearLoss
{
    /// <summary>
    /// Hinge loss - used for SVM-style max-margin classification.
    /// </summary>
    Hinge,

    /// <summary>
    /// Squared hinge loss - smoother version of hinge loss.
    /// </summary>
    SquaredHinge,

    /// <summary>
    /// Log loss - logistic regression style.
    /// </summary>
    Log,

    /// <summary>
    /// Modified Huber loss - robust to outliers.
    /// </summary>
    ModifiedHuber,

    /// <summary>
    /// Perceptron loss - classic perceptron algorithm.
    /// </summary>
    Perceptron
}
