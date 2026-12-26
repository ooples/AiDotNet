using AiDotNet.OnlineLearning;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for linear classifiers.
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
public class LinearClassifierOptions<T> : ClassifierOptions<T>, AiDotNet.Models.ISavedOptionsUpgrade
{
    /// <inheritdoc/>
    void AiDotNet.Models.ISavedOptionsUpgrade.UpgradeSaved(ICollection<string> savedNames)
    {
        // Files from before the schedule was an option were trained with a constant rate.
        if (!savedNames.Contains(nameof(LearningRateSchedule))) LearningRateSchedule = LearningRateSchedule.Constant;
    }

    /// <summary>
    /// Gets or sets the learning rate for gradient-based optimization.
    /// </summary>
    /// <value>
    /// A positive learning rate. Default is 0.01, and 1 for <c>PerceptronClassifier</c>, as in scikit-learn.
    /// </value>
    /// <remarks>
    /// <para>
    /// Controls how much to adjust weights on each update.
    /// - Too high: Training may oscillate or diverge
    /// - Too low: Training will be slow to converge
    /// </para>
    /// <para>
    /// <b>It has no effect on <c>SGDClassifier</c> unless you also set <see cref="LearningRateSchedule"/></b> to another value
    /// than Optimal, its default, for example to Constant. scikit-learn's eta0 behaves the same.
    /// </para>
    /// </remarks>
    public double LearningRate
    {
        get => _learningRate ?? _defaultLearningRate;
        set => _learningRate = value;
    }

    // A classifier's own default counts only while nobody has set the value.
    private double? _learningRate;
    private LearningRateSchedule? _learningRateSchedule;
    private LearningRateSchedule _defaultLearningRateSchedule = LearningRateSchedule.Constant;
    private double _defaultLearningRate = 0.01;
    private LinearPenalty? _penalty;
    private LinearPenalty _defaultPenalty = LinearPenalty.L2;
    private double? _tolerance;
    private double _defaultTolerance = 1e-3;

    /// <summary>
    /// A copy for one classifier, which gives it its own defaults. It keeps which settings the caller has set, so one
    /// options object can configure several classifiers.
    /// </summary>
    internal LinearClassifierOptions<T> Own() => (LinearClassifierOptions<T>)MemberwiseClone();

    /// <summary>Sets what the settings are while nobody has set them.</summary>
    internal void UseDefaults(double learningRate, LinearPenalty penalty, double tolerance,
        LearningRateSchedule schedule = LearningRateSchedule.Constant)
    {
        _defaultLearningRateSchedule = schedule;
        _defaultLearningRate = learningRate;
        _defaultPenalty = penalty;
        _defaultTolerance = tolerance;
    }

    /// <summary>
    /// Gets or sets how <c>SGDClassifier</c> changes its learning rate during training. The other linear classifiers don't
    /// read it.
    /// </summary>
    /// <value>
    /// Default is Optimal for <c>SGDClassifier</c>, as in scikit-learn (learning_rate="optimal").
    /// </value>
    /// <remarks>
    /// <para>
    /// Optimal is 1 / (alpha (t0 + t)) after t samples, with 1 / (alpha t0) = alpha^(-1/4) for the first one (L. Bottou,
    /// "Stochastic Gradient Descent Tricks", 2012). <b><see cref="Alpha"/> sets the rate, and <see cref="LearningRate"/> has
    /// no effect.</b> With every other schedule training starts at <see cref="LearningRate"/>.
    /// </para>
    /// <para><b>For Beginners:</b> Optimal starts with large steps and makes them smaller by itself, so there is no
    /// learning rate to choose. To choose one yourself, set this to Constant and set <see cref="LearningRate"/>.</para>
    /// </remarks>
    public LearningRateSchedule LearningRateSchedule
    {
        get => _learningRateSchedule ?? _defaultLearningRateSchedule;
        set => _learningRateSchedule = value;
    }

    /// <summary>
    /// Gets or sets the maximum number of training iterations.
    /// </summary>
    /// <value>
    /// The maximum iterations. Default is 1000.
    /// </value>
    public int MaxIterations { get; set; } = 1000;

    /// <summary>
    /// Gets or sets the convergence tolerance.
    /// </summary>
    /// <value>
    /// The tolerance for convergence check. Default is 1e-3, scikit-learn's default (tol).
    /// </value>
    /// <remarks>
    /// Training stops when the mean training objective hasn't become smaller than its best value by at least this much for
    /// five epochs in a row, as in scikit-learn.
    /// </remarks>
    public double Tolerance
    {
        get => _tolerance ?? _defaultTolerance;
        set => _tolerance = value;
    }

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
    /// Gets or sets the regularization strength (alpha).
    /// </summary>
    /// <value>
    /// A positive regularization parameter. Default is 0.0001.
    /// </value>
    /// <remarks>
    /// Higher values mean stronger regularization, which prevents overfitting
    /// but may increase bias. Set to 0 for no regularization.
    /// </remarks>
    public double Alpha { get; set; } = 0.0001;

    /// <summary>
    /// Gets or sets whether to shuffle training data at each epoch.
    /// </summary>
    /// <value>
    /// True (default) to shuffle; false to use data in original order.
    /// </value>
    public bool Shuffle { get; set; } = true;

    /// <summary>
    /// Gets or sets the penalty type for regularization.
    /// </summary>
    /// <value>
    /// The penalty type. Default is L2, and None for <c>PerceptronClassifier</c>, as in scikit-learn.
    /// </value>
    public LinearPenalty Penalty
    {
        get => _penalty ?? _defaultPenalty;
        set => _penalty = value;
    }

    /// <summary>
    /// Gets or sets the elastic-net mixing parameter, scikit-learn's <c>l1_ratio</c>: the share of
    /// <see cref="Alpha"/> given to the L1 term when <see cref="Penalty"/> is <see cref="LinearPenalty.ElasticNet"/>.
    /// </summary>
    /// <value>A value in [0, 1]. Default is 0.15, scikit-learn's default.</value>
    /// <remarks>
    /// <para>
    /// The penalized objective is alpha (l1_ratio ||w||_1 + (1 - l1_ratio) / 2 ||w||^2) + mean loss, so 0 is the pure
    /// L2 penalty and 1 the pure L1 penalty. Only the elastic net reads it.
    /// </para>
    /// <para><b>For Beginners:</b> The elastic net mixes two penalties: L1, which can switch useless features off
    /// entirely, and L2, which keeps every weight small. This sets the mix: 0.15 means 15% L1 and 85% L2.
    /// </para>
    /// </remarks>
    public double L1Ratio { get; set; } = 0.15;

    /// <summary>
    /// Gets or sets the loss function type.
    /// </summary>
    /// <value>
    /// The loss function. Default is Hinge (for SVM-style classifier).
    /// </value>
    public LinearLoss Loss { get; set; } = LinearLoss.Hinge;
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
