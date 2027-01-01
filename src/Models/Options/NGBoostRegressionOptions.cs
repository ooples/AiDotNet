using AiDotNet.Attributes;
using AiDotNet.Scoring;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for NGBoost (Natural Gradient Boosting) regression models.
/// </summary>
/// <remarks>
/// <para>
/// NGBoost is a probabilistic gradient boosting algorithm that outputs full probability
/// distributions instead of point predictions. It uses natural gradients (gradients
/// preconditioned by the Fisher Information Matrix) for more stable optimization.
/// </para>
/// <para>
/// <b>For Beginners:</b> NGBoost is like regular gradient boosting, but instead of predicting
/// a single number, it predicts a full probability distribution. This tells you not just
/// "what the prediction is" but also "how confident the model is."
///
/// For example, instead of predicting "house price = $300,000", NGBoost might predict
/// "house price is normally distributed with mean $300,000 and standard deviation $50,000."
/// This uncertainty information is valuable for decision-making.
/// </para>
/// </remarks>
[PaperDefault(nameof(MaxDepth), 3, Source = "Duan et al. 2020 (NGBoost): default base learner max_depth=3")]
public class NGBoostRegressionOptions<T> : DecisionTreeOptions
{
    /// <summary>
    /// Initializes the options with ngboost's defaults: 500 rounds at learning rate 0.01 on the full training set
    /// (minibatch_frac = 1.0), each fitting a depth-3 regression tree (ngboost's default_tree_learner).
    /// </summary>
    public NGBoostRegressionOptions()
    {
        MaxDepth = 3;
    }

    /// <summary>
    /// Gets or sets the number of boosting iterations (trees).
    /// </summary>
    /// <value>Default is 500.</value>
    /// <remarks>
    /// <para>
    /// More iterations generally improve performance but increase training time
    /// and can lead to overfitting. Use early stopping to find the optimal number.
    /// </para>
    /// <para><b>For Beginners:</b> This is how many "experts" to add to your team.
    /// More experts usually means better predictions, but takes longer to train.
    /// Start with the default and use validation data to determine if you need more.
    /// </para>
    /// </remarks>
    public int NumberOfIterations { get; set; } = 500;

    /// <summary>
    /// Gets or sets the learning rate (shrinkage factor).
    /// </summary>
    /// <value>Default is 0.01.</value>
    /// <remarks>
    /// <para>
    /// Lower learning rates require more iterations but often achieve better
    /// generalization. NGBoost typically works well with lower learning rates
    /// than traditional gradient boosting.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how much each tree contributes.
    /// Smaller values mean each tree has less influence, making learning more gradual
    /// but more stable. The default of 0.01 is recommended for NGBoost.
    /// </para>
    /// </remarks>
    public double LearningRate { get; set; } = 0.01;

    // MaxDepth defaults to 3 (set in the constructor; ngboost's default base learner is
    // DecisionTreeRegressor(criterion="friedman_mse", max_depth=3)).
    // MinSamplesSplit inherited from DecisionTreeOptions (default=2).
    // MinSamplesLeaf inherited from DecisionTreeOptions (default=1), matching ngboost's default base learner.

    /// <summary>
    /// Gets or sets the subsampling ratio for each iteration (ngboost's minibatch_frac).
    /// </summary>
    /// <value>Default is 1.0, ngboost's default: every round uses the whole training set.</value>
    /// <remarks>
    /// <para>
    /// Values less than 1.0 enable stochastic gradient boosting where each tree
    /// is trained on a random subset of the data. This can improve generalization.
    /// </para>
    /// <para><b>For Beginners:</b> This determines what fraction of your data
    /// is used to train each tree. The default 1.0 uses all of it; 0.5 would give each
    /// tree half the data, which adds randomness and can help generalization.
    /// </para>
    /// </remarks>
    public double SubsampleRatio { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the type of distribution to fit.
    /// </summary>
    /// <value>Default is Normal.</value>
    /// <remarks>
    /// <para>
    /// Choose the distribution that best matches your target variable:
    /// - Normal: Continuous data with symmetric errors
    /// - Laplace: Continuous data with heavy-tailed or outlier-prone errors
    /// - LogNormal: Positive-only data with right skew
    /// - Exponential: Positive-only data like survival times
    /// - Poisson: Count data
    /// </para>
    /// </remarks>
    public NGBoostDistributionType DistributionType { get; set; } = NGBoostDistributionType.Normal;

    /// <summary>
    /// Gets or sets the scoring rule used for optimization.
    /// </summary>
    /// <value>
    /// A scoring rule, or <c>null</c> (the default) to use <see cref="LogScore{T}"/> — the standard
    /// choice, and what NGBoost optimizes by default in the reference implementation.
    /// </value>
    /// <remarks>
    /// <para>
    /// The scoring rule defines how a probabilistic prediction is evaluated. The library ships
    /// <see cref="LogScore{T}"/> (negative log likelihood; the usual choice) and
    /// <see cref="CRPSScore{T}"/> (continuous ranked probability score; more robust to outliers and
    /// in the same units as the target). Any other <see cref="IScoringRule{T}"/> works too.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this null and you get the standard rule. Set it only if you
    /// want a different one — e.g. <c>new CRPSScore&lt;double&gt;()</c> — or one of your own.</para>
    /// </remarks>
    public IScoringRule<T>? ScoringRule { get; set; }


    /// <summary>
    /// Gets or sets whether to use natural gradients.
    /// </summary>
    /// <value>Default is true.</value>
    /// <remarks>
    /// <para>
    /// Natural gradients precondition the gradient by the Fisher Information Matrix,
    /// which typically leads to faster convergence and more stable optimization.
    /// </para>
    /// <para><b>For Beginners:</b> Natural gradients make the learning process smarter
    /// by accounting for the geometry of the probability distribution. This usually
    /// results in faster and more stable training. Keep this enabled.
    /// </para>
    /// </remarks>
    public bool UseNaturalGradient { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to apply column subsampling.
    /// </summary>
    /// <value>Default is 1.0 (use all columns).</value>
    /// <remarks>
    /// Values less than 1.0 randomly select a subset of features for each tree,
    /// similar to Random Forest. This can prevent overfitting.
    /// </remarks>
    public double ColumnSubsampleRatio { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the number of early stopping rounds.
    /// </summary>
    /// <value>Default is null (no early stopping).</value>
    /// <remarks>
    /// If set, training stops when the validation score doesn't improve for
    /// this many consecutive rounds. Requires validation data to be provided.
    /// </remarks>
    public int? EarlyStoppingRounds { get; set; }

    /// <summary>
    /// Gets or sets whether to verbose output during training.
    /// </summary>
    /// <value>Default is false.</value>
    public bool Verbose { get; set; }

    /// <summary>
    /// Gets or sets how often to print progress (every N iterations).
    /// </summary>
    /// <value>Default is 100.</value>
    public int VerboseEval { get; set; } = 100;
}

/// <summary>
/// Types of distributions supported by NGBoost.
/// </summary>
public enum NGBoostDistributionType
{
    /// <summary>
    /// Normal (Gaussian) distribution for continuous symmetric data.
    /// </summary>
    Normal,

    /// <summary>
    /// Laplace distribution for robust regression with heavy tails.
    /// </summary>
    Laplace,

    /// <summary>
    /// Student-t distribution for heavy-tailed continuous data.
    /// </summary>
    StudentT,

    /// <summary>
    /// Log-Normal distribution for positive, right-skewed data.
    /// </summary>
    LogNormal,

    /// <summary>
    /// Exponential distribution for survival/waiting times.
    /// </summary>
    Exponential,

    /// <summary>
    /// Poisson distribution for count data.
    /// </summary>
    Poisson,

    /// <summary>
    /// Gamma distribution for positive continuous data.
    /// </summary>
    Gamma
}

