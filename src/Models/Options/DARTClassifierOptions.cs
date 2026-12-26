using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for DART (Dropouts meet Multiple Additive Regression Trees) classifier.
/// </summary>
/// <remarks>
/// <para>
/// DART applies dropout regularization to gradient boosting classification. During each iteration,
/// a random subset of existing trees is dropped, helping prevent overfitting.
/// </para>
/// <para>
/// <b>For Beginners:</b> DART is gradient boosting with dropout - it randomly "forgets" some trees
/// during training to prevent overfitting. This is similar to dropout in neural networks.
///
/// Key options:
/// - DropoutRate: Fraction of trees to drop each iteration (higher = more regularization)
/// - DropoutType: How to select which trees to drop
/// - NormalizationType: How to scale predictions after dropout
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class DARTClassifierOptions<T> : ClassifierOptions<T>, AiDotNet.Models.ISavedOptionsUpgrade
{
    /// <inheritdoc/>
    void AiDotNet.Models.ISavedOptionsUpgrade.UpgradeSaved(ICollection<string> savedNames)
    {
        // Files from before the option existed were trained without it.
        if (!savedNames.Contains(nameof(OneDrop))) OneDrop = false;
    }

    /// <summary>
    /// Gets or sets the number of boosting iterations.
    /// </summary>
    /// <value>Default is 100.</value>
    public int NumberOfIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets the learning rate (shrinkage factor).
    /// </summary>
    /// <value>Default is 1: the DART paper uses no shrinkage, dropout takes its place. LightGBM's default is 0.1.</value>
    [PaperDefault(1.0, Source = "Rashmi and Gilad-Bachrach 2015, Algorithm 1 and Table 2: shrinkage 1")]
    public double LearningRate { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the dropout rate - fraction of trees to drop each iteration.
    /// </summary>
    /// <value>Default is 0.1 (10% of trees dropped), LightGBM's drop_rate; the DART paper tunes it per task.</value>
    /// <remarks>
    /// <para>
    /// Higher dropout rates provide more regularization but slower learning.
    /// Typical values range from 0.05 to 0.5.
    /// </para>
    /// <para><b>For Beginners:</b> This is how many trees to "forget" each round.
    /// A rate of 0.1 means 10% of trees are ignored when training a new tree.
    /// Higher values help prevent overfitting but may need more iterations.
    /// </para>
    /// </remarks>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the type of dropout selection.
    /// </summary>
    /// <value>Default is Binomial: the DART paper drops every tree with the same probability, independently of the others.</value>
    [PaperDefault(DARTDropoutType.Binomial, Source = "Rashmi and Gilad-Bachrach 2015, Algorithm 1")]
    public DARTDropoutType DropoutType { get; set; } = DARTDropoutType.Binomial;

    /// <summary>
    /// Gets or sets whether a round that drops trees drops at least one.
    /// </summary>
    /// <value>Default is true.</value>
    /// <remarks>
    /// <para>
    /// When the draws select no tree, a random one is dropped (XGBoost's one_drop). A round that skips dropout
    /// (<see cref="SkipDropRate"/>) still drops none, and a <see cref="DropoutRate"/> of 0 turns dropout off. Set it to
    /// false for LightGBM's behaviour.
    /// </para>
    /// <para><b>For Beginners:</b> Each round forgets some earlier trees at random. With few trees and a low rate, chance
    /// often picks none, and the round is then ordinary boosting. This setting makes sure at least one tree is
    /// forgotten.</para>
    /// </remarks>
    [PaperDefault(true, Source = "Rashmi and Gilad-Bachrach 2015, Algorithm 1: if no tree was selected, a random one is dropped")]
    public bool OneDrop { get; set; } = true;

    /// <summary>
    /// Gets or sets the normalization type after dropout.
    /// </summary>
    /// <value>Default is Tree.</value>
    public DARTNormalizationType NormalizationType { get; set; } = DARTNormalizationType.Tree;

    /// <summary>
    /// Gets or sets the maximum depth of trees.
    /// </summary>
    /// <value>Default is 3.</value>
    public int MaxDepth { get; set; } = 3;

    /// <summary>
    /// Gets or sets the minimum number of samples required to split.
    /// </summary>
    /// <value>Default is 2.</value>
    public int MinSamplesSplit { get; set; } = 2;

    /// <summary>
    /// Gets or sets the minimum number of samples at a leaf node.
    /// </summary>
    /// <value>Default is 1.</value>
    /// <remarks>
    /// As in LightGBM (min_data_in_leaf), a candidate child's row count is estimated from its share of the node's
    /// hessian.
    /// </remarks>
    public int MinSamplesLeaf { get; set; } = 1;

    /// <summary>
    /// Gets or sets the minimum sum of hessians in a leaf (LightGBM's min_sum_hessian_in_leaf).
    /// </summary>
    /// <value>Default is 1e-3, LightGBM's default.</value>
    public double MinSumHessianInLeaf { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets the most histogram bins a feature is bucketed into (LightGBM's max_bin).
    /// </summary>
    /// <value>Default is 255, LightGBM's default.</value>
    /// <remarks>
    /// The trees split only at bin boundaries, found once from the training data as LightGBM finds them.
    /// </remarks>
    public int MaxBins { get; set; } = 255;

    /// <summary>
    /// Gets or sets the fewest training rows a histogram bin holds (LightGBM's min_data_in_bin).
    /// </summary>
    /// <value>Default is 3, LightGBM's default.</value>
    public int MinSamplesPerBin { get; set; } = 3;

    /// <summary>
    /// Gets or sets the fraction of features to consider for splits.
    /// </summary>
    /// <value>Default is 1.0 (use all features).</value>
    /// <remarks>
    /// Value should be between 0 and 1. Set to 1.0 to use all features. Below 1, every tree draws its own subset
    /// of features (LightGBM's feature_fraction).
    /// </remarks>
    public double MaxFeatures { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the split criterion for the base trees.
    /// </summary>
    /// <value>Default is VarianceReduction.</value>
    /// <remarks>
    /// Not used: DART grows second-order (Newton) trees, whose split gain is G_L^2/H_L + G_R^2/H_R, as LightGBM's
    /// DART booster does.
    /// </remarks>
    public SplitCriterion SplitCriterion { get; set; } = SplitCriterion.VarianceReduction;

    /// <summary>
    /// Gets or sets the probability that a boosting round skips dropout altogether (LightGBM's skip_drop).
    /// </summary>
    /// <value>Default is 0: the DART paper drops trees in every round. LightGBM's default is 0.5.</value>
    public double SkipDropRate { get; set; }

    /// <summary>
    /// Gets or sets the most rounds dropped in one boosting round (LightGBM's max_drop); 0 or less means no limit.
    /// </summary>
    /// <value>Default is 0 (no limit); LightGBM's default is 50.</value>
    /// <remarks>
    /// For Binomial and Weighted dropout it also caps the drop probability, as LightGBM does.
    /// </remarks>
    public int MaxDrop { get; set; }

    /// <summary>
    /// Gets or sets early stopping rounds.
    /// </summary>
    /// <value>Default is null (no early stopping).</value>
    public int? EarlyStoppingRounds { get; set; }

    /// <summary>
    /// Gets or sets whether to print verbose output.
    /// </summary>
    public bool Verbose { get; set; }

    /// <summary>
    /// Gets or sets how often to print progress.
    /// </summary>
    public int VerboseEval { get; set; } = 10;
}

/// <summary>
/// Types of dropout selection for DART.
/// </summary>
public enum DARTDropoutType
{
    /// <summary>
    /// Uniform dropout - always drop a fixed fraction of trees.
    /// </summary>
    Uniform,

    /// <summary>
    /// Binomial dropout - each tree has independent probability of being dropped.
    /// </summary>
    /// <remarks>LightGBM's uniform_drop=true and XGBoost's sample_type='uniform'.</remarks>
    Binomial,

    /// <summary>
    /// Weighted dropout - each tree is dropped independently with probability DropoutRate times its weight over the
    /// mean tree weight.
    /// </summary>
    /// <remarks>LightGBM's default (uniform_drop=false) and XGBoost's sample_type='weighted'.</remarks>
    Weighted
}

/// <summary>
/// Types of normalization after dropout in DART.
/// </summary>
public enum DARTNormalizationType
{
    /// <summary>
    /// With k rounds dropped, the new round gets weight learningRate / (k + learningRate) and every dropped round
    /// keeps k / (k + learningRate) of its weight (XGBoost's normalize_type = "tree").
    /// </summary>
    Tree,

    /// <summary>
    /// The new round gets weight learningRate / (1 + learningRate) and every dropped round keeps
    /// 1 / (1 + learningRate) of its weight, whatever the number dropped (XGBoost's normalize_type = "forest").
    /// </summary>
    Forest
}
