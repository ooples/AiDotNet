using Newtonsoft.Json;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Explainable Boosting Machine (EBM) classifier.
/// </summary>
/// <remarks>
/// <para>
/// EBM is an interpretable machine learning algorithm that learns additive models with
/// optional pairwise interactions. It provides accuracy comparable to black-box models
/// while remaining fully interpretable.
/// </para>
/// <para>
/// <b>For Beginners:</b> EBM learns a separate "effect" for each feature, and the final
/// prediction is just the sum of these effects. This makes it easy to understand
/// exactly how each feature influences the prediction.
///
/// Key options:
/// - MaxBins: How finely to discretize continuous features (more bins = more detailed patterns)
/// - OuterBags: Number of models boosted on different train/validation splits and averaged
/// - MaxInteractions: Number of feature pairs to consider for interactions
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ExplainableBoostingClassifierOptions<T> : ClassifierOptions<T>, IConfigurationCopyCompletion
{
    /// <summary>
    /// Gets or sets the maximum number of bins for continuous features.
    /// </summary>
    /// <value>Default is 1024, InterpretML's default.</value>
    /// <remarks>
    /// <para>
    /// Bins are quantiles of the feature's distinct values, cut halfway between neighbouring values. More bins
    /// capture more detailed patterns; the boosting itself regularizes with two-leaf trees and early stopping.
    /// </para>
    /// </remarks>
    public int MaxBins { get; set; } = 1024;

    /// <summary>
    /// Gets or sets the number of outer bags: models each boosted on its own random train/validation split
    /// (early-stopped on the validation part) and averaged.
    /// </summary>
    /// <value>Default is 14, InterpretML's default.</value>
    public int OuterBags { get; set; } = 14;

    /// <summary>
    /// Gets or sets the number of inner bags: bootstrap resamples of an outer bag's training rows, each fitting
    /// every term update, whose updates are averaged. 0 fits each update on the outer bag's training rows.
    /// </summary>
    /// <value>Default is 0, InterpretML's default.</value>
    public int InnerBags { get; set; } = 0;

    /// <summary>
    /// Gets or sets the learning rate for boosting updates.
    /// </summary>
    /// <value>Default is 0.015, InterpretML's classifier default.</value>
    public double LearningRate { get; set; } = 0.015;

    /// <summary>
    /// Gets or sets the L2 regularization strength added to each leaf's hessian sum.
    /// </summary>
    /// <value>Default is 0, InterpretML's reg_lambda default.</value>
    /// <remarks>
    /// Higher values add more regularization to prevent overfitting.
    /// </remarks>
    public double L2Regularization { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets the L1 regularization strength: how far each leaf's gradient sum shrinks towards 0 before the leaf
    /// value and the gain of a cut are computed. A leaf whose sum is smaller than this adds nothing.
    /// </summary>
    /// <value>Default is 0, InterpretML's reg_alpha default. Negative values and NaN are refused at training.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Raise L1 to suppress small corrections entirely. L2 instead reduces the size of
    /// corrections gradually.</para>
    /// </remarks>
    public double L1Regularization { get; set; }

    /// <summary>
    /// Gets or sets how strongly each bin of a fitted curve is averaged with its two neighbours after training.
    /// </summary>
    /// <value>Default is 0 (no averaging). Negative values and NaN are refused at training.</value>
    /// <remarks>
    /// <para>
    /// Each bin becomes <c>(own + s * left + s * right) / (1 + 2 s)</c>. This is not a penalty and InterpretML has no such
    /// option; it applies to the single-feature curves, not to the interactions.
    /// </para>
    /// <para><b>For Beginners:</b> Raise it when the curves look jagged and you want them easier to read. Too much of it
    /// flattens real steps in the data and costs accuracy.</para>
    /// </remarks>
    public double ShapeSmoothing { get; set; }

    /// <summary>
    /// Gets or sets the share of each outer bag's rows held out (stratified by class) to early-stop on.
    /// </summary>
    /// <value>Default is 0.15, InterpretML's default. 0 disables the validation split and early stopping.</value>
    public double ValidationSize { get; set; } = 0.15;

    /// <summary>
    /// Gets or sets the number of initial cyclic rounds whose trees split at random cuts.
    /// </summary>
    /// <value>Default is 75, InterpretML's default.</value>
    /// <remarks>Random cuts smooth the shape functions before the gain-driven rounds start.</remarks>
    public int SmoothingRounds { get; set; } = 75;

    /// <summary>
    /// Gets or sets how many rounds cut the feature pairs at random places before the cuts are searched for.
    /// </summary>
    /// <value>Default is 75, InterpretML's interaction_smoothing_rounds for classification; 0 turns them off.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These first rounds use random cuts to smooth the effect of two features together.
    /// Set this to zero to search for the best cuts from the first round.</para>
    /// </remarks>
    public int InteractionSmoothingRounds { get; set; } = 75;

    /// <summary>
    /// Gets or sets the greedy ratio: after each cyclic pass that measures every term's gain, this many rounds'
    /// worth of steps (ratio times the number of features) boost the term with the largest gain.
    /// </summary>
    /// <value>Default is 10, InterpretML's default. 0 boosts cyclically only.</value>
    public double GreedyRatio { get; set; } = 10.0;

    /// <summary>
    /// Gets or sets which share of the cyclic rounds changes the model, from 0 to 1.
    /// </summary>
    /// <value>Default is 0, InterpretML's cyclic_progress: a cyclic round only measures the gains that the greedy rounds
    /// then follow. With <see cref="GreedyRatio"/> 0 every cyclic round changes the model.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When greedy rounds are enabled, raise this toward one to update each feature in
    /// turn more often. At zero, those passes only rank the features for the next greedy updates.</para>
    /// </remarks>
    public double CyclicProgress { get; set; }

    /// <summary>
    /// Gets or sets the most leaves of the tree that one step fits to a feature.
    /// </summary>
    /// <value>Default is 2 (one cut), InterpretML's max_leaves for classification. At least 2.</value>
    /// <remarks>
    /// The random cuts of the smoothing rounds make this many slices of each feature, in pairs too. A searched step on a pair
    /// always has three leaves, as in InterpretML.
    /// <para><b>For Beginners:</b> Two leaves split a feature into two groups. More leaves let a single update
    /// describe finer changes, which can also fit noise when the training set is small.</para>
    /// </remarks>
    public int MaxLeaves { get; set; } = 2;

    /// <summary>
    /// Gets or sets the most boosting rounds (a round is one step per feature).
    /// </summary>
    /// <value>Default is 50000, InterpretML's default.</value>
    public int MaxRounds { get; set; } = 50000;

    /// <summary>
    /// Gets or sets the fewest training rows each side of a gain-chosen cut must hold.
    /// </summary>
    /// <value>Default is 4, InterpretML's default.</value>
    public int MinSamplesLeaf { get; set; } = 4;

    /// <summary>
    /// Gets or sets the smallest hessian sum each side of a gain-chosen cut must hold.
    /// </summary>
    /// <value>Default is 1e-4, InterpretML's default.</value>
    public double MinHessian { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the relative tolerance of early stopping.
    /// </summary>
    /// <value>Default is 1e-5, InterpretML's default.</value>
    public double EarlyStoppingTolerance { get; set; } = 1e-5;

    /// <summary>
    /// Gets or sets a fixed limit on the number of feature pairs to fit.
    /// </summary>
    /// <value>
    /// Until set, this returns <see cref="int.MaxValue"/> and the model derives its count from
    /// <see cref="InteractionsPerFeature"/>. Setting zero fits no pairs. Explicitly setting
    /// <see cref="int.MaxValue"/> allows every candidate pair.
    /// </value>
    /// <remarks>
    /// Every outer bag ranks the pairs on its own training rows, the ranks are averaged over the bags, and this many pairs
    /// of best mean rank are fitted in every bag. Fewer pairs make the model easier to read.
    /// </remarks>
    [JsonIgnore]
    public int MaxInteractions
    {
        get => ConfiguredMaxInteractions ?? int.MaxValue;
        set => ConfiguredMaxInteractions = value;
    }

    // Preserve the integer property used by existing callers and files. Omit an
    // automatic setting so saving it cannot turn it into a fixed count on load.
    [JsonProperty(nameof(MaxInteractions), NullValueHandling = NullValueHandling.Ignore)]
    internal int? ConfiguredMaxInteractions { get; set; }

    // Copying the public getter alone would make the automatic count explicit.
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
        => ConfiguredMaxInteractions = ((ExplainableBoostingClassifierOptions<T>)source).ConfiguredMaxInteractions;

    /// <summary>
    /// Gets or sets how many pairs are fitted per feature when <see cref="MaxInteractions"/> is unset, rounded up over all
    /// features.
    /// </summary>
    /// <value>Default is 3, InterpretML's interactions='3x' for classification.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With ten features, a value of 0.5 requests five pairs in total. An explicit
    /// <see cref="MaxInteractions"/> takes precedence. Each additional pair costs time and memory.</para>
    /// </remarks>
    public double InteractionsPerFeature { get; set; } = 3.0;

    /// <summary>
    /// Gets or sets how many features, counted from the first, can take part in a pair.
    /// </summary>
    /// <value>Default is every feature, as in InterpretML.</value>
    /// <remarks>
    /// A limit saves time with many features, but only makes sense when the most important ones come first.
    /// </remarks>
    public int MaxInteractionFeatures { get; set; } = int.MaxValue;

    /// <summary>
    /// Gets or sets the most bins per feature in a pair's grid.
    /// </summary>
    /// <value>Default is 64, InterpretML's max_interaction_bins. At least 2.</value>
    /// <remarks>
    /// A pair is fitted on a coarser grid than the single features, because its rows spread over many more cells.
    /// </remarks>
    public int MaxInteractionBins { get; set; } = 64;

    /// <summary>
    /// Gets or sets early stopping rounds: boosting stops once the best validation loss of the last this-many
    /// rounds is no better than the best before them, and the best model seen is kept.
    /// </summary>
    /// <value>Default is 100, InterpretML's default. Null or 0 disables early stopping.</value>
    public int? EarlyStoppingRounds { get; set; } = 100;

    /// <summary>
    /// Gets or sets whether to print verbose output.
    /// </summary>
    public bool Verbose { get; set; }

    /// <summary>
    /// Gets or sets how often to print progress.
    /// </summary>
    public int VerboseEval { get; set; } = 10;
}
