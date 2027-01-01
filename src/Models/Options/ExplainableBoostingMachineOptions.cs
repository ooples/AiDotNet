using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Explainable Boosting Machine (EBM) models.
/// </summary>
/// <remarks>
/// <para>
/// EBM is a glass-box machine learning model that maintains high accuracy while being
/// fully interpretable. It's based on Generalized Additive Models (GAMs) with boosting,
/// allowing you to see exactly how each feature contributes to predictions.
/// </para>
/// <para>
/// <b>For Beginners:</b> EBM is one of the few machine learning models that gives you
/// both high accuracy AND full explainability. Unlike "black box" models where you can't
/// see why they made a prediction, EBM shows you exactly how each feature affects the
/// outcome through interpretable graphs called "shape functions."
///
/// For example, if you're predicting house prices, EBM will show you:
/// - How square footage affects price (e.g., "each 100 sqft adds $10,000")
/// - How age affects price (e.g., "older houses are worth less")
/// - How these factors combine
///
/// This transparency is crucial for healthcare, finance, and other domains where
/// you need to explain and justify predictions.
/// </para>
/// </remarks>
[PaperDefault(nameof(MinSamplesLeaf), 4, Source = "InterpretML EBM default (min_samples_leaf=4)")]
public class ExplainableBoostingMachineOptions : DecisionTreeOptions
{
    /// <summary>
    /// Creates options with InterpretML's ExplainableBoostingRegressor defaults. The inherited
    /// <see cref="DecisionTreeOptions.MinSamplesLeaf"/> starts at 4 here (min_samples_leaf=4). It holds for every cut that
    /// is searched for, not for the random cuts of the smoothing rounds.
    /// </summary>
    public ExplainableBoostingMachineOptions()
    {
        MinSamplesLeaf = 4;
    }

    /// <summary>
    /// Gets or sets the number of outer boosting iterations.
    /// </summary>
    /// <value>Default is 50000, InterpretML's max_rounds. Early stopping normally ends the training long before.</value>
    /// <remarks>
    /// More iterations generally improve accuracy but increase training time.
    /// EBM typically needs more iterations than traditional gradient boosting
    /// because it trains features one at a time.
    /// </remarks>
    public int NumberOfOuterIterations { get; set; } = 50000;

    /// <summary>
    /// Gets or sets the number of inner boosting iterations per feature.
    /// </summary>
    /// <value>Default is 1.</value>
    /// <remarks>
    /// This controls how much each feature is updated during each outer iteration.
    /// Higher values can speed up training but may reduce interpretability.
    /// </remarks>
    public int NumberOfInnerIterations { get; set; } = 1;

    /// <summary>
    /// Gets or sets the learning rate.
    /// </summary>
    /// <value>Default is 0.04, InterpretML's ExplainableBoostingRegressor default (learning_rate=0.04).</value>
    /// <remarks>
    /// Lower learning rates typically produce better generalization but require
    /// more iterations. EBM works best with small learning rates.
    /// </remarks>
    public double LearningRate { get; set; } = 0.04;

    /// <summary>
    /// Gets or sets the maximum number of bins for continuous features.
    /// </summary>
    /// <value>Default is 1024, as in InterpretML.</value>
    /// <remarks>
    /// <para>
    /// Continuous features are binned to speed up training and create interpretable
    /// step functions. More bins allow finer-grained shape functions but increase
    /// memory usage and computation time.
    /// </para>
    /// <para><b>For Beginners:</b> Instead of treating a feature like "age" as having
    /// infinite possible values, EBM groups similar values into "bins" (like 0-10,
    /// 10-20, etc.). More bins means more precise shapes but takes longer to train.
    /// </para>
    /// </remarks>
    public int MaxBins { get; set; } = 1024;

    /// <summary>
    /// Gets or sets how many rounds cut the features at random places before the cuts are searched for.
    /// </summary>
    /// <value>Default is 500, InterpretML's smoothing_rounds for regression; 0 turns them off.</value>
    /// <remarks>
    /// <para>
    /// The average of many small steps with random cuts is a smooth curve, which generalizes better than the few best cuts
    /// repeated over and over. Early stopping only starts to count after these rounds.
    /// </para>
    /// <para><b>For Beginners:</b> These first rounds sketch the broad outline of every curve. The rounds after them add
    /// the sharp details that the data support.</para>
    /// </remarks>
    public int SmoothingRounds { get; set; } = 500;

    /// <summary>
    /// Gets or sets how many rounds cut the feature pairs at random places before the cuts are searched for.
    /// </summary>
    /// <value>Default is 100, InterpretML's interaction_smoothing_rounds for regression; 0 turns them off.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These rounds sketch the rough shape of the effect that two features have together. The
    /// rounds after them add the details that the data support.</para>
    /// </remarks>
    public int InteractionSmoothingRounds { get; set; } = 100;

    /// <summary>
    /// Gets or sets how many greedy rounds follow each cyclic round once the smoothing rounds are over.
    /// </summary>
    /// <value>Default is 10, InterpretML's greedy_ratio; 0 boosts in cyclic rounds only.</value>
    /// <remarks>
    /// <para>
    /// A greedy round takes as many steps as there are features (or pairs), each on the one with the largest expected gain.
    /// </para>
    /// <para><b>For Beginners:</b> Instead of working on every feature equally often, the model spends most of its time on
    /// the features where there is still something to learn.</para>
    /// </remarks>
    public double GreedyRatio { get; set; } = 10.0;

    /// <summary>
    /// Gets or sets which share of the cyclic rounds changes the model, from 0 to 1.
    /// </summary>
    /// <value>Default is 0, InterpretML's cyclic_progress: a cyclic round only measures the gains that the greedy rounds
    /// then follow. With <see cref="GreedyRatio"/> 0 every cyclic round changes the model.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A cyclic round tries every feature once. At 0 it only finds out which features help most,
    /// and the greedy rounds after it do the learning. Raise it to let these rounds learn as well, so that every feature gets
    /// its turn.</para>
    /// </remarks>
    public double CyclicProgress { get; set; }

    /// <summary>
    /// Gets or sets the most leaves of the tree that one step fits to a feature.
    /// </summary>
    /// <value>Default is 2 (one cut), InterpretML's max_leaves for regression. At least 2.</value>
    /// <remarks>
    /// <para>
    /// The random cuts of the smoothing rounds make this many slices of each feature, in pairs too. A searched step on a pair
    /// always has three leaves, as in InterpretML.
    /// </para>
    /// <para><b>For Beginners:</b> One step sorts the values of a feature into this many groups and moves the curve up or down
    /// for each group. More groups follow the data faster, but also its noise.</para>
    /// </remarks>
    public int MaxLeaves { get; set; } = 2;

    /// <summary>
    /// Gets or sets how many feature pairs are fitted, or null to derive it from <see cref="InteractionsPerFeature"/>.
    /// </summary>
    /// <value>Default is null.</value>
    /// <remarks>
    /// <para>
    /// Every outer bag ranks the pairs on its own training rows, the ranks are averaged over the bags, and this many pairs
    /// of best mean rank are fitted in every bag. Fewer pairs make the model easier to read.
    /// </para>
    /// <para><b>For Beginners:</b> Sometimes two features together have an effect that neither has alone. For example,
    /// "hot weather" and "ice cream store nearby" together boost ice cream sales more than you'd expect from each alone.
    /// Interactions capture this.</para>
    /// </remarks>
    public int? MaxInteractions { get; set; }

    /// <summary>
    /// Gets or sets how many pairs are fitted per feature when <see cref="MaxInteractions"/> is null, rounded up over all
    /// features.
    /// </summary>
    /// <value>Default is 5, InterpretML's interactions='5x' for regression.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With 10 features and a value of 5, the model looks for 50 pairs of features that work
    /// together. Lower it for a model that is faster to train and easier to read.</para>
    /// </remarks>
    public double InteractionsPerFeature { get; set; } = 5.0;

    /// <summary>
    /// Gets or sets the most bins per feature in a pair's grid.
    /// </summary>
    /// <value>Default is 64, InterpretML's max_interaction_bins. At least 2.</value>
    /// <remarks>
    /// <para>A pair is fitted on a coarser grid than the single features, because its rows spread over many more cells.</para>
    /// <para><b>Changed meaning:</b> up to version 0.236.1 this setting was the number of pairs to fit. That is now
    /// <see cref="MaxInteractions"/>.</para>
    /// </remarks>
    public int MaxInteractionBins { get; set; } = 64;

    /// <summary>
    /// Gets or sets whether to automatically detect and include pairwise interactions.
    /// </summary>
    /// <value>Default is true.</value>
    /// <remarks>
    /// When enabled, EBM will automatically detect important feature interactions
    /// using FAST algorithm. Disable for a pure additive model.
    /// </remarks>
    public bool DetectInteractions { get; set; } = true;

    /// <summary>
    /// Gets or sets how many rows a bin should hold on average at least.
    /// </summary>
    /// <value>Default is 1, as in InterpretML.</value>
    /// <remarks>
    /// This limits the number of bins to the number of rows divided by this value. Higher values give coarser curves. How
    /// many rows a leaf needs is a separate setting, <see cref="DecisionTreeOptions.MinSamplesLeaf"/>.
    /// </remarks>
    public int MinSamplesPerBin { get; set; } = 1;

    /// <summary>
    /// Gets or sets the subsampling ratio for each iteration.
    /// </summary>
    /// <value>Default is 1.0: every training row in every round, as InterpretML's ExplainableBoostingRegressor does with
    /// its default inner_bags=0.</value>
    /// <remarks>
    /// Using less than 100% of data per iteration helps prevent overfitting
    /// and speeds up training.
    /// </remarks>
    public double SubsampleRatio { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets whether to use cyclic training order.
    /// </summary>
    /// <value>Default is true.</value>
    /// <remarks>
    /// When true, a cyclic round visits the features in their fixed order. When false, their order is drawn anew for every
    /// cyclic round. With greedy rounds (<see cref="GreedyRatio"/> above 0) it is always drawn anew, as in InterpretML.
    /// </remarks>
    public bool CyclicTraining { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of early stopping rounds.
    /// </summary>
    /// <value>Default is 100, InterpretML's ExplainableBoostingRegressor default (early_stopping_rounds=100); null or 0
    /// turns early stopping off and trains on every row.</value>
    /// <remarks>
    /// <para>
    /// Boosting stops once this many rounds bring no improvement of the held-out mean squared error, and the best
    /// model is kept. Without it the shape functions keep fitting the training rows for all
    /// <see cref="NumberOfOuterIterations"/> rounds.
    /// </para>
    /// <para><b>For Beginners:</b> The model sets aside a share of the rows (<see cref="ValidationFraction"/>) and
    /// checks after every round whether its error on those unseen rows went down. This setting is how many rounds in a
    /// row may pass without improvement before training stops; the best model seen so far is kept. That stops the model
    /// from memorizing the training rows. Set it to null or 0 to train for every round on all the rows.
    /// </para>
    /// </remarks>
    public int? EarlyStoppingRounds { get; set; } = 100;

    /// <summary>
    /// Gets or sets by which share of itself the held-out error must fall within <see cref="EarlyStoppingRounds"/> rounds
    /// for the boosting to go on.
    /// </summary>
    /// <value>Default is 1e-5, InterpretML's early_stopping_tolerance.</value>
    /// <remarks>
    /// <para>
    /// A negative value keeps boosting a little beyond the lowest error. The step with the lowest held-out error is still
    /// the one that is kept.
    /// </para>
    /// <para><b>For Beginners:</b> Training stops when it no longer gets better. This says how small an improvement still
    /// counts as better: raise it to stop sooner.</para>
    /// </remarks>
    public double EarlyStoppingTolerance { get; set; } = 1e-5;

    /// <summary>
    /// Gets or sets the number of outer bags: independent boosting runs, each with its own random validation split,
    /// whose shape functions, interaction terms and intercepts are averaged.
    /// </summary>
    /// <value>Default is 14, InterpretML's ExplainableBoostingRegressor default (outer_bags=14).</value>
    /// <remarks>
    /// <para>
    /// Averaging the bags smooths the shape functions and lowers the variance of the fit. Values below 1 are treated
    /// as 1. Training time grows linearly with the number of bags. When nothing random separates the bags (early
    /// stopping, smoothing rounds and greedy rounds off, <see cref="CyclicTraining"/> on and <see cref="SubsampleRatio"/> 1), they would all be the same fit,
    /// so one is trained.
    /// </para>
    /// <para><b>For Beginners:</b> This is how many separate models are trained and averaged. Each one holds out a
    /// different random share of the rows to decide when to stop, so the average depends less on which rows any single
    /// split happened to hold out. More bags take proportionally longer to train.
    /// </para>
    /// </remarks>
    public int OuterBags { get; set; } = 14;

    /// <summary>
    /// Gets or sets the fraction of data to use for validation during early stopping.
    /// </summary>
    /// <value>Default is 0.15, InterpretML's validation_size. Each outer bag draws its own validation rows.</value>
    public double ValidationFraction { get; set; } = 0.15;

    /// <summary>
    /// Gets or sets the L1 regularization strength: how far each leaf's residual sum shrinks towards 0 before the leaf
    /// value and the gain of a cut are computed. A leaf whose sum is smaller than this adds nothing.
    /// </summary>
    /// <value>Default is 0, InterpretML's reg_alpha default. Negative values and NaN are refused at training.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Raise L1 to suppress small corrections entirely. L2 instead reduces the size of
    /// corrections gradually.</para>
    /// </remarks>
    public double L1Regularization { get; set; }

    /// <summary>
    /// Gets or sets the L2 regularization strength, added to each leaf's row count.
    /// </summary>
    /// <value>Default is 0, InterpretML's reg_lambda default. Negative values and NaN are refused at training.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Raise L2 to reduce large corrections, especially in leaves with few rows. Too
    /// much can hide useful patterns.</para>
    /// </remarks>
    public double L2Regularization { get; set; }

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
}
