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
public class ExplainableBoostingMachineOptions : DecisionTreeOptions
{
    /// <summary>
    /// Gets or sets the number of outer boosting iterations.
    /// </summary>
    /// <value>Default is 5000.</value>
    /// <remarks>
    /// More iterations generally improve accuracy but increase training time.
    /// EBM typically needs more iterations than traditional gradient boosting
    /// because it trains features one at a time.
    /// </remarks>
    public int NumberOfOuterIterations { get; set; } = 5000;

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
    /// <value>Default is 256.</value>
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
    public int MaxBins { get; set; } = 256;

    /// <summary>
    /// Gets or sets the maximum number of interaction terms to consider.
    /// </summary>
    /// <value>Default is 10.</value>
    /// <remarks>
    /// <para>
    /// Interaction terms capture how pairs of features work together. For example,
    /// the effect of "age" might depend on "income". More interactions can improve
    /// accuracy but reduce interpretability. As in InterpretML, every outer bag ranks the pairs on its own training rows,
    /// the ranks are averaged over the bags, and this many pairs of best mean rank are fitted in every bag.
    /// </para>
    /// <para><b>For Beginners:</b> Sometimes two features together have an effect that
    /// neither has alone. For example, "hot weather" and "ice cream store nearby" together
    /// boost ice cream sales more than you'd expect from each alone. Interactions capture this.
    /// </para>
    /// </remarks>
    public int MaxInteractionBins { get; set; } = 10;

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
    /// Gets or sets the minimum samples required in each bin.
    /// </summary>
    /// <value>Default is 2.</value>
    /// <remarks>
    /// Bins with fewer samples than this will be merged with adjacent bins.
    /// Higher values provide more robust estimates but coarser shape functions.
    /// </remarks>
    public int MinSamplesPerBin { get; set; } = 2;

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
    /// When true, features are updated in a fixed cyclic order. When false,
    /// features are randomly selected each iteration (can improve robustness).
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
    /// Gets or sets the number of outer bags: independent boosting runs, each with its own random validation split,
    /// whose shape functions, interaction terms and intercepts are averaged.
    /// </summary>
    /// <value>Default is 14, InterpretML's ExplainableBoostingRegressor default (outer_bags=14).</value>
    /// <remarks>
    /// <para>
    /// Averaging the bags smooths the shape functions and lowers the variance of the fit. Values below 1 are treated
    /// as 1. Training time grows linearly with the number of bags. When nothing random separates the bags (early
    /// stopping off, <see cref="CyclicTraining"/> on and <see cref="SubsampleRatio"/> 1), they would all be the same fit,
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
