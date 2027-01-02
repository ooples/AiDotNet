using System;
using AiDotNet.Caching;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using Newtonsoft.Json;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for gradient-based optimization algorithms.
/// </summary>
/// <remarks>
/// <para>
/// Gradient-based optimizers are algorithms that find the minimum or maximum of a function
/// by following the direction of steepest descent or ascent (the gradient).
/// </para>
/// <para><b>For Beginners:</b> Imagine you're in a hilly landscape and want to find the lowest point.
/// Gradient-based optimization is like always walking downhill in the steepest direction until you can't go any lower.
/// The "gradient" is simply the direction of the steepest slope at your current position.
/// </para>
/// <para>
/// These algorithms are fundamental to training many machine learning models, including neural networks,
/// linear regression, and logistic regression.
/// </para>
/// <para>
/// This class inherits from <see cref="OptimizationAlgorithmOptions{T, TInput, TOutput}"/>, which means it includes all the
/// base configuration options for optimization algorithms plus any additional options specific to
/// gradient-based methods.
/// </para>
/// </remarks>
public class GradientBasedOptimizerOptions<T, TInput, TOutput> : OptimizationAlgorithmOptions<T, TInput, TOutput>
{
    private double _armijoConstant = 1e-4;
    private double _lineSearchContractionFactor = 0.5;
    private double _wolfeCurvatureConstant = 0.9;

    /// <summary>Creates gradient optimizer options with the documented defaults.</summary>
    public GradientBasedOptimizerOptions()
    {
    }

    /// <summary>Copies every shared and gradient-specific optimizer setting.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public GradientBasedOptimizerOptions(GradientBasedOptimizerOptions<T, TInput, TOutput> other)
        : base(other)
    {
        GradientCache = other.GradientCache;
        _lossFunction = other._lossFunction;
        LossFunctionExplicitlySet = other.LossFunctionExplicitlySet;
        _regularization = other._regularization;
        RegularizationExplicitlySet = other.RegularizationExplicitlySet;
        DataSampler = other.DataSampler;
        ShuffleData = other.ShuffleData;
        DropLastBatch = other.DropLastBatch;
        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        EnableGradientClipping = other.EnableGradientClipping;
        GradientClippingMethod = other.GradientClippingMethod;
        MaxGradientNorm = other.MaxGradientNorm;
        MaxGradientValue = other.MaxGradientValue;
        RegularizationOrder = other.RegularizationOrder;
        LearningRateScheduler = other.LearningRateScheduler;
        SchedulerStepMode = other.SchedulerStepMode;
        UseTrainingLossAsFitness = other.UseTrainingLossAsFitness;
        LineSearchMaxSteps = other.LineSearchMaxSteps;
        ArmijoConstant = other.ArmijoConstant;
        LineSearchContractionFactor = other.LineSearchContractionFactor;
        LineSearchFallbackStep = other.LineSearchFallbackStep;
        UseStrongWolfeLineSearch = other.UseStrongWolfeLineSearch;
        WolfeCurvatureConstant = other.WolfeCurvatureConstant;
        LineSearchMaxZoomSteps = other.LineSearchMaxZoomSteps;
        LineSearchMaxStep = other.LineSearchMaxStep;
        CopyParameterGroupSettingsFrom(other);
        VarianceReduction = other.VarianceReduction is null ? null : new VarianceReductionOptions(other.VarianceReduction);
    }

    /// <summary>
    /// Copies every settable option inherited by a concrete gradient optimizer.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    /// <remarks>
    /// <para>
    /// Concrete optimizer option classes call this from their copy constructors before copying their own
    /// properties. Keeping the inherited list here prevents newly added optimizers from silently losing shared
    /// configuration such as reproducibility seeds, schedulers, clipping, caching, or early-stopping policy.
    /// </para>
    /// <para>
    /// <b>The copy is SHALLOW for reference-typed collaborators, and several of them hold per-run state.</b>
    /// <see cref="GradientCache"/>, <c>ModelCache</c>, <c>FitDetector</c>, <c>FitnessCalculator</c>,
    /// <c>PredictionOptions</c> and <c>ModelStatsOptions</c> are shared with <paramref name="other"/>, not
    /// duplicated — so two optimizers built from one options instance write into the same caches and one
    /// run's entries are visible to the other. That is deliberate (the caches exist to be shared, and
    /// cloning a fitness calculator mid-run would be worse), but it is the opposite of what "a complete
    /// copy" suggests. Assign fresh instances after copying when the two runs must be independent.
    /// </para>
    /// </remarks>
    protected void CopyInheritedPropertiesFrom(GradientBasedOptimizerOptions<T, TInput, TOutput> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        // Only a length that was set: copying the default would make it count as the caller's choice.
        ConfiguredMaxIterations = other.ConfiguredMaxIterations;
        DefaultMaxIterations = other.DefaultMaxIterations;
        RestoreBestModel = other.RestoreBestModel;
        UseEarlyStopping = other.UseEarlyStopping;
        EarlyStoppingPatience = other.EarlyStoppingPatience;
        EarlyStoppingMinDelta = other.EarlyStoppingMinDelta;
        MinimumFeatures = other.MinimumFeatures;
        MaximumFeatures = other.MaximumFeatures;
        UseExpressionTrees = other.UseExpressionTrees;
        InitialLearningRate = other.InitialLearningRate;
        UseAdaptiveLearningRate = other.UseAdaptiveLearningRate;
        LearningRateDecay = other.LearningRateDecay;
        MinLearningRate = other.MinLearningRate;
        MaxLearningRate = other.MaxLearningRate;
        MaxLearningRateReductionsOnPlateau = other.MaxLearningRateReductionsOnPlateau;
        PlateauLearningRateReductionFactor = other.PlateauLearningRateReductionFactor;
        UseAdaptiveMomentum = other.UseAdaptiveMomentum;
        InitialMomentum = other.InitialMomentum;
        MomentumIncreaseFactor = other.MomentumIncreaseFactor;
        MomentumDecreaseFactor = other.MomentumDecreaseFactor;
        MinMomentum = other.MinMomentum;
        MaxMomentum = other.MaxMomentum;
        ExplorationRate = other.ExplorationRate;
        MinExplorationRate = other.MinExplorationRate;
        MaxExplorationRate = other.MaxExplorationRate;
        Tolerance = other.Tolerance;
        OptimizationMode = other.OptimizationMode;
        ParameterAdjustmentScale = other.ParameterAdjustmentScale;
        SignFlipProbability = other.SignFlipProbability;
        FeatureSelectionProbability = other.FeatureSelectionProbability;
        ParameterAdjustmentProbability = other.ParameterAdjustmentProbability;
        PredictionOptions = other.PredictionOptions;
        ModelStatsOptions = other.ModelStatsOptions;
        FitDetector = other.FitDetector;
        FitnessCalculator = other.FitnessCalculator;
        ModelCache = other.ModelCache;

        GradientCache = other.GradientCache;
        _lossFunction = other._lossFunction;
        LossFunctionExplicitlySet = other.LossFunctionExplicitlySet;
        _regularization = other._regularization;
        RegularizationExplicitlySet = other.RegularizationExplicitlySet;
        DataSampler = other.DataSampler;
        ShuffleData = other.ShuffleData;
        DropLastBatch = other.DropLastBatch;
        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        EnableGradientClipping = other.EnableGradientClipping;
        GradientClippingMethod = other.GradientClippingMethod;
        MaxGradientNorm = other.MaxGradientNorm;
        MaxGradientValue = other.MaxGradientValue;
        RegularizationOrder = other.RegularizationOrder;
        LearningRateScheduler = other.LearningRateScheduler;
        SchedulerStepMode = other.SchedulerStepMode;
        UseTrainingLossAsFitness = other.UseTrainingLossAsFitness;

        // The line-search settings belong here for the same reason as everything above: a concrete
        // optimizer's copy constructor calls this and nothing else, so anything omitted is silently
        // reset to its default in the copy. They were absent while this helper and the settings
        // themselves were added on separate branches -- the helper could not name properties that did
        // not exist yet, and each side was complete on its own.
        LineSearchMaxSteps = other.LineSearchMaxSteps;
        ArmijoConstant = other.ArmijoConstant;
        LineSearchContractionFactor = other.LineSearchContractionFactor;
        LineSearchFallbackStep = other.LineSearchFallbackStep;
        UseStrongWolfeLineSearch = other.UseStrongWolfeLineSearch;
        WolfeCurvatureConstant = other.WolfeCurvatureConstant;
        LineSearchMaxZoomSteps = other.LineSearchMaxZoomSteps;
        LineSearchMaxStep = other.LineSearchMaxStep;
        CopyParameterGroupSettingsFrom(other);
        VarianceReduction = other.VarianceReduction is null ? null : new VarianceReductionOptions(other.VarianceReduction);
    }

    /// <summary>
    /// Gets or sets the gradient cache to use for storing and retrieving computed gradients.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The gradient cache helps avoid redundant gradient calculations by storing previously computed gradients.
    /// This can significantly improve performance, especially when the same model is evaluated multiple times.
    /// </para>
    /// <para><b>For Beginners:</b> Think of this as a memory that stores calculations you've already done.
    /// Instead of recalculating the same gradient multiple times, the optimizer can look it up in this cache,
    /// saving computational resources.
    /// </para>
    /// </remarks>
    public IGradientCache<T> GradientCache { get; set; } = new DefaultGradientCache<T>();

    /// <summary>
    /// Gets or sets the loss function to use for evaluating model performance.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The loss function measures how well the model's predictions match the actual target values.
    /// Different loss functions are appropriate for different types of problems (e.g., regression vs. classification).
    /// </para>
    /// <para><b>For Beginners:</b> The loss function is like a scorecard that tells you how well your model is doing.
    /// A higher loss means worse performance, so the optimizer tries to find model parameters that minimize this loss.
    /// </para>
    /// </remarks>
    public ILossFunction<T> LossFunction
    {
        get => _lossFunction;
        set
        {
            _lossFunction = value ?? throw new ArgumentNullException(nameof(value));
            LossFunctionExplicitlySet = true;
        }
    }

    private ILossFunction<T> _lossFunction = new MeanSquaredErrorLoss<T>();

    /// <summary>
    /// True when <see cref="LossFunction"/> was explicitly set by the caller; false
    /// while it still holds the default <see cref="MeanSquaredErrorLoss{T}"/>.
    /// </summary>
    /// <remarks>
    /// The <see cref="GradientBasedOptimizerBase{T, TInput, TOutput}.OnModelChanged"/>
    /// hook uses this flag to auto-sync the optimizer's loss from the model's
    /// <see cref="IFullModel{T, TInput, TOutput}.DefaultLossFunction"/> when the caller
    /// configured a loss on the model but not on the optimizer. If the caller set the
    /// optimizer's loss explicitly (even to <see cref="MeanSquaredErrorLoss{T}"/>),
    /// the auto-sync is skipped so the caller's choice wins.
    /// </remarks>
    internal bool LossFunctionExplicitlySet { get; private set; }

    /// <summary>
    /// Internal: assign <see cref="LossFunction"/> without flipping
    /// <see cref="LossFunctionExplicitlySet"/>. Used by the
    /// model-default auto-sync so a subsequent re-SetModel still re-syncs.
    /// </summary>
    internal void SetLossFunctionFromAutoSync(ILossFunction<T> lossFunction)
    {
        _lossFunction = lossFunction ?? throw new ArgumentNullException(nameof(lossFunction));
    }

    /// <summary>
    /// Gets or sets the regularization method to use for preventing overfitting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Regularization adds a penalty for complexity to the loss function, which helps prevent the model
    /// from overfitting to the training data. Common regularization methods include L1 (Lasso) and L2 (Ridge).
    /// </para>
    /// <para><b>For Beginners:</b> Regularization is like adding a rule that says "keep it simple."
    /// It prevents your model from becoming too complex and fitting the training data too perfectly,
    /// which can actually hurt performance on new, unseen data.
    /// </para>
    /// </remarks>
    public IRegularization<T, TInput, TOutput> Regularization
    {
        get => _regularization;
        set
        {
            _regularization = value ?? throw new ArgumentNullException(nameof(value));
            RegularizationExplicitlySet = true;
        }
    }

    private IRegularization<T, TInput, TOutput> _regularization = new L2Regularization<T, TInput, TOutput>();

    /// <summary>
    /// Sets another default than L2, for a method whose documented default differs. It does not count as chosen by the caller.
    /// </summary>
    private protected void UseDefaultRegularization(IRegularization<T, TInput, TOutput> regularization)
        => _regularization = regularization;

    /// <summary>
    /// True when a caller assigned <see cref="Regularization"/> rather than leaving the default L2. A network's own
    /// training step (<c>Train</c>, the fused compiled step) applies only an explicitly chosen regularization: the
    /// implicit default is weight decay the caller never asked for, and under Adam even a 0.01 L2 term becomes a
    /// near-full learning-rate step on every parameter, frozen ones included.
    /// </summary>
    internal bool RegularizationExplicitlySet
    {
        get => _regularizationExplicitlySet || DefaultRegularizationWasChanged(_regularization);
        private set => _regularizationExplicitlySet = value;
    }

    private bool _regularizationExplicitlySet;

    /// <summary>
    /// True when <paramref name="regularization"/> is the options' default L2 whose settings a caller changed in place
    /// (for example <c>Regularization.GetOptions().Strength = 0.05</c>). Such a caller chose the regularization as
    /// surely as one who assigned it, so it counts as explicitly set; only the untouched default L2(0.01) does not.
    /// </summary>
    internal static bool DefaultRegularizationWasChanged(IRegularization<T, TInput, TOutput> regularization)
    {
        if (regularization is not L2Regularization<T, TInput, TOutput> l2) return false;
        var options = l2.GetOptions();
        return options.Type != RegularizationType.L2
            || options.Strength != L2Regularization<T, TInput, TOutput>.DefaultStrength
            || options.L1Ratio != 0.0;
    }

    /// <summary>
    /// A configuration clone assigns <see cref="Regularization"/> and <see cref="LossFunction"/> through their setters,
    /// which would mark even the untouched defaults as chosen; the clone takes whether they were chosen from its source.
    /// </summary>
    private protected override void CompleteConfigurationCopy(object source)
    {
        base.CompleteConfigurationCopy(source);
        if (source is GradientBasedOptimizerOptions<T, TInput, TOutput> other)
        {
            RegularizationExplicitlySet = other.RegularizationExplicitlySet;
            LossFunctionExplicitlySet = other.LossFunctionExplicitlySet;
            CopyParameterGroupSettingsFrom(other);
        }
    }

    private void CopyParameterGroupSettingsFrom(GradientBasedOptimizerOptions<T, TInput, TOutput> other)
    {
        _layerwiseLearningRateDecay = other._layerwiseLearningRateDecay;
        ExcludeBiasAndNormFromWeightDecay = other.ExcludeBiasAndNormFromWeightDecay;
        PaperLayerwiseLearningRateDecay = other.PaperLayerwiseLearningRateDecay;
        PaperExcludesBiasAndNormFromWeightDecay = other.PaperExcludesBiasAndNormFromWeightDecay;
    }

    private double? _layerwiseLearningRateDecay;

    /// <summary>
    /// Gets or sets the factor by which the learning rate shrinks for every layer further from the output.
    /// </summary>
    /// <value>
    /// <c>null</c> (the default) uses the value the model's paper states, if any; <c>1</c> switches the decay off; any
    /// other value must be greater than 0 and at most 1.
    /// </value>
    /// <remarks>
    /// <para>
    /// With <c>n</c> depth groups (the embeddings, then each block), group <c>k</c> trains at
    /// <c>decay^(n - k)</c> times the learning rate and everything after the blocks trains at the full rate. This is the
    /// rule of BEiT (Bao et al. 2022) and MAE (He et al. 2022). The learning-rate schedule still applies to every group, and
    /// a layer's own learning-rate scale multiplies with it.
    /// </para>
    /// <para>
    /// The model says which parameters are at which depth
    /// (<see cref="NeuralNetworks.NeuralNetworkBase{T}.GetLearningRateDepthGroups"/>). Setting a decay here for a model
    /// that does not say so is an error, because the setting could not take effect.
    /// </para>
    /// <para><b>For Beginners:</b> When you fine-tune a model that was already trained, its early layers hold general
    /// knowledge you want to keep. A decay of 0.75 makes each earlier layer learn a little more slowly than the next.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the value is not greater than 0 and at most 1.</exception>
    public double? LayerwiseLearningRateDecay
    {
        get => _layerwiseLearningRateDecay;
        set
        {
            if (value is { } decay && !(decay > 0.0 && decay <= 1.0))
                throw new ArgumentOutOfRangeException(nameof(value), decay,
                    "The layer-wise learning-rate decay must be greater than 0 and at most 1.");
            _layerwiseLearningRateDecay = value;
        }
    }

    /// <summary>
    /// Gets or sets whether biases and normalization parameters are left out of weight decay.
    /// </summary>
    /// <value>
    /// <c>null</c> (the default) uses what the model's paper states, if anything; otherwise the optimizer's own behavior.
    /// </value>
    /// <remarks>
    /// <para>
    /// These are the parameters with at most one dimension, the rule BEiT, MAE and timm use. It applies to decoupled decay
    /// (AdamW, LAMB, Lion) and to L2 regularization alike.
    /// </para>
    /// <para><b>For Beginners:</b> Weight decay pulls weights toward zero to prevent overfitting. Biases and normalization
    /// scales are few and need their exact size, so many papers leave them alone.</para>
    /// </remarks>
    public bool? ExcludeBiasAndNormFromWeightDecay { get; set; }

    /// <summary>Gets or sets the layer-wise learning-rate decay from the paper.</summary>
    /// <value>The paper's multiplier, or <c>null</c> if the paper gives none.</value>
    /// <remarks><para><b>For Beginners:</b> This stores the paper's recommendation so you can
    /// override it with <see cref="LayerwiseLearningRateDecay"/> and later return to it.</para></remarks>
    [JsonProperty]
    internal double? PaperLayerwiseLearningRateDecay { get; set; }

    /// <summary>Gets or sets the paper's weight-decay rule for biases and normalization parameters.</summary>
    /// <value><c>true</c> to exclude them, <c>false</c> to include them, or <c>null</c> if the paper gives no rule.</value>
    /// <remarks><para><b>For Beginners:</b> This records whether the paper protects these small
    /// parameter vectors from shrinking. Your <see cref="ExcludeBiasAndNormFromWeightDecay"/> setting takes priority.</para></remarks>
    [JsonProperty]
    internal bool? PaperExcludesBiasAndNormFromWeightDecay { get; set; }

    /// <summary>Gets the multiplier applied for each step toward earlier layers.</summary>
    /// <value>The caller's setting, then the paper's, then 1 for a uniform rate.</value>
    /// <remarks><para><b>For Beginners:</b> A multiplier below 1 makes earlier layers learn
    /// more slowly. With no recommendation or override, they learn at the same rate.</para></remarks>
    [JsonIgnore]
    internal double EffectiveLayerwiseLearningRateDecay
        => _layerwiseLearningRateDecay ?? PaperLayerwiseLearningRateDecay ?? 1.0;

    /// <summary>Gets whether biases and normalization parameters are exempt from weight decay.</summary>
    /// <value>The caller's setting, then the paper's, then <c>false</c>.</value>
    /// <remarks><para><b>For Beginners:</b> When neither setting is supplied, this rule leaves
    /// the optimizer's normal weight decay unchanged.</para></remarks>
    [JsonIgnore]
    internal bool EffectiveExcludeBiasAndNormFromWeightDecay
        => ExcludeBiasAndNormFromWeightDecay ?? PaperExcludesBiasAndNormFromWeightDecay ?? false;

    /// <summary>Copies <paramref name="other"/>'s regularization together with whether it was explicitly chosen.</summary>
    private protected void CopyRegularizationFrom(GradientBasedOptimizerOptions<T, TInput, TOutput> other)
    {
        _regularization = other._regularization;
        RegularizationExplicitlySet = other.RegularizationExplicitlySet;
    }

    /// <summary>
    /// Gets or sets the optional data sampler for advanced sampling strategies during batch creation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A data sampler controls how training examples are selected and ordered during batch creation.
    /// This enables advanced sampling strategies like:
    /// - Weighted sampling for class imbalance
    /// - Stratified sampling to maintain class proportions
    /// - Curriculum learning to start with easy examples
    /// - Importance sampling to focus on high-loss examples
    /// - Active learning to prioritize uncertain examples
    /// </para>
    /// <para><b>For Beginners:</b> Think of this as choosing which examples to show the model and in what order.
    /// If you have more examples of cats than dogs, weighted sampling can help the model see dogs more often.
    /// Curriculum learning shows easy examples first, like learning to walk before running.
    ///
    /// **Example:**
    /// <code>
    /// // Balanced sampling for imbalanced classes
    /// options.DataSampler = Samplers.Balanced(labels, numClasses: 2);
    ///
    /// // Curriculum learning (easy to hard)
    /// options.DataSampler = Samplers.Curriculum(difficulties);
    /// </code>
    /// </para>
    /// </remarks>
    public IDataSampler? DataSampler { get; set; }

    /// <summary>
    /// Gets or sets whether to shuffle data at the beginning of each epoch.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Shuffling the training data at each epoch helps prevent the model from learning the order
    /// of training examples rather than the underlying patterns. This is ignored if a custom
    /// DataSampler is provided.
    /// </para>
    /// <para><b>For Beginners:</b> Like shuffling a deck of cards before each deal,
    /// this ensures the model sees examples in different orders, which helps it learn better patterns.
    /// </para>
    /// </remarks>
    public bool ShuffleData { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to drop the last incomplete batch.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When the training data size is not evenly divisible by the batch size, the last batch
    /// will be smaller. Setting this to true discards that incomplete batch.
    /// </para>
    /// <para><b>For Beginners:</b> If you have 100 examples and a batch size of 32, you'll have
    /// 3 full batches (96 examples) and 1 partial batch (4 examples). Setting DropLastBatch=true
    /// discards that partial batch, which can help with training stability.
    /// </para>
    /// </remarks>
    public bool DropLastBatch { get; set; } = false;

    /// <summary>
    /// Gets or sets whether gradient clipping is enabled.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Gradient clipping helps prevent exploding gradients during training by limiting the magnitude
    /// of gradients. This is particularly important for deep networks and recurrent neural networks.
    /// </para>
    /// <para><b>For Beginners:</b> Sometimes during training, gradients can become extremely large,
    /// causing the model to take huge steps that destabilize learning. Gradient clipping is like
    /// putting a speed limit on these updates to keep training stable.
    /// </para>
    /// </remarks>
    // #1380 part 2: default ON. PyTorch's transformer training default is
    // torch.nn.utils.clip_grad_norm_(params, max_norm=1.0) and this matches
    // the canonical industry recipe. The previous default of `false`
    // produced runaway parameter growth on the Optimize / BuildAsync code
    // path when paired with the default DataSplitter.Split 70/15/15 small-
    // validation sets, since the small-batch evaluation forward passes
    // generate large gradient spikes that need clipping to stay stable.
    // Callers who want the previous behavior can still opt out by setting
    // this to false explicitly. See AiDotNet#1413 for the bisection
    // evidence and AiDotNet#1380 for the headline issue.
    public bool EnableGradientClipping { get; set; } = true;

    /// <summary>
    /// Gets or sets the gradient clipping method to use.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Two main methods are available:
    /// - <see cref="GradientClippingMethod.ByNorm"/>: Scales the entire gradient vector if its norm exceeds a threshold (recommended)
    /// - <see cref="GradientClippingMethod.ByValue"/>: Clips each gradient element independently to a range
    /// </para>
    /// <para><b>For Beginners:</b> ClipByNorm is generally preferred because it preserves the direction
    /// of the gradient while only reducing its magnitude. ClipByValue is simpler but can change the
    /// gradient direction.
    /// </para>
    /// </remarks>
    public GradientClippingMethod GradientClippingMethod { get; set; } = GradientClippingMethod.ByNorm;

    /// <summary>
    /// Gets or sets the maximum gradient norm for norm-based clipping.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When using <see cref="GradientClippingMethod.ByNorm"/>, gradients are scaled down if their
    /// L2 norm exceeds this value. A typical value is 1.0, but this may need to be tuned for your model.
    /// </para>
    /// <para><b>For Beginners:</b> This is the "speed limit" for the total gradient magnitude.
    /// If the gradient vector is longer than this value, it gets scaled down proportionally.
    /// </para>
    /// </remarks>
    public double MaxGradientNorm { get; set; } = GradientClippingHelper.DefaultMaxNorm;

    /// <summary>
    /// Gets or sets the maximum gradient value for value-based clipping.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When using <see cref="GradientClippingMethod.ByValue"/>, each gradient element is clipped
    /// to the range [-MaxGradientValue, MaxGradientValue].
    /// </para>
    /// <para><b>For Beginners:</b> This is the "speed limit" for each individual gradient component.
    /// Any gradient value larger than this gets capped at this value.
    /// </para>
    /// </remarks>
    public double MaxGradientValue { get; set; } = GradientClippingHelper.DefaultMaxValue;

    /// <summary>
    /// Gets or sets which side of gradient clipping the optimizer's regularization (L2 and the others) is added on.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The default, <see cref="RegularizationOrder.ClipThenRegularize"/>, is PyTorch's order:
    /// <c>clip_grad_norm_</c> clips the loss gradient and <c>optimizer.step()</c> then adds
    /// <c>weight_decay * theta</c>, so the clip never shrinks the decay. Choose
    /// <see cref="RegularizationOrder.RegularizeThenClip"/> to reproduce a recipe that writes its L2 penalty into the
    /// loss and clips the total, as TensorFlow/Keras does with a kernel regularizer and <c>clipnorm</c>.
    /// </para>
    /// <para>
    /// Every training path follows it: the flat gradient path, the eager tape step (including the model's own
    /// <c>MaxGradNorm</c> clip), gradient accumulation, streaming and the fused compiled step. It changes nothing
    /// when there is no regularization or no clip.
    /// </para>
    /// <para><b>For Beginners:</b> Clipping caps how big a training step can get. This setting decides whether that
    /// cap also limits the "keep the weights small" pull of regularization (RegularizeThenClip) or only the pull
    /// of the data (ClipThenRegularize, the PyTorch default).
    /// </para>
    /// </remarks>
    public RegularizationOrder RegularizationOrder { get; set; } = RegularizationOrder.ClipThenRegularize;

    /// <summary>
    /// Gets or sets the learning rate scheduler to use during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Learning rate schedulers dynamically adjust the learning rate during training,
    /// which can significantly improve convergence and final model performance.
    /// </para>
    /// <para><b>For Beginners:</b> A learning rate scheduler automatically adjusts how fast
    /// your model learns during training. Common strategies include:
    /// - Starting with a higher learning rate and gradually decreasing it
    /// - Using warmup to slowly increase the learning rate at the start
    /// - Cycling between high and low learning rates
    ///
    /// Set this to null (default) to use a constant learning rate.
    /// </para>
    /// </remarks>
    /// <value>
    /// The scheduler used during training, or <c>null</c> for a constant learning rate.
    /// JSON serialization excludes this runtime scheduler object.
    /// </value>
    [JsonIgnore]
    public ILearningRateScheduler? LearningRateScheduler { get; set; }

    /// <summary>
    /// Gets or sets when the learning rate scheduler should be stepped.
    /// </summary>
    /// <remarks>
    /// <para>
    /// - <see cref="SchedulerStepMode.StepPerBatch"/>: Update LR after each mini-batch
    /// - <see cref="SchedulerStepMode.StepPerEpoch"/>: Update LR after each epoch (default)
    /// - <see cref="SchedulerStepMode.WarmupThenEpoch"/>: Per-batch during warmup, then per-epoch
    /// </para>
    /// <para><b>For Beginners:</b> Most schedulers work best with per-epoch stepping.
    /// Use per-batch stepping for warmup schedulers or cyclical learning rates.
    /// </para>
    /// </remarks>
    public SchedulerStepMode SchedulerStepMode { get; set; } = SchedulerStepMode.StepPerEpoch;

    /// <summary>
    /// Gets or sets whether the optimizer uses the running mean of the per-mini-batch
    /// training loss as each epoch's fitness, instead of running a separate full-dataset
    /// forward pass every epoch.
    /// </summary>
    /// <remarks>
    /// <para>
    /// By default (false) a gradient-based optimizer evaluates the WHOLE dataset once per
    /// epoch to compute the fitness score used for progress reporting, best-solution
    /// tracking and early stopping. For a mini-batch trainer this doubles the forward cost
    /// (every sample is run through the model an extra time) AND — because the evaluation
    /// step deep-copies the model and retains O(N) predictions in the model cache — it
    /// grows per-epoch memory and wall-clock on large datasets.
    /// </para>
    /// <para>
    /// When this is true the optimizer instead accumulates the loss the model already
    /// computes during each mini-batch's forward/backward pass (via
    /// <c>GetLastLoss</c>) and averages it over the epoch. No extra full-dataset forward
    /// pass is run, no per-epoch model deep-copy or prediction cache entry is created, and
    /// the returned model is the in-place-trained working model. Per-epoch cost is therefore
    /// O(tokens trained), and epoch wall-clock stays flat across a long run.
    /// </para>
    /// <para><b>For Beginners:</b> Turn this on when you are training a large model on a lot
    /// of data with mini-batches (e.g. a language model). It skips a redundant "grade the
    /// whole dataset again" step each epoch, using the loss the model already measured while
    /// learning. Pair it with an error-style fitness calculator (lower = better, e.g.
    /// mean-squared-error) so the reported best fitness is meaningful. Leave it off for
    /// closed-form / small-data models where a full-dataset validation score each epoch is
    /// cheap and desirable.
    /// </para>
    /// </remarks>
    public bool UseTrainingLossAsFitness { get; set; } = false;

    /// <summary>
    /// Gets or sets the maximum number of backtracking steps in the line search.
    /// </summary>
    /// <value>The maximum line search steps, defaulting to 20.</value>
    /// <remarks>
    /// <para>
    /// An optimizer proposes a search direction and then asks "how far along it should I actually go?".
    /// The line search starts at a full step and repeatedly shrinks it until the Armijo
    /// sufficient-decrease condition holds. This caps how many shrinks are attempted before the
    /// search gives up and takes <see cref="LineSearchFallbackStep"/> instead. With the default
    /// contraction factor of 0.5, twenty steps reduce the trial step to about one millionth of
    /// the original.
    /// </para>
    /// <para><b>For Beginners:</b> The optimizer works out which way is downhill, then has to
    /// decide how big a stride to take. It tries a big stride first; if that overshoots and lands
    /// somewhere worse, it halves the stride and tries again. This is how many times it is allowed
    /// to halve before giving up on that direction.
    /// </para>
    /// </remarks>
    public int LineSearchMaxSteps { get; set; } = 20;

    /// <summary>
    /// Gets or sets the Armijo sufficient-decrease constant used by the line search.
    /// </summary>
    /// <value>The Armijo constant, defaulting to 1e-4.</value>
    /// <remarks>
    /// <para>
    /// A trial step is accepted when
    /// <c>f(x + step·d) &lt;= f(x) + ArmijoConstant · step · ∇f(x)ᵀd</c>. This is the standard
    /// Armijo condition (Nocedal and Wright, "Numerical Optimization", Algorithm 3.1); 1e-4 is the
    /// conventional value. It must lie strictly between 0 and 1.
    /// </para>
    /// <para><b>For Beginners:</b> A step is only worth taking if it actually improves things by a
    /// meaningful amount, not just by a hair. This setting says how much improvement counts as
    /// "meaningful", measured against how much the slope promised. The small default means the
    /// optimizer is easy to satisfy, which is usually what you want — being fussy here just makes
    /// it shrink the step more often for little gain.
    /// </para>
    /// </remarks>
    public double ArmijoConstant
    {
        get => _armijoConstant;
        set => _armijoConstant = value > 0 && value < 1 && !double.IsNaN(value)
            ? value
            : throw new ArgumentOutOfRangeException(
                nameof(value), value, "ArmijoConstant must be strictly between 0 and 1.");
    }

    /// <summary>
    /// Gets or sets the factor by which the trial step is shrunk on each line search backtrack.
    /// </summary>
    /// <value>The contraction factor, defaulting to 0.5 (halving).</value>
    /// <remarks>
    /// <para>
    /// Must lie strictly between 0 and 1. Smaller values shrink the step aggressively and reach an
    /// acceptable step in fewer evaluations at the cost of possibly overshooting past a good one;
    /// values closer to 1 search the step length more finely but need more objective evaluations.
    /// </para>
    /// <para><b>For Beginners:</b> When a stride turns out to be too big, this is the fraction it
    /// gets multiplied by to produce the next attempt. The default halves it each time.
    /// </para>
    /// </remarks>
    public double LineSearchContractionFactor
    {
        get => _lineSearchContractionFactor;
        set => _lineSearchContractionFactor = value > 0 && value < 1 && !double.IsNaN(value)
            ? value
            : throw new ArgumentOutOfRangeException(
                nameof(value), value, "LineSearchContractionFactor must be strictly between 0 and 1.");
    }

    /// <summary>
    /// Gets or sets the step length used when the line search fails to find an acceptable step.
    /// </summary>
    /// <value>The fallback step, defaulting to 1e-4.</value>
    /// <remarks>
    /// <para>
    /// When no trial step satisfies the Armijo condition within
    /// <see cref="LineSearchMaxSteps"/> backtracks, the optimizer takes this small step along the
    /// search direction rather than stalling. Because the direction is guaranteed to be a descent
    /// direction, a sufficiently small step still makes progress, and continuing lets the curvature
    /// memory refresh on the next iteration.
    /// </para>
    /// <para><b>For Beginners:</b> If every stride length the optimizer tried was unsatisfying, it
    /// takes one deliberately tiny step rather than stopping dead. Standing still would leave it
    /// stuck forever; a tiny step at least changes the situation.
    /// </para>
    /// </remarks>
    public double LineSearchFallbackStep { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets whether the function-minimization line search enforces the strong Wolfe
    /// conditions rather than sufficient decrease alone.
    /// </summary>
    /// <value><c>true</c> by default.</value>
    /// <remarks>
    /// <para>
    /// The quasi-Newton methods as published assume the step length satisfies the Wolfe
    /// conditions — sufficient decrease <i>and</i> a curvature condition on the directional
    /// derivative (Nocedal and Wright, "Numerical Optimization", Algorithms 3.5 and 3.6). The
    /// curvature condition is what makes <c>sᵀy &gt; 0</c> hold automatically, which is exactly
    /// the property a correction pair needs. Accepting a step on sufficient decrease alone leaves
    /// that property unenforced, so the pairs must be repaired instead — and repairing them
    /// distorts the curvature information enough to cost the method its superlinear convergence.
    /// </para>
    /// <para>
    /// Measured on the chained Rosenbrock function to a gradient tolerance of 1e-6: 7997 objective
    /// evaluations at five variables with damping and sufficient decrease alone, against 107 with
    /// the strong Wolfe search. The gap widens with the number of variables.
    /// </para>
    /// <para>
    /// Set this to <c>false</c> to restore the sufficient-decrease backtracking search governed by
    /// <see cref="ArmijoConstant"/>, <see cref="LineSearchContractionFactor"/> and
    /// <see cref="LineSearchFallbackStep"/>. That search is also the fallback when the Wolfe search
    /// exhausts its own budget without bracketing an acceptable step.
    /// </para>
    /// <para><b>For Beginners:</b> Before committing to a stride, the optimizer tries it. Checking
    /// only "did this get me lower?" is not enough — a stride can lower the value while landing
    /// somewhere that teaches the optimizer nothing about the surface's shape. The extra check asks
    /// "and has the slope flattened out enough?", which is what makes the step worth learning from.
    /// </para>
    /// </remarks>
    public bool UseStrongWolfeLineSearch { get; set; } = true;

    /// <summary>
    /// Gets or sets the curvature constant <c>c2</c> in the strong Wolfe conditions.
    /// </summary>
    /// <value>The curvature constant, defaulting to 0.9.</value>
    /// <remarks>
    /// <para>
    /// A step is accepted when <c>|∇f(x + αd)ᵀd| ≤ c2 · |∇f(x)ᵀd|</c>. Must lie strictly between
    /// <see cref="ArmijoConstant"/> and 1; 0.9 is the value Nocedal and Wright recommend for
    /// quasi-Newton methods, and 0.1 the one they recommend for nonlinear conjugate gradient.
    /// </para>
    /// <para><b>For Beginners:</b> How much flatter the slope has to become before the stride
    /// counts as far enough. Smaller values demand a more careful search and cost more evaluations
    /// per step; the default is deliberately permissive because quasi-Newton methods aim well
    /// enough that a fussy search rarely pays for itself.
    /// </para>
    /// </remarks>
    public double WolfeCurvatureConstant
    {
        get => _wolfeCurvatureConstant;
        set => _wolfeCurvatureConstant = value > 0 && value < 1 && !double.IsNaN(value)
            ? value
            : throw new ArgumentOutOfRangeException(
                nameof(value), value, "WolfeCurvatureConstant must be strictly between 0 and 1.");
    }

    /// <summary>
    /// Gets or sets how many refinement steps the strong Wolfe search may take once it has
    /// bracketed an acceptable step length.
    /// </summary>
    /// <value>The maximum number of zoom steps, defaulting to 20.</value>
    /// <remarks>
    /// <para>
    /// This bounds the <c>zoom</c> phase of Nocedal and Wright's Algorithm 3.6. Twenty bisections
    /// narrow the bracket by a factor of a million, which is far more than a quasi-Newton step
    /// normally needs; the bound exists so a pathological objective cannot make the search run
    /// forever.
    /// </para>
    /// <para><b>For Beginners:</b> Once the optimizer knows the right stride lies between two
    /// lengths, this is how many times it may halve that range while closing in.
    /// </para>
    /// </remarks>
    public int LineSearchMaxZoomSteps { get; set; } = 20;

    /// <summary>
    /// Gets or sets the largest step length the strong Wolfe search will consider.
    /// </summary>
    /// <value>The maximum step, defaulting to 1e10.</value>
    /// <remarks>
    /// <para>
    /// The bracketing phase doubles the trial step until it finds one that is too long. On a
    /// function that decreases without bound along the search direction, that doubling would run
    /// until it overflowed; this caps it instead.
    /// </para>
    /// <para><b>For Beginners:</b> An upper limit on how far the optimizer will consider striding
    /// in one go, so that a function with no bottom cannot send it to infinity.
    /// </para>
    /// </remarks>
    public double LineSearchMaxStep { get; set; } = 1e10;

    /// <summary>
    /// Gets or sets the stochastic variance-reduced gradient (SVRG; Johnson &amp; Zhang, 2013) correction, or null for none.
    /// </summary>
    /// <value>Null by default: training is unchanged.</value>
    /// <remarks>
    /// <para>
    /// When set, the training loops of <c>AiModelBuilder</c> (streaming data loaders and in-memory tensor data) keep an
    /// anchor copy of the parameters and the full-training-set gradient at it, refreshed as
    /// <see cref="VarianceReductionOptions"/> describes, and every step of an active epoch replaces its mini-batch
    /// gradient <c>g</c> by <c>g + g_full - g_anchor</c> before clipping and the optimizer's update. It is applied by the
    /// shared optimizer step, so every gradient-based optimizer supports it. A step costs about one extra forward and
    /// backward pass; an active step always runs on the eager tape (a compiled fused plan hands its optimizer state to
    /// the eager step when the correction starts).
    /// </para>
    /// <para><b>For Beginners:</b> Turns on a noise-reducing gradient correction for the later part of training, e.g.
    /// <c>options.VarianceReduction = new VarianceReductionOptions { StartEpoch = 250, RefreshEveryEpochs = 5 }</c>.
    /// </para>
    /// </remarks>
    public VarianceReductionOptions? VarianceReduction { get; set; }
}

/// <summary>
/// Specifies which side of gradient clipping an optimizer adds its regularization on.
/// </summary>
public enum RegularizationOrder
{
    /// <summary>
    /// Clips the loss gradient, then adds the regularization: PyTorch's <c>clip_grad_norm_</c> followed by
    /// <c>optimizer.step()</c> with <c>weight_decay</c>. The clip never scales the regularization.
    /// </summary>
    ClipThenRegularize,

    /// <summary>
    /// Adds the regularization, then clips the sum: an L2 penalty in the loss under TensorFlow/Keras <c>clipnorm</c>.
    /// The clip bounds the regularization too.
    /// </summary>
    RegularizeThenClip,
}

/// <summary>
/// Specifies the method used for gradient clipping.
/// </summary>
public enum GradientClippingMethod
{
    /// <summary>
    /// Clips gradients by scaling the entire gradient vector if its L2 norm exceeds a threshold.
    /// This preserves the gradient direction and is generally the preferred method.
    /// </summary>
    ByNorm,

    /// <summary>
    /// Clips each gradient element independently to a fixed range.
    /// Simpler but may change the gradient direction.
    /// </summary>
    ByValue
}

/// <summary>
/// Stochastic variance-reduced gradient (SVRG; Johnson &amp; Zhang, 2013) settings for a gradient-based optimizer.
/// </summary>
/// <remarks>
/// <para>
/// From epoch <see cref="StartEpoch"/> on, training keeps an anchor copy of the parameters and the full-training-set mean
/// gradient at that anchor. Every <see cref="RefreshEveryEpochs"/> epochs (counted from <see cref="StartEpoch"/>), at the
/// start of the epoch, the anchor is replaced by the current parameters and the full gradient is recomputed with one pass
/// over the training data, each batch's mean-loss gradient weighted by its share of the samples; that pass takes no
/// optimizer step. Each training step of an active epoch then replaces its mini-batch gradient <c>g</c> by
/// <c>g + g_full - g_anchor</c>, where <c>g_anchor</c> is the gradient of the same batch's loss at the anchor parameters.
/// Gradient clipping and the optimizer's own update run after the correction, so every gradient-based optimizer can use it.
/// </para>
/// <para><b>For Beginners:</b> A mini-batch gradient is a noisy estimate of the true gradient. SVRG subtracts the part of
/// that noise it can predict from a fixed reference point, which lets training settle closer to a minimum late in a run.
/// Each step costs about one extra forward and backward pass, and each refresh one pass over the training data.</para>
/// <para><b>Reference:</b> Johnson &amp; Zhang, "Accelerating Stochastic Gradient Descent using Predictive Variance
/// Reduction" (NeurIPS 2013). The paper refreshes the anchor after an inner loop of <c>m = 2n</c> single-example steps,
/// about two epochs, in its convex experiments. The five-epoch default here is this library's setting for mini-batch
/// deep-network training, not a value from the paper.</para>
/// </remarks>
public sealed class VarianceReductionOptions : ModelOptions
{
    /// <summary>Creates options with the default values.</summary>
    public VarianceReductionOptions() { }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public VarianceReductionOptions(VarianceReductionOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        StartEpoch = other.StartEpoch;
        RefreshEveryEpochs = other.RefreshEveryEpochs;
    }

    /// <summary>The zero-based epoch at which the correction starts.</summary>
    /// <value>Zero or greater. Default 0, so the correction applies from the first epoch.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> early in training the parameters move a lot, so a fixed reference point goes stale
    /// quickly and the correction helps little. Starting it later (for example after a warm-up phase) saves the extra
    /// passes during the epochs where it would not pay off.</para>
    /// </remarks>
    public int StartEpoch { get; set; }

    /// <summary>How many epochs pass between anchor refreshes, counted from <see cref="StartEpoch"/>.</summary>
    /// <value>At least one. Default 5 (this library's setting; see the class remarks).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> each refresh costs one full pass over the training data. Refreshing more often keeps
    /// the reference point close to the current parameters, which makes the correction more accurate; refreshing less
    /// often costs less.</para>
    /// </remarks>
    public int RefreshEveryEpochs { get; set; } = 5;

    /// <summary>Checks that the settings are in range.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><see cref="StartEpoch"/> is negative or <see cref="RefreshEveryEpochs"/>
    /// is less than one.</exception>
    public void Validate()
    {
        if (StartEpoch < 0)
            throw new ArgumentOutOfRangeException(nameof(StartEpoch), StartEpoch, "StartEpoch must be zero or greater.");
        if (RefreshEveryEpochs < 1)
            throw new ArgumentOutOfRangeException(nameof(RefreshEveryEpochs), RefreshEveryEpochs, "RefreshEveryEpochs must be at least one.");
    }
}
