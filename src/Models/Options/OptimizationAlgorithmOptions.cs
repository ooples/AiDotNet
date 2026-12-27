using AiDotNet.Caching;
using AiDotNet.Enums;
using Newtonsoft.Json;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for optimization algorithms used in machine learning models.
/// </summary>
/// <remarks>
/// <para>
/// Optimization algorithms are methods used to find the best parameters for a machine learning model
/// by minimizing or maximizing an objective function.
/// </para>
/// <para><b>For Beginners:</b> Think of optimization as the process of "learning" in machine learning.
/// It's like adjusting the knobs on a radio until you get the clearest signal. These settings control
/// how quickly and accurately the algorithm learns from your data.
/// </para>
/// </remarks>
public class OptimizationAlgorithmOptions<T, TInput, TOutput> : ModelOptions, IConfigurationCopyCompletion
{
    /// <summary>Creates optimization options with the documented defaults.</summary>
    public OptimizationAlgorithmOptions()
    {
    }

    /// <summary>Copies every shared optimization setting.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public OptimizationAlgorithmOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        ConfiguredMaxIterations = other.ConfiguredMaxIterations;
        DefaultMaxIterations = other.DefaultMaxIterations;
        UseEarlyStopping = other.UseEarlyStopping;
        RestoreBestModel = other.RestoreBestModel;
        TrainedLayers = other.TrainedLayers;
        RefitOnAllRows = other.RefitOnAllRows;
        MaxTrainingTime = other.MaxTrainingTime;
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
        PredictionOptions = new PredictionStatsOptions(other.PredictionOptions);
        ModelStatsOptions = new ModelStatsOptions(other.ModelStatsOptions);
        FitDetector = other.FitDetector;
        FitnessCalculator = other.FitnessCalculator;
        ModelCache = other.ModelCache.CreateEmptyCopy();
        // The empty copy is new and private to these options, so nothing outside the optimizer holds it.
        ModelCacheSuppliedByCaller = false;
    }

    /// <summary>
    /// Gets or sets the maximum number of iterations (epochs) for the optimization algorithm.
    /// </summary>
    /// <value>The maximum number of iterations, defaulting to 100.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is how many times the algorithm will go through your entire dataset.
    /// Each complete pass is called an "epoch". More iterations give the algorithm more chances to learn,
    /// but too many can lead to overfitting (memorizing the data instead of learning patterns).</para>
    /// </remarks>
    [JsonIgnore]
    public int MaxIterations
    {
        get => ConfiguredMaxIterations ?? DefaultMaxIterations;
        set => ConfiguredMaxIterations = value;
    }

    /// <summary>
    /// <see cref="MaxIterations"/> when the user or the model set it, else null. Saved under that name, and only when set,
    /// so a default does not load as a choice.
    /// </summary>
    [JsonProperty(nameof(MaxIterations), NullValueHandling = NullValueHandling.Ignore)]
    internal int? ConfiguredMaxIterations { get; set; }

    /// <summary>A configuration clone assigns <see cref="MaxIterations"/>, which would mark a default as set.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source) => CompleteConfigurationCopy(source);

    /// <summary>Copies from the source what assigning the public properties cannot.</summary>
    private protected virtual void CompleteConfigurationCopy(object source)
    {
        if (source is not OptimizationAlgorithmOptions<T, TInput, TOutput> other) return;
        ConfiguredMaxIterations = other.ConfiguredMaxIterations;
        // Assigning the source's own cache shared it with the copy and marked it as the caller's, which nobody empties.
        if (other.ModelCacheSuppliedByCaller) return;
        ModelCache = other.ModelCache.CreateEmptyCopy();
        ModelCacheSuppliedByCaller = false;
    }

    /// <summary>What <see cref="MaxIterations"/> is until it is set. An optimizer's options may use their own.</summary>
    private protected int DefaultMaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets whether to use early stopping to prevent overfitting.
    /// </summary>
    /// <value>True to use early stopping (default), false otherwise.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Early stopping is like knowing when to stop studying - if your performance
    /// isn't improving anymore, it's time to stop. This prevents the model from memorizing the training data
    /// (overfitting) instead of learning general patterns.</para>
    /// <para>When this is false, a gradient-based optimizer takes all <see cref="MaxIterations"/> passes over the data:
    /// neither the patience nor <see cref="Tolerance"/> ends the run. Only a loss that is no longer a finite number, or a
    /// progress callback that asks for it, still does.</para>
    /// </remarks>
    public bool UseEarlyStopping { get; set; } = true;

    /// <summary>
    /// Gets or sets whether training returns the model of the epoch with the best validation score, rather than that of
    /// the last epoch.
    /// </summary>
    /// <value>Defaults to <c>true</c>.</value>
    /// <remarks>
    /// <para>
    /// The model's whole state is kept, including running statistics and averaged weights, which holds one more copy of
    /// it in memory. Without a validation score to compare epochs on, the last epoch is returned: streaming training
    /// without a validation loader, a GAN or a diffusion model.
    /// <see cref="AiDotNet.Models.Results.AiModelResult{T, TInput, TOutput}.ReturnedEpoch"/> tells which epoch it was.
    /// </para>
    /// <para><b>For Beginners:</b> A model often gets worse on new data when it trains for too long. Leave this on to get
    /// back the version that did best on data it was not trained on. Turn it off to keep the final version, for example
    /// to continue training it.</para>
    /// </remarks>
    public bool RestoreBestModel { get; set; } = true;

    /// <summary>
    /// Gets or sets which layers of a neural network the training changes.
    /// </summary>
    /// <value>Null by default, which trains every layer.</value>
    /// <remarks>
    /// <para>
    /// With <see cref="TrainedLayerScope.LastLayer"/> the layers before the last keep their weights and their
    /// batch-normalization statistics, whether the weights came from published ones or from an earlier training. It needs
    /// a neural network that keeps all its weights in its layers and a gradient-based optimizer that takes the network's
    /// own training step, such as Adam, AdamW or SGD; anything else is refused with an error. These steps run without the
    /// compiled training plan.
    /// </para>
    /// <para><b>For Beginners:</b> Start from a network that was trained on a large data set, train only its last layer on
    /// your own data, and you need far fewer examples. A second build with <see cref="TrainedLayerScope.AllLayers"/> and a
    /// small learning rate can then adjust the whole network.</para>
    /// </remarks>
    public TrainedLayerScope? TrainedLayers { get; set; }

    /// <summary>
    /// Gets or sets whether a neural network, once the held-out rows have told how many epochs are best, is trained again
    /// from its starting weights on all rows for that number of epochs.
    /// </summary>
    /// <value>Null by default: a forecaster is, any other model is not.</value>
    /// <remarks>
    /// <para>
    /// The scores on the result stay those of the first training, because no row is left to score the second one on. The
    /// starting weights are the ones the network had when the build began, so published weights are kept as the start.
    /// A build that cannot do this says so in
    /// <see cref="AiDotNet.Models.Results.AiModelResult{T, TInput, TOutput}.TrainingNotices"/>.
    /// </para>
    /// <para><b>For Beginners:</b> Some of your rows are set aside to find out when to stop training. Turn this on to let
    /// the final model learn from those rows too. It takes up to twice as long.</para>
    /// </remarks>
    public bool? RefitOnAllRows { get; set; }

    private TimeSpan? _maxTrainingTime;

    /// <summary>
    /// Gets or sets how long one training may take.
    /// </summary>
    /// <value>Null by default, which sets no limit.</value>
    /// <exception cref="ArgumentOutOfRangeException">The value is zero or negative.</exception>
    /// <remarks>
    /// <para>
    /// The time is checked between batches and after each epoch, so a training ends at most one batch and one scoring of
    /// the validation rows late; at least one batch is always trained. The best epoch so far is returned, as after early
    /// stopping. Processes that train together check it after each epoch. With <see cref="RefitOnAllRows"/> both trainings
    /// share the time, and a second one that does not finish is dropped. Each trial of a hyperparameter search has the
    /// whole time for itself.
    /// </para>
    /// <para><b>For Beginners:</b> Set this when a result in ten minutes is worth more to you than a slightly better one
    /// in an hour.</para>
    /// </remarks>
    public TimeSpan? MaxTrainingTime
    {
        get => _maxTrainingTime;
        set => _maxTrainingTime = value <= TimeSpan.Zero
            ? throw new ArgumentOutOfRangeException(nameof(value), value, "MaxTrainingTime must be positive.")
            : value;
    }

    /// <summary>
    /// Gets or sets the number of iterations to wait before stopping if no improvement is observed.
    /// </summary>
    /// <value>The number of iterations to wait, defaulting to 10.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is how patient the algorithm is. If it hasn't seen any improvement
    /// for this many iterations, it will stop training. Higher values make the algorithm more patient,
    /// giving it more chances to find improvements.</para>
    /// </remarks>
    public int EarlyStoppingPatience { get; set; } = 10;

    private double _earlyStoppingMinDelta;

    /// <summary>
    /// Gets or sets how much the fitness must improve on the best so far to count as progress for early stopping.
    /// </summary>
    /// <value>An absolute change in the fitness score, defaulting to 0 (any improvement counts).</value>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative, NaN or infinite.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> With the default, even a tiny improvement keeps training going. Set this to, say,
    /// 0.001 to treat anything smaller as no improvement, so training stops sooner once progress has slowed to
    /// almost nothing.</para>
    /// </remarks>
    public double EarlyStoppingMinDelta
    {
        get => _earlyStoppingMinDelta;
        set => _earlyStoppingMinDelta = value < 0 || double.IsNaN(value) || double.IsInfinity(value)
            ? throw new ArgumentOutOfRangeException(nameof(EarlyStoppingMinDelta), value,
                "EarlyStoppingMinDelta must be finite and not negative.")
            : value;
    }

    /// <summary>
    /// Gets or sets the minimum number of features to consider in the model.
    /// </summary>
    /// <value>The minimum number of features.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Features are the characteristics or attributes in your data (like height, weight, color).
    /// This setting defines the minimum number of these characteristics the model should use.</para>
    /// </remarks>
    public int MinimumFeatures { get; set; }

    /// <summary>
    /// Gets or sets the maximum number of features to consider in the model.
    /// </summary>
    /// <value>The maximum number of features.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This limits how many characteristics (features) from your data the model can use.
    /// Setting a maximum can help prevent the model from becoming too complex.</para>
    /// </remarks>
    public int MaximumFeatures { get; set; }

    /// <summary>
    /// Gets or sets whether to use expression trees for optimization.
    /// </summary>
    /// <value>True to use expression trees, false otherwise (default).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Expression trees are a way to represent code as data, which can make
    /// certain operations faster. This is an advanced feature that most beginners won't need to change.</para>
    /// </remarks>
    public bool UseExpressionTrees { get; set; } = false;

    /// <summary>
    /// Gets or sets the initial learning rate for the optimization algorithm.
    /// </summary>
    /// <value>The initial learning rate, defaulting to 0.01.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The learning rate controls how big of steps the algorithm takes when learning.
    /// A higher rate means bigger steps (faster learning but might overshoot), while a lower rate means smaller steps
    /// (more precise but slower learning). Think of it like adjusting the speed of learning.</para>
    /// </remarks>
    public virtual double InitialLearningRate { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets whether to automatically adjust the learning rate during training
    /// based on per-epoch fitness improvement (see
    /// <see cref="OptimizerBase{T,TInput,TOutput}.UpdateAdaptiveParameters"/>).
    /// </summary>
    /// <value>False by default — matches Kingma &amp; Ba (Adam 2014) and PyTorch / TensorFlow / Keras defaults, which use a fixed LR unless an explicit scheduler is attached.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When enabled, the algorithm will automatically adjust how fast it learns
    /// based on its progress between optimization epochs. It's like slowing down when you're getting close to your destination.</para>
    /// <para><b>Why false by default:</b>
    /// (1) Matches the original Adam paper (Kingma &amp; Ba 2014) and every major
    ///     framework's default — adaptive LR is opt-in via an explicit
    ///     <c>ILearningRateScheduler</c>.
    /// (2) Adaptive LR fires only inside <c>Optimize()</c>'s outer epoch loop;
    ///     it never runs when callers invoke <c>Train(input, target)</c>
    ///     directly. The previous <c>true</c> default therefore provided no
    ///     functional benefit on per-step <c>Train()</c> callers (the common
    ///     test-suite and inference-loop pattern).
    /// (3) Unlocks <see cref="Training.CompiledTapeTrainingStep{T}.TryStepWithFusedOptimizer"/>,
    ///     which bakes the LR into the compiled plan and is gated off when
    ///     <c>UseAdaptiveLearningRate</c> is true. The fused-compiled path
    ///     fuses forward + backward + Adam update in one kernel and runs
    ///     5-10× faster than the eager autograd tape on paper-scale CNNs.</para>
    /// </remarks>
    public bool UseAdaptiveLearningRate { get; set; } = false;

    /// <summary>
    /// Gets or sets the rate at which the learning rate decreases over time.
    /// </summary>
    /// <value>The learning rate decay factor, defaulting to 0.99.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how quickly the learning rate decreases. A value of 0.99 means
    /// the learning rate becomes 99% of its previous value after each iteration, gradually slowing down the learning process.</para>
    /// </remarks>
    public double LearningRateDecay { get; set; } = 0.99;

    /// <summary>
    /// Gets or sets the minimum allowed learning rate.
    /// </summary>
    /// <value>The minimum learning rate, defaulting to 0.000001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This prevents the learning rate from becoming too small.
    /// Even if the rate keeps decreasing, it won't go below this value.</para>
    /// </remarks>
    public virtual double MinLearningRate { get; set; } = 1e-6;

    /// <summary>
    /// Gets or sets the maximum allowed learning rate.
    /// </summary>
    /// <value>The maximum learning rate, defaulting to 1.0.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This prevents the learning rate from becoming too large,
    /// which could cause the algorithm to make wild guesses instead of learning properly.</para>
    /// </remarks>
    public virtual double MaxLearningRate { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets how many times the learning rate is REDUCED on a validation/fitness plateau before early
    /// stopping actually fires (ReduceLROnPlateau coordinated with early stopping — "reduce first, stop only
    /// once reduction stops helping").
    /// </summary>
    /// <value>The maximum plateau reductions, defaulting to 0 (stop immediately on plateau — historical behavior).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When training stops improving, instead of quitting right away this first
    /// takes smaller steps (a lower learning rate) to see if it can squeeze out a better result, and only quits
    /// once even the smaller steps stop helping. Each reduction gives training a fresh patience window.</para>
    /// </remarks>
    public int MaxLearningRateReductionsOnPlateau { get; set; } = 0;

    /// <summary>
    /// Gets or sets the factor the learning rate is multiplied by at each plateau reduction (floored at
    /// <see cref="MinLearningRate"/>). Only used when <see cref="MaxLearningRateReductionsOnPlateau"/> &gt; 0.
    /// </summary>
    /// <value>The plateau reduction factor, defaulting to 0.5 (halve the learning rate).</value>
    public double PlateauLearningRateReductionFactor { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets whether to automatically adjust the momentum during training.
    /// </summary>
    /// <value>True to use adaptive momentum (default), false otherwise.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Momentum helps the algorithm push through flat areas and avoid getting stuck in local minima.
    /// It's like a ball rolling downhill that can roll through small bumps. When adaptive momentum is enabled,
    /// the algorithm will adjust this effect based on its progress.</para>
    /// </remarks>
    public bool UseAdaptiveMomentum { get; set; } = true;

    /// <summary>
    /// Gets or sets the initial momentum value.
    /// </summary>
    /// <value>The initial momentum, defaulting to 0.9.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Momentum determines how much the previous update influences the current one.
    /// A value of 0.9 means 90% of the previous update is carried forward. Higher values make the algorithm
    /// less likely to get stuck but might make it harder to settle on the best solution.</para>
    /// </remarks>
    public double InitialMomentum { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets the factor by which momentum increases when performance improves.
    /// </summary>
    /// <value>The momentum increase factor, defaulting to 1.05.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When the model is improving, momentum will be increased by this factor.
    /// A value of 1.05 means momentum becomes 105% of its previous value, helping the model move faster
    /// in promising directions.</para>
    /// </remarks>
    public double MomentumIncreaseFactor { get; set; } = 1.05;

    /// <summary>
    /// Gets or sets the factor by which momentum decreases when performance worsens.
    /// </summary>
    /// <value>The momentum decrease factor, defaulting to 0.95.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When the model is getting worse, momentum will be decreased by this factor.
    /// A value of 0.95 means momentum becomes 95% of its previous value, helping the model slow down
    /// when it might be heading in the wrong direction.</para>
    /// </remarks>
    public double MomentumDecreaseFactor { get; set; } = 0.95;

    /// <summary>
    /// Gets or sets the minimum allowed momentum value.
    /// </summary>
    /// <value>The minimum momentum, defaulting to 0.5.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This prevents the momentum from becoming too small.
    /// Even if the momentum keeps decreasing, it won't go below this value.</para>
    /// </remarks>
    public double MinMomentum { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the maximum allowed momentum value.
    /// </summary>
    /// <value>The maximum momentum, defaulting to 0.99.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This prevents the momentum from becoming too large,
    /// which could cause the algorithm to overshoot good solutions.</para>
    /// </remarks>
    public double MaxMomentum { get; set; } = 0.99;

    /// <summary>
    /// Gets or sets the exploration rate for reinforcement learning and some optimization algorithms.
    /// </summary>
    /// <value>The exploration rate, defaulting to 0.5.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This balances between trying new things (exploration) and using what's already known to work (exploitation).
    /// A value of 0.5 means the algorithm spends equal time exploring new possibilities and exploiting known good solutions.</para>
    /// </remarks>
    public double ExplorationRate { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the minimum allowed exploration rate.
    /// </summary>
    /// <value>The minimum exploration rate, defaulting to 0.1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This ensures the algorithm always spends at least some time exploring new
    /// possibilities (at least 10% with the default value), even if it's found a good solution. This helps
    /// prevent the algorithm from getting stuck in a suboptimal solution.</para>
    /// </remarks>
    public double MinExplorationRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the maximum allowed exploration rate.
    /// </summary>
    /// <value>The maximum exploration rate, defaulting to 0.9.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This limits how much time the algorithm spends exploring new possibilities
    /// (at most 90% with the default value). This ensures the algorithm always spends some time using what
    /// it already knows works well.</para>
    /// </remarks>
    public double MaxExplorationRate { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets the convergence tolerance for the optimization algorithm.
    /// </summary>
    /// <value>The convergence tolerance, defaulting to 0.000001 (1e-6).</value>
    /// <remarks>
    /// <para>
    /// Tolerance defines how close the algorithm needs to get to the optimal solution before considering
    /// the optimization process complete. When the change in the objective function between iterations
    /// becomes smaller than this value, the algorithm will stop, assuming it has converged to a solution.
    /// When the score is the validation loss, the default for neural networks, the change is measured relative to the
    /// loss, so the scale of the targets does not matter.
    /// Gradient-based optimizers ignore it when <see cref="UseEarlyStopping"/> is false.
    /// </para>
    /// <para><b>For Beginners:</b> Think of tolerance as the precision level of your answer. A smaller value
    /// (like 0.000001) means the algorithm will try to find a more precise answer, but might take longer.
    /// It's like deciding whether you need to measure something to the nearest millimeter or just the nearest
    /// centimeter. If the improvement between steps becomes smaller than this value, the algorithm decides
    /// it's close enough to the best answer and stops searching.</para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-6;

    /// <summary>
    /// Gets or sets the optimization mode (feature selection, parameter tuning, or both).
    /// </summary>
    /// <value>The optimization mode, defaulting to Both.</value>
    /// <remarks>
    /// <para>
    /// OptimizationMode determines what aspects of the model the optimizer will modify.
    /// FeatureSelectionOnly only selects which features to use, ParametersOnly only adjusts model parameters,
    /// and Both allows the optimizer to do both.
    /// </para>
    /// <para><b>For Beginners:</b> This controls what the optimizer is allowed to change. It can choose
    /// which features (input variables) to use, adjust the model's internal settings, or do both. The default
    /// is 'Both', which gives the optimizer maximum flexibility to improve your model.</para>
    /// </remarks>
    public OptimizationMode OptimizationMode { get; set; } = OptimizationMode.Both;

    private double _parameterAdjustmentScale = 0.1;

    /// <summary>
    /// Gets or sets the scale factor for parameter adjustments during optimization.
    /// </summary>
    /// <value>The parameter adjustment scale, defaulting to 0.1. Values are automatically clamped to [0.0, 1.0] and invalid values (NaN/Infinity) are rejected.</value>
    /// <remarks>
    /// <para>
    /// ParameterAdjustmentScale controls how much model parameters are changed during each perturbation.
    /// Larger values result in bigger parameter changes, which can speed up exploration but may overshoot
    /// optimal values. Smaller values make smaller changes, leading to more precise but slower optimization.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how big the changes are when the optimizer adjusts your model's
    /// parameters. A value of 0.1 means parameters change by about 10%. Increase this if optimization is too slow,
    /// decrease it if the optimizer seems to be overshooting good solutions.</para>
    /// <para><b>Validation:</b> The value is automatically clamped between 0.0 and 1.0. Invalid values (NaN, Infinity)
    /// will throw an ArgumentException.</para>
    /// </remarks>
    public double ParameterAdjustmentScale
    {
        get => _parameterAdjustmentScale;
        set
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                throw new ArgumentException("ParameterAdjustmentScale must be a finite number.", nameof(value));
            }
            _parameterAdjustmentScale = Math.Max(0.0, Math.Min(1.0, value));
        }
    }

    private double _signFlipProbability = 0.1;

    /// <summary>
    /// Gets or sets the probability of flipping the sign of a parameter during perturbation.
    /// </summary>
    /// <value>The sign flip probability, defaulting to 0.1 (10% chance). Values are automatically clamped to [0.0, 1.0] and invalid values (NaN/Infinity) are rejected.</value>
    /// <remarks>
    /// <para>
    /// SignFlipProbability determines how often parameter signs are randomly flipped during optimization.
    /// This helps the optimizer explore different regions of the solution space by allowing parameters to
    /// change direction. Value must be between 0 and 1.
    /// </para>
    /// <para><b>For Beginners:</b> Sometimes the optimizer tries flipping a parameter from positive to negative
    /// (or vice versa) to see if that improves the model. This setting controls how often that happens.
    /// A value of 0.1 means there's a 10% chance of flipping each time.</para>
    /// <para><b>Validation:</b> The value is automatically clamped between 0.0 and 1.0. Invalid values (NaN, Infinity)
    /// will throw an ArgumentException.</para>
    /// </remarks>
    public double SignFlipProbability
    {
        get => _signFlipProbability;
        set
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                throw new ArgumentException("SignFlipProbability must be a finite number.", nameof(value));
            }
            _signFlipProbability = Math.Max(0.0, Math.Min(1.0, value));
        }
    }

    private double _featureSelectionProbability = 0.5;

    /// <summary>
    /// Gets or sets the probability of selecting a feature during feature selection mode.
    /// </summary>
    /// <value>The feature selection probability, defaulting to 0.5 (50% chance). Values are automatically clamped to [0.0, 1.0] and invalid values (NaN/Infinity) are rejected.</value>
    /// <remarks>
    /// <para>
    /// FeatureSelectionProbability controls how likely each feature is to be included when the optimizer
    /// is performing feature selection. Higher values mean more features will typically be selected, while
    /// lower values result in sparser feature sets. Value must be between 0 and 1.
    /// </para>
    /// <para><b>For Beginners:</b> When the optimizer is choosing which features (input variables) to use,
    /// this setting controls how likely each one is to be included. A value of 0.5 means each feature has
    /// a 50/50 chance of being selected. Increase this to use more features, decrease it to use fewer.</para>
    /// <para><b>Validation:</b> The value is automatically clamped between 0.0 and 1.0. Invalid values (NaN, Infinity)
    /// will throw an ArgumentException.</para>
    /// </remarks>
    public double FeatureSelectionProbability
    {
        get => _featureSelectionProbability;
        set
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                throw new ArgumentException("FeatureSelectionProbability must be a finite number.", nameof(value));
            }
            _featureSelectionProbability = Math.Max(0.0, Math.Min(1.0, value));
        }
    }

    private double _parameterAdjustmentProbability = 0.3;

    /// <summary>
    /// Gets or sets the probability of adjusting a parameter during parameter tuning mode.
    /// </summary>
    /// <value>The parameter adjustment probability, defaulting to 0.3 (30% chance). Values are automatically clamped to [0.0, 1.0] and invalid values (NaN/Infinity) are rejected.</value>
    /// <remarks>
    /// <para>
    /// ParameterAdjustmentProbability determines how likely each parameter is to be modified during
    /// parameter tuning. Lower values result in more conservative updates (fewer parameters changed),
    /// while higher values make more aggressive updates. Value must be between 0 and 1.
    /// </para>
    /// <para><b>For Beginners:</b> When the optimizer is adjusting model parameters, this controls how many
    /// of them get changed at once. A value of 0.3 means each parameter has a 30% chance of being adjusted.
    /// Lower values make smaller, more careful changes; higher values make bigger, bolder changes.</para>
    /// <para><b>Validation:</b> The value is automatically clamped between 0.0 and 1.0. Invalid values (NaN, Infinity)
    /// will throw an ArgumentException.</para>
    /// </remarks>
    public double ParameterAdjustmentProbability
    {
        get => _parameterAdjustmentProbability;
        set
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                throw new ArgumentException("ParameterAdjustmentProbability must be a finite number.", nameof(value));
            }
            _parameterAdjustmentProbability = Math.Max(0.0, Math.Min(1.0, value));
        }
    }

    /// <summary>
    /// Gets or sets the options for prediction statistics calculation.
    /// </summary>
    /// <value>The prediction statistics options.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These settings control how predictions are evaluated and what additional
    /// information (like confidence intervals) is included with predictions. This is useful for understanding
    /// how reliable your model's predictions are.</para>
    /// </remarks>
    public PredictionStatsOptions PredictionOptions { get; set; } = new();

    /// <summary>
    /// Gets or sets the options for model statistics calculation.
    /// </summary>
    /// <value>The model statistics options.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These settings control what statistics are calculated about your model,
    /// such as complexity metrics or feature importance. This helps you understand how your model works
    /// and what factors are most important in its predictions.</para>
    /// </remarks>
    public ModelStatsOptions ModelStatsOptions { get; set; } = new();

    /// <summary>
    /// Gets or sets the fit detector to determine when a model has converged or is overfitting.
    /// </summary>
    /// <value>The fit detector implementation.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The fit detector helps determine when training should stop. It can detect
    /// when your model has learned as much as it can from the data, or when it's starting to memorize the
    /// training data instead of learning general patterns (overfitting).</para>
    /// </remarks>
    public IFitDetector<T, TInput, TOutput> FitDetector { get; set; } = new CalibratedProbabilityFitDetector<T, TInput, TOutput>();

    /// <summary>
    /// Gets or sets the fitness calculator to evaluate model quality during optimization.
    /// </summary>
    /// <value>
    /// The fitness calculator implementation. By default a neural network is scored by the validation loss of the loss
    /// function it trains on, and any other model by R-squared.
    /// </value>
    /// <remarks>
    /// <para>
    /// The score decides which epoch is returned, early stopping and the choice between hyperparameter trials. The
    /// default calculator counts higher scores as better, so a loss it stands for appears negated in the scores of an
    /// optimization result. A calculator set here is used as it is, with its own direction.
    /// </para>
    /// <para><b>For Beginners:</b> The fitness calculator assigns a score to your model based on how well it performs.
    /// This score is used by the optimization algorithm to determine which model parameters are better than others,
    /// guiding the learning process toward better solutions.</para>
    /// </remarks>
    public IFitnessCalculator<T, TInput, TOutput> FitnessCalculator { get; set; } = new DefaultFitnessCalculator<T, TInput, TOutput> { IsDefault = true };

    /// <summary>
    /// Gets or sets the model cache to store and retrieve previously evaluated models.
    /// </summary>
    /// <value>The model cache implementation.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The model cache stores models that have already been evaluated, which can
    /// save time if the same model parameters are encountered again during optimization. This is especially
    /// useful for complex models that take a long time to evaluate.</para>
    /// <para>
    /// A gradient-based optimizer empties the cache it created itself when an optimization run ends, so its next run
    /// starts with an empty cache. A cache assigned here is the caller's: the optimizer leaves its contents in place.
    /// </para>
    /// </remarks>
    public IModelCache<T, TInput, TOutput> ModelCache
    {
        get => _modelCache;
        set
        {
            _modelCache = value;
            ModelCacheSuppliedByCaller = true;
        }
    }

    private IModelCache<T, TInput, TOutput> _modelCache = new DefaultModelCache<T, TInput, TOutput>();

    /// <summary>True once <see cref="ModelCache"/> holds a cache the caller assigned rather than the default.</summary>
    internal bool ModelCacheSuppliedByCaller { get; set; }

    /// <summary>
    /// Creates default implementations for the nullable interface objects based on optimizer type.
    /// </summary>
    /// <param name="optimizerType">The type of optimizer to create defaults for.</param>
    /// <returns>An OptimizationAlgorithmOptions&lt;T, TInput, TOutput&gt; instance with appropriate default implementations.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of OptimizationAlgorithmOptions&lt;T, TInput, TOutput&gt; with default implementations
    /// for all the interface properties based on the specified optimizer type.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up all the necessary components for your chosen
    /// optimization method. It's like getting a pre-configured toolkit specifically designed for the
    /// type of problem you're trying to solve. You can use this as a starting point and then customize
    /// individual settings as needed.
    /// </para>
    /// </remarks>
    public static OptimizationAlgorithmOptions<T, TInput, TOutput> CreateDefaults(OptimizerType optimizerType)
    {
        var options = new OptimizationAlgorithmOptions<T, TInput, TOutput>
        {
            // Create default implementations based on optimizer type
            PredictionOptions = new PredictionStatsOptions(),
            ModelStatsOptions = new ModelStatsOptions(),
            // Set up common components that exist in our codebase
            FitDetector = new CalibratedProbabilityFitDetector<T, TInput, TOutput>(),
            FitnessCalculator = new DefaultFitnessCalculator<T, TInput, TOutput> { IsDefault = true }
        };

        // Apply optimizer-specific settings
        switch (optimizerType)
        {
            case OptimizerType.GradientDescent:
                // Set gradient descent specific defaults
                options.InitialLearningRate = 0.01;
                options.UseAdaptiveLearningRate = true;
                options.LearningRateDecay = 0.99;
                break;

            case OptimizerType.StochasticGradientDescent:
                // Set SGD specific defaults
                options.InitialLearningRate = 0.05;
                options.UseAdaptiveLearningRate = true;
                options.LearningRateDecay = 0.95;
                options.UseAdaptiveMomentum = true;
                break;

            case OptimizerType.AdaptiveGradient:
                // Set adaptive gradient specific defaults
                options.InitialLearningRate = 0.1;
                options.UseAdaptiveLearningRate = true;
                options.MinLearningRate = 1e-4;
                options.UseAdaptiveMomentum = false;
                break;

            case OptimizerType.EvolutionaryAlgorithm:
                // Set evolutionary algorithm specific defaults
                options.ExplorationRate = 0.7;
                options.MaxIterations = 500;
                options.UseEarlyStopping = true;
                options.EarlyStoppingPatience = 20;
                break;

            case OptimizerType.ParticleSwarm:
                // Set particle swarm specific defaults
                options.ExplorationRate = 0.6;
                options.InitialMomentum = 0.8;
                options.MaxIterations = 300;
                options.UseEarlyStopping = true;
                break;

            case OptimizerType.DifferentialEvolution:
                // Set differential evolution specific defaults
                options.ExplorationRate = 0.8;
                options.MaxIterations = 400;
                options.UseEarlyStopping = true;
                options.EarlyStoppingPatience = 25;
                break;

            case OptimizerType.BayesianOptimization:
                // Set Bayesian optimization specific defaults
                options.ExplorationRate = 0.3;
                options.Tolerance = 1e-5;
                options.MaxIterations = 100;
                break;

            case OptimizerType.NelderMead:
                // Set Nelder-Mead specific defaults
                options.Tolerance = 1e-7;
                options.MaxIterations = 200;
                options.UseEarlyStopping = true;
                break;

            case OptimizerType.LBFGS:
                // Set L-BFGS specific defaults
                options.UseAdaptiveLearningRate = false;
                options.UseAdaptiveMomentum = false;
                options.MaxIterations = 150;
                options.Tolerance = 1e-6;
                break;

            case OptimizerType.CoordinateDescent:
                // Set coordinate descent specific defaults
                options.UseAdaptiveLearningRate = true;
                options.InitialLearningRate = 0.05;
                options.MaxIterations = 250;
                options.Tolerance = 1e-6;
                break;

            case OptimizerType.SimulatedAnnealing:
                // Set simulated annealing specific defaults
                options.ExplorationRate = 0.9;
                options.MaxIterations = 500;
                options.UseEarlyStopping = true;
                options.EarlyStoppingPatience = 30;
                break;

            case OptimizerType.AdamOptimizer:
                // Adam already does per-parameter adaptive scaling internally
                // (m, v moments + bias correction — Kingma & Ba 2014). Leave
                // UseAdaptiveLearningRate at the property default (false) so
                // the fused-compiled training path stays eligible; users that
                // want an outer LR scheduler on top still opt in explicitly.
                options.InitialLearningRate = 0.001;
                options.UseAdaptiveMomentum = true;
                options.MaxIterations = 200;
                break;

            case OptimizerType.RMSProp:
                // RMSProp does per-parameter adaptive scaling via running square
                // gradient; outer adaptive scaffolding adds nothing. Leave the
                // property default (false) to keep the fused path eligible.
                options.InitialLearningRate = 0.001;
                options.LearningRateDecay = 0.9;
                options.MaxIterations = 200;
                break;

            case OptimizerType.GeneticAlgorithm:
                // Set genetic algorithm specific defaults
                options.ExplorationRate = 0.7;
                options.MaxIterations = 500;
                options.UseEarlyStopping = true;
                options.EarlyStoppingPatience = 25;
                break;

            case OptimizerType.TrustRegion:
                // Set trust region specific defaults
                options.Tolerance = 1e-8;
                options.MaxIterations = 150;
                options.UseAdaptiveLearningRate = false;
                break;

            case OptimizerType.NormalOptimizer:
                // Set normal optimizer specific defaults
                options.InitialLearningRate = 0.01;
                options.UseAdaptiveLearningRate = true;
                options.MaxIterations = 100;
                options.Tolerance = 1e-6;
                break;

            case OptimizerType.QuasiNewton:
                // Set quasi-Newton specific defaults
                options.Tolerance = 1e-7;
                options.MaxIterations = 150;
                options.UseAdaptiveLearningRate = false;
                break;

            case OptimizerType.ConjugateGradient:
                // Set conjugate gradient specific defaults
                options.Tolerance = 1e-7;
                options.MaxIterations = 200;
                options.UseAdaptiveLearningRate = false;
                break;

            case OptimizerType.AdaGrad:
                // AdaGrad's accumulator is itself the adaptive LR; outer
                // scheduling is redundant. Keep property default (false).
                options.InitialLearningRate = 0.01;
                options.UseAdaptiveMomentum = false;
                options.MaxIterations = 200;
                break;

            case OptimizerType.AdaDelta:
                // AdaDelta's whole point is to eliminate LR tuning — leave the
                // outer adaptive scaffold off (property default).
                options.UseAdaptiveMomentum = false;
                options.MaxIterations = 200;
                break;

            case OptimizerType.Momentum:
                // Set momentum specific defaults
                options.InitialLearningRate = 0.01;
                options.InitialMomentum = 0.9;
                options.UseAdaptiveMomentum = true;
                options.MaxIterations = 150;
                break;

            case OptimizerType.Nadam:
                // Nadam = Adam + Nesterov momentum — same per-param adaptive
                // scaling as Adam, no outer scheduler needed.
                options.InitialLearningRate = 0.002;
                options.UseAdaptiveMomentum = true;
                options.MaxIterations = 200;
                break;

            case OptimizerType.AMSGrad:
                // AMSGrad fixes Adam's convergence proof but keeps the same
                // adaptive moment buffers — outer scheduling adds nothing.
                options.InitialLearningRate = 0.001;
                options.UseAdaptiveMomentum = true;
                options.MaxIterations = 200;
                break;

            case OptimizerType.HillClimbing:
                // Set hill climbing specific defaults
                options.ExplorationRate = 0.5;
                options.MaxIterations = 300;
                options.UseEarlyStopping = true;
                break;

            case OptimizerType.CrossEntropy:
                // Set cross-entropy specific defaults
                options.ExplorationRate = 0.6;
                options.MaxIterations = 250;
                options.UseEarlyStopping = true;
                break;

            case OptimizerType.PowellMethod:
                // Set Powell's method specific defaults
                options.Tolerance = 1e-7;
                options.MaxIterations = 200;
                options.UseEarlyStopping = true;
                break;

            default:
                // Default optimizer with standard settings
                options.InitialLearningRate = 0.01;
                options.UseAdaptiveLearningRate = true;
                options.MaxIterations = 100;
                options.Tolerance = 1e-6;
                break;
        }

        return options;
    }
}
