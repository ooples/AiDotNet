global using AiDotNet.Enums;
global using AiDotNet.Evaluation;
global using AiDotNet.Models.Inputs;
using AiDotNet.Helpers;
using AiDotNet.Caching;
using AiDotNet.Deployment.Configuration;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralRadianceFields.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;

namespace AiDotNet.Optimizers;

/// <summary>
/// Represents the base class for all optimization algorithms, providing common functionality and interfaces.
/// </summary>
/// <remarks>
/// <para>
/// OptimizerBase is an abstract class that serves as the foundation for all optimization algorithms. It defines 
/// the common structure and functionality that all optimizers must implement, such as solution evaluation, 
/// caching, and adaptive parameter management. This class handles the core mechanics of optimization processes, 
/// allowing derived classes to focus on their specific optimization strategies.
/// </para>
/// <para><b>For Beginners:</b> This is the blueprint that all optimization algorithms follow.
/// 
/// Think of OptimizerBase as the common foundation that all optimizers are built upon:
/// - It defines what every optimizer must be able to do (evaluate solutions, manage caching)
/// - It provides shared tools that all optimizers can use (like adaptive learning rates and early stopping)
/// - It manages the evaluation of solutions and tracks the optimization progress
/// - It handles saving and loading optimizer states
/// 
/// All specific optimizer types (like genetic algorithms, particle swarm, etc.) inherit from this class,
/// which ensures they all work together consistently in the optimization process.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <typeparam name="TInput">The type of input data for the model.</typeparam>
/// <typeparam name="TOutput">The type of output data for the model.</typeparam>
public abstract class OptimizerBase<T, TInput, TOutput> : IRecordsUsedSeed, IOptimizer<T, TInput, TOutput>, IModelShape,
    IModelBoundAtConstruction
{
    /// <inheritdoc/>
    bool IModelBoundAtConstruction.ModelBoundAtConstruction => _modelBoundAtConstruction;

    // Whether the constructor was handed a model. An optimizer a caller builds for a model's constructor cannot name
    // that model yet, so it is bound later (by training); one the model's constructor builds names it from the start.
    private readonly bool _modelBoundAtConstruction;

    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    // --- declared state (ModelStateRegistry) ---
    // Optimizers are not model parameters, but their algorithmic history is state: moment vectors,
    // per-parameter step sizes, and iteration counters must survive a checkpoint exactly.

    /// <summary>State owned by the optimizer that is not represented by model parameters.</summary>
    private readonly AiDotNet.Models.ModelStateRegistry<T> _declaredState = new();
    private bool _declaredStateRegistered;

    /// <summary>
    /// Declares optimizer state that cannot be inferred by the generated state registry.
    /// </summary>
    /// <param name="state">The state registry to populate.</param>
    protected virtual void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        AiDotNet.Helpers.FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
    }

    /// <summary>Generated declarations for optimizer state across the inheritance hierarchy.</summary>
    /// <param name="state">The state registry to populate.</param>
    protected virtual void RegisterGeneratedState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
    }

    /// <summary>The optimizer state registry, initialized after the derived constructor has run.</summary>
    protected AiDotNet.Models.ModelStateRegistry<T> DeclaredState
    {
        get
        {
            if (!_declaredStateRegistered)
            {
                _declaredStateRegistered = true;
                RegisterGeneratedState(_declaredState);
                RegisterState(_declaredState);
            }

            return _declaredState;
        }
    }

    /// <summary>
    /// Gets the global execution engine for vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Provides numeric operations for type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Provides random number generation for all derived classes.
    /// </summary>
    /// <remarks>
    /// Seeded from <see cref="OptimizationAlgorithmOptions{T, TInput, TOutput}.Seed"/> when the
    /// caller supplies one, and cryptographically secure otherwise. The function-minimisation
    /// overloads have always honoured that seed through <see cref="CreateSearchRandom"/>; this is
    /// the same contract for the model-based path, which draws from here for feature selection and
    /// solution initialisation.
    /// </remarks>
    protected Random Random;

    /// <summary>
    /// Contains the configuration options for the optimization algorithm.
    /// </summary>
    protected OptimizationAlgorithmOptions<T, TInput, TOutput> Options;

    /// <summary>
    /// Options for prediction statistics calculations.
    /// </summary>
    protected PredictionStatsOptions PredictionOptions;

    /// <summary>
    /// Options for model statistics calculations.
    /// </summary>
    protected ModelStatsOptions ModelStatsOptions;

    /// <summary>
    /// Detects the quality of fit for models.
    /// </summary>
    protected IFitDetector<T, TInput, TOutput> FitDetector;

    /// <summary>
    /// Calculates the fitness score of models.
    /// </summary>
    protected IFitnessCalculator<T, TInput, TOutput> FitnessCalculator;

    /// <summary>
    /// Stores the fitness scores of evaluated models.
    /// </summary>
    protected readonly List<T> FitnessList;

    /// <summary>
    /// Stores information about each optimization iteration.
    /// </summary>
    protected readonly List<OptimizationIterationInfo<T>> IterationHistoryList;

    /// <summary>
    /// Optional per-epoch progress callback invoked once per outer optimization iteration.
    /// Receives the iteration index and the CURRENT iteration's fitness/loss, and returns
    /// <c>false</c> to request that optimization stop early. Registered via
    /// <see cref="SetEpochProgressCallback"/>; <c>null</c> when no observer is attached.
    /// </summary>
    private Func<int, T, bool>? _epochProgressCallback;

    /// <summary>
    /// The most recent CURRENT-iteration fitness observed by <see cref="UpdateBestSolution"/>,
    /// used to report per-epoch loss to <see cref="_epochProgressCallback"/> instead of the
    /// monotonic best-so-far fitness. <c>_hasObservedFitness</c> guards the initial state.
    /// </summary>
    private T? _lastObservedFitness;
    private bool _hasObservedFitness;

    /// <summary>
    /// Caches evaluated models to avoid redundant calculations. Reconfigured once at build time via
    /// <see cref="ApplyCacheConfiguration"/> (the facade's <c>ConfigureCaching</c>) before any training
    /// starts — it is not intended to be swapped concurrently with in-flight cache reads/writes.
    /// </summary>
    protected IModelCache<T, TInput, TOutput> ModelCache;

    /// <summary>
    /// True when <see cref="ModelCache"/> is one this optimizer created (the options' default or the facade's cache
    /// configuration) rather than one the caller supplied, so its contents are the optimizer's to release.
    /// </summary>
    private protected bool OwnsModelCache { get; private set; }

    /// <summary>
    /// The current learning rate used in the optimization process.
    /// </summary>
    protected T CurrentLearningRate;

    // ReduceLROnPlateau-coordinated-with-stopping state (opt-in via Options.MaxLearningRateReductionsOnPlateau).
    // _plateauReductionsUsed counts how many times the LR has been halved on a plateau this run;
    // _earlyStopHistoryFloor is the iteration-history index from which ShouldEarlyStop measures its window, so a
    // reduction clears the plateau window and grants the lowered LR a fresh patience budget. A new run on the same
    // optimizer moves it too, because the history list keeps earlier runs' entries.
    private int _plateauReductionsUsed;
    private int _earlyStopHistoryFloor;

    // Whether Optimize ran since this instance was made or loaded; what puts back the settings that run changes.
    private bool _hasRun;
    private Action? _restoreRunSettings;

    // Whether the current window holds losses (lower is better) recorded by a loop outside Optimize, rather than
    // scores from FitnessCalculator, whose direction may differ.
    private bool _historyHoldsLosses;

    /// <summary>
    /// The current momentum used in the optimization process.
    /// </summary>
    protected T CurrentMomentum;

    /// <summary>
    /// Counts the number of consecutive iterations without improvement.
    /// </summary>
    protected int IterationsWithoutImprovement;

    /// <summary>
    /// When true, TrainAndEvaluateSolution skips model.Train() during evaluation.
    /// Gradient-based optimizers set this because they already update parameters
    /// via UpdateSolution() — calling Train() would overwrite those updates.
    /// </summary>
    protected virtual bool SkipTrainingInEvaluation => false;

    /// <summary>
    /// Called after the first TrainAndEvaluateSolution completes successfully.
    /// Gradient-based optimizers use this to enable SkipTrainingInEvaluation.
    /// </summary>
    protected virtual void OnInitialTrainingCompleted() { }

    /// <summary>
    /// Per-axis-0 chunk size used when the optimizer's evaluator path
    /// (<see cref="CalculateDataSetStatsForOptimizer"/> /
    /// <see cref="CalculateR2OnlyStatsForOptimizer"/>) routes its
    /// <c>model.Predict(X)</c> call through
    /// <see cref="NeuralNetworkBase{T}.PredictInBatches"/>.
    /// Defaults to <c>256</c> — large enough to amortise per-call overhead on
    /// small / medium tensors, small enough that a Transformer at
    /// <c>d=128 / L=4 / heads=4 / ctx=64</c> peaks at ~17 MB of attention
    /// scores per chunk instead of the multi-GB single-shot allocation that
    /// surfaced as the second half of #1296. Subclasses MAY override this
    /// to track a configured training <c>BatchSize</c>; doing so is opt-in
    /// per-optimizer because not every options type carries the same
    /// <c>BatchSize</c> property.
    /// </summary>
    protected virtual int EvaluationBatchSize => 256;

    /// <summary>
    /// Counts the number of consecutive iterations with improvement.
    /// </summary>
    protected int IterationsWithImprovement;

    /// <summary>
    /// Gets the model that this optimizer is configured to optimize.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property provides access to the model that the optimizer is working with.
    /// It implements the IOptimizer interface property to expose the protected Model field.
    /// </para>
    /// <para><b>For Beginners:</b> This property lets external code see which model
    /// the optimizer is currently working with, without being able to change it.
    /// It's like a window that lets you look at the model but not touch it.
    /// </para>
    /// </remarks>
    public IFullModel<T, TInput, TOutput>? Model => _model;

    /// <summary>
    /// The model that this optimizer is configured to optimize.
    /// </summary>
    private IFullModel<T, TInput, TOutput>? _model;

    /// <summary>
    /// Returns the current model or throws if none has been set via <see cref="SetModel"/>.
    /// </summary>
    protected IFullModel<T, TInput, TOutput> RequireModel()
    {
        return _model ?? throw new InvalidOperationException(
            "No model has been set. Call SetModel() before optimizing.");
    }

    /// <inheritdoc />
    /// <remarks>
    /// Derived classes can override this method to perform additional initialization
    /// when the model is set, such as caching model-specific parameters or resizing
    /// internal data structures based on the model's parameter count.
    /// </remarks>
    public virtual void SetModel(IFullModel<T, TInput, TOutput> model)
    {
        if (model is null)
        {
            throw new ArgumentNullException(nameof(model));
        }

        var oldModel = _model;
        _model = model;
        OnModelChanged(oldModel, _model);
    }

    /// <summary>
    /// Called whenever the optimizer's model is changed via <see cref="SetModel"/>.
    /// </summary>
    /// <param name="oldModel">The previous model instance, or <c>null</c> if none was set.</param>
    /// <param name="newModel">The new model instance that has just been set.</param>
    /// <remarks>
    /// Derived optimizers can override this method to update or reset any internal state that depends on the model.
    /// </remarks>
    protected virtual void OnModelChanged(IFullModel<T, TInput, TOutput>? oldModel, IFullModel<T, TInput, TOutput> newModel)
    {
        // Default implementation does nothing.
        // Derived classes can override to reinitialize state based on model changes.
    }

    /// <summary>
    /// Initializes a new instance of the OptimizerBase class.
    /// </summary>
    /// <param name="model">The model to be optimized (can be null if set later).</param>
    /// <param name="options">The optimization algorithm options.</param>
    protected OptimizerBase(IFullModel<T, TInput, TOutput>? model,
        OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        _model = model;
        _modelBoundAtConstruction = model is not null;
        NumOps = MathHelper.GetNumericOperations<T>();
        ApplyOptions(options ?? new OptimizationAlgorithmOptions<T, TInput, TOutput>());
        FitnessList = new List<T>();
        IterationHistoryList = new List<OptimizationIterationInfo<T>>();
        CurrentLearningRate = NumOps.Zero;
        CurrentMomentum = NumOps.Zero;
    }


    /// <summary>
    /// Adopts an option set: every piece of base state that is derived from options, in one place.
    /// </summary>
    /// <param name="options">The options to take effect.</param>
    /// <remarks>
    /// <para>
    /// The constructor and <see cref="Deserialize"/> both route through here so the two cannot drift.
    /// Adopting only part of an option set is worse than adopting none of it: an optimizer built with
    /// configuration A and restored from configuration B would evaluate with B's settings and A's
    /// evaluator, which is a state neither configuration describes. Any future option-derived field
    /// belongs in this method rather than in the constructor, and then it is restored for free.
    /// </para>
    /// <para>
    /// The generator is included because it is derived from <c>Options.Seed</c>. Before this it read
    /// <c>Random = new()</c> on the line ABOVE the <c>Options</c> assignment, so it could not have
    /// honoured a seed even in principle - which left every model-based <c>Optimize(inputData)</c>
    /// run unrepeatable, since <c>RandomlySelectFeatures</c> and <c>InitializeRandomSolution</c>
    /// both draw from here.
    /// </para>
    /// </remarks>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(
        nameof(Options), nameof(Random), nameof(PredictionOptions), nameof(ModelStatsOptions),
        nameof(FitDetector), nameof(FitnessCalculator), nameof(ModelCache))]
    private void ApplyOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        Options = options;
        Random = StartRunSeed();
        PredictionOptions = options.PredictionOptions;
        ModelStatsOptions = options.ModelStatsOptions;
        FitDetector = options.FitDetector;
        FitnessCalculator = options.FitnessCalculator;
        ModelCache = options.ModelCache;
        OwnsModelCache = !options.ModelCacheSuppliedByCaller;
    }

    /// <summary>
    /// Performs the optimization process.
    /// </summary>
    /// <param name="inputData">The input data for the optimization process.</param>
    /// <returns>The result of the optimization process.</returns>
    public abstract OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData);

    /// <summary>
    /// Applies a <see cref="CacheConfig"/> to this optimizer's caches, replacing the model-evaluation
    /// cache with one bounded to the configured capacity + eviction policy (or a disabled pass-through
    /// when <see cref="CacheConfig.Enabled"/> is false). Builder-only plumbing — called once from
    /// <c>AiModelBuilder.BuildPipeline</c> (the facade's <c>ConfigureCaching</c>) before training starts,
    /// not a public user API. Derived optimizers that own additional caches override this and call
    /// <c>base</c> first.
    /// </summary>
    /// <param name="config">The cache configuration to apply (must not be null).</param>
    internal virtual void ApplyCacheConfiguration(CacheConfig config)
    {
        if (config is null) throw new ArgumentNullException(nameof(config));
        ModelCache = new DefaultModelCache<T, TInput, TOutput>(
            config.ModelCacheCapacity, config.OptimizerCacheEvictionPolicy, config.Enabled);
        OwnsModelCache = true;
    }

    /// <summary>
    /// Retrieves cached step data for a given solution.
    /// </summary>
    /// <param name="key">The cache key for the solution.</param>
    /// <returns>The cached step data, if available; otherwise, null.</returns>
    protected OptimizationStepData<T, TInput, TOutput>? GetCachedStepData(string key)
    {
        return ModelCache.GetCachedStepData(key);
    }

    /// <summary>
    /// Caches step data for a given solution.
    /// </summary>
    /// <param name="key">The cache key for the solution.</param>
    /// <param name="stepData">The step data to cache.</param>
    protected void CacheStepData(string key, OptimizationStepData<T, TInput, TOutput> stepData)
    {
        ModelCache.CacheStepData(key, stepData);
    }

    /// <summary>
    /// Adjusts the parameters (weights) of a model.
    /// </summary>
    /// <param name="model">The model whose parameters should be adjusted.</param>
    /// <param name="adjustmentScale">Scale factor for parameter adjustments.</param>
    /// <param name="signFlipProbability">Probability of flipping a parameter's sign.</param>
    /// <remarks>
    /// <b>For Beginners:</b> This is like adjusting the quantities of ingredients in your recipe.
    /// While keeping the same ingredients, you're changing how much of each one you use to
    /// find the perfect balance.
    /// </remarks>
    protected virtual void AdjustModelParameters(
        IFullModel<T, TInput, TOutput> model,
        double adjustmentScale = 0.1,
        double signFlipProbability = 0.05)
    {
        // Get current parameters
        var currentParameters = InterfaceGuard.Parameterizable(model).GetParameters();

        // Create new parameters by applying random adjustments
        var newParameters = AdjustParameters(
            currentParameters,
            adjustmentScale * Options.ExplorationRate,
            signFlipProbability);

        // Apply the new parameters to the model
        var updatedModel = InterfaceGuard.Parameterizable(model).WithParameters(newParameters);
    }

    /// <summary>
    /// Randomly selects a subset of features to use in a model.
    /// </summary>
    /// <param name="totalFeatures">The total number of available features.</param>
    /// <param name="minFeatures">The minimum number of features to select.</param>
    /// <param name="maxFeatures">The maximum number of features to select.</param>
    /// <returns>A list of selected feature indices.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This is like randomly selecting a subset of ingredients from
    /// your pantry to include in your recipe experiment.
    /// </remarks>
    protected virtual List<int> RandomlySelectFeatures(
        int totalFeatures,
        int? minFeatures = null,
        int? maxFeatures = null)
    {
        int min = minFeatures ?? Options.MinimumFeatures;
        // MaximumFeatures = 0 means "use all features" (default behavior)
        int configMax = Options.MaximumFeatures > 0 ? Options.MaximumFeatures : totalFeatures;
        int max = maxFeatures ?? Math.Min(configMax, totalFeatures);

        // The no-selection path must preserve column order. Some optimizers resolve the
        // default 0/0 bounds to totalFeatures/totalFeatures before reaching this helper;
        // randomly enumerating all columns in that case trains against a permutation even
        // though no feature selection was requested.
        if ((Options.MinimumFeatures == 0 && Options.MaximumFeatures == 0)
            || (min >= totalFeatures && max >= totalFeatures))
        {
            return Enumerable.Range(0, totalFeatures).ToList();
        }

        // Ensure min/max values are valid
        min = Math.Max(1, Math.Min(min, totalFeatures));
        max = Math.Min(max, totalFeatures);

        if (min > max)
        {
            max = min;
        }

        var selectedFeatures = new List<int>();
        int numFeatures = Random.Next(min, max + 1);
        if (numFeatures == totalFeatures) return Enumerable.Range(0, totalFeatures).ToList();

        while (selectedFeatures.Count < numFeatures)
        {
            int feature = Random.Next(totalFeatures);
            if (!selectedFeatures.Contains(feature))
            {
                selectedFeatures.Add(feature);
            }
        }

        return selectedFeatures;
    }

    /// <summary>
    /// Checks whether a model uses embedding-based input (Transformers, RNNs with
    /// token input, etc.) and therefore does not support feature selection. Their
    /// "input dimension" is a single token ID, not a feature vector — the optimizer
    /// sees the sequence length as the feature count, producing indices that exceed
    /// the embedding layer's input shape. Used by both <see cref="ApplyFeatureSelection"/>
    /// and <see cref="PrepareAndEvaluateSolution"/> to skip feature selection entirely.
    /// Fixes #1113 / #1121.
    /// </summary>
    protected static bool IsEmbeddingBasedModel(IFullModel<T, TInput, TOutput> model)
    {
        if (model is not NeuralNetworks.NeuralNetworkBase<T> nn)
            return false;

        if (nn.Architecture.TaskType is Enums.NeuralNetworkTaskType.TextGeneration
            or Enums.NeuralNetworkTaskType.SequenceToSequence
            or Enums.NeuralNetworkTaskType.Translation
            or Enums.NeuralNetworkTaskType.TokenClassification)
        {
            return true;
        }

        return nn.Layers.Count > 0
            && (nn.Layers[0] is NeuralNetworks.Layers.EmbeddingLayer<T>
                || nn.Layers[0] is Interfaces.ITokenEmbedding<T>);
    }

    /// <summary>
    /// Determines whether <paramref name="model"/> takes a non-flat (multi-dimensional)
    /// input — i.e. a neural network whose first layer's input shape has rank &gt; 1
    /// (CNN depth×height×width, RNN/GRU/LSTM sequence-length×features, Vision Transformer,
    /// ResNet, etc.). For such models "feature selection" (selecting a subset of input
    /// columns) is meaningless: the optimizer derives feature indices from the flattened
    /// per-sample size, but these models index features against the first axis of their
    /// input shape, and subsetting a spatial/sequence tensor by flat column index would
    /// break the shape contract. Used by <see cref="PrepareAndEvaluateSolutionCore"/> and
    /// <see cref="ApplyFeatureSelection"/> to skip feature selection/subsetting entirely,
    /// generalizing the embedding-only <see cref="IsEmbeddingBasedModel"/> handling. Fixes #1468.
    ///
    /// <para>Also treats <see cref="IRadianceField{T}"/> models (NeRF, GaussianSplatting,
    /// InstantNGP) as non-flat regardless of the first layer's shape rank. Radiance-field
    /// inputs are semantically multi-dimensional (a 3D position + a viewing direction),
    /// but that <c>[N, 6]</c> input tensor gets positionally-encoded into a 1-D feature
    /// vector before the first dense layer — so the shape-rank check alone would fail to
    /// exclude them, feature indices up to 5 (or beyond, after encoding) would reach
    /// <see cref="NeuralNetworkBase{T}.SetActiveFeatureIndices"/>, and it would throw
    /// "Feature index N exceeds the input dimension 1" mid-<c>BuildAsync</c>. Fixes #1826.</para>
    /// </summary>
    protected static bool HasNonFlatNeuralInput(IFullModel<T, TInput, TOutput> model)
    {
        // Radiance-field models are semantically non-flat even when their first dense
        // layer sees a 1-D positionally-encoded vector. Check the interface directly
        // rather than the layer shape; adding a new radiance-field type shouldn't have
        // to re-teach this guard.
        if (model is IRadianceField<T>)
            return true;

        // A waveform is a sequence even when its first layer advertises a flat shape.
        // Never sample its time positions as tabular features or cut the input to those positions.
        if (model is AiDotNet.Audio.AudioNeuralNetworkBase<T> { Layers.Count: > 0 })
            return true;

        return model is NeuralNetworks.NeuralNetworkBase<T> nn
            && nn.Layers.Count > 0
            && nn.Layers[0].GetInputShape() is { Length: > 1 };
    }

    /// <summary>
    /// Applies the selected features to a model.
    /// </summary>
    /// <param name="model">The model to apply feature selection to.</param>
    /// <param name="selectedFeatures">The list of selected feature indices.</param>
    protected virtual void ApplyFeatureSelection(IFullModel<T, TInput, TOutput> model, List<int> selectedFeatures)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        if (selectedFeatures == null || selectedFeatures.Count == 0)
            throw new ArgumentException("At least one feature must be selected.", nameof(selectedFeatures));

        // Embedding-based and multi-dimensional-input models (CNN/RNN/ViT/etc.) don't
        // support feature subsetting — their "feature index" doesn't map to a flat column.
        // Skip applying selection so SetActiveFeatureIndices isn't fed flat indices that
        // exceed the first layer's input-shape axis (#1113 / #1468).
        if (IsEmbeddingBasedModel(model) || HasNonFlatNeuralInput(model))
            return;

        // Direct parameter searches evaluate their current candidate without calling Train.
        if (SkipTrainingInEvaluation && model is AiDotNet.Models.VectorModel<T> vector)
        {
            vector.SelectFeatures(selectedFeatures, retainParameters: true);
            return;
        }

        // Apply features if model supports it
        if (model is IFeatureAware featureAwareModel)
        {
            featureAwareModel.SetActiveFeatureIndices(selectedFeatures);
        }
    }

    /// <summary>
    /// Adjusts a vector of parameters by applying random modifications.
    /// </summary>
    /// <param name="parameters">The original parameters.</param>
    /// <param name="adjustmentScale">Scale factor for parameter adjustments.</param>
    /// <param name="signFlipProbability">Probability of flipping a parameter's sign.</param>
    /// <returns>A new vector with adjusted parameters.</returns>
    protected virtual Vector<T> AdjustParameters(
        Vector<T> parameters,
        double adjustmentScale,
        double signFlipProbability)
    {
        var newParameters = new Vector<T>(parameters.Length);

        for (int i = 0; i < parameters.Length; i++)
        {
            // Generate a random adjustment factor
            double factor = 1.0 + ((Random.NextDouble() * 2.0 - 1.0) * adjustmentScale);

            // Apply the adjustment
            T originalValue = parameters[i];
            T newValue = NumOps.Multiply(originalValue, NumOps.FromDouble(factor));

            // Add some probability of the parameter flipping sign
            if (Random.NextDouble() < signFlipProbability)
            {
                newValue = NumOps.Negate(newValue);
            }

            newParameters[i] = newValue;
        }

        return newParameters;
    }

    /// <summary>
    /// Evaluates a solution, using cached results if available.
    /// </summary>
    /// <param name="solution">The solution to evaluate.</param>
    /// <param name="inputData">The input data for evaluation.</param>
    /// <returns>The evaluation results for the solution.</returns>
    protected virtual OptimizationStepData<T, TInput, TOutput> EvaluateSolution(
        IFullModel<T, TInput, TOutput> solution,
        OptimizationInputData<T, TInput, TOutput> inputData)
    {
        // Several processes agree on every fitness, so none of them may skip the exchange because of its cache.
        string? cacheKey = DataParallel is null ? GenerateCacheKey(solution, inputData) : null;
        var cachedStepData = cacheKey is null ? null : ModelCache.GetCachedStepData(cacheKey);

        if (cachedStepData != null)
        {
            return cachedStepData;
        }

        // #1380 FIX: gradient-based optimizers (Adam et al.) set training
        // mode TRUE for the whole Optimize loop at line 188 of
        // AdamOptimizer.Optimize. Without temporarily flipping to eval
        // mode for the validation/test forward passes inside
        // PrepareAndEvaluateSolution → EvaluateModelDirectly, those
        // forward passes update LayerNorm/BatchNorm running statistics
        // with VALIDATION-SET batch statistics (typically a much smaller
        // dataset than training). The corrupted running stats are then
        // read on the next training forward pass, producing NaN
        // gradients and NaN params.
        // Reproducer: a downstream BuildAsync bisect for #1380
        //   .Optimizer_Optimize_With_Split_Data_Should_Not_NaN (FAILS without this fix)
        //   .Optimizer_Optimize_With_SmallTrain_FullVal_Should_Not_NaN (PASSES — full val = no corruption)
        // Wrap the eval in a SetTrainingMode(false)/(true) try/finally;
        // safe no-op for non-NN models. Solution is a fresh DeepCopy
        // inside PrepareAndEvaluateSolution (line ~528), so flipping
        // training mode on `solution` here propagates to the cached
        // model returned via stepData.Solution.
        // Capture a single NeuralNetworkBase<T> reference for BOTH read and
        // write paths so the IsTrainingMode read and the SetTrainingMode
        // write always target the same runtime type. Today
        // NeuralNetworkBase<T> is the only concrete INeuralNetwork<T>
        // implementer in the repo, so the prior split (cast to INeuralNetwork
        // for write, cast to NeuralNetworkBase for read) hit the same
        // instance — but the future-proof form keeps the read/write paths
        // syntactically aligned regardless of what other implementers ship.
        var nn = solution as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>;
        bool wasTraining = nn?.IsTrainingMode ?? false;
        nn?.SetTrainingMode(false);
        OptimizationStepData<T, TInput, TOutput> stepData;
        try
        {
            stepData = PrepareAndEvaluateSolution(solution, inputData);
        }
        finally
        {
            nn?.SetTrainingMode(wasTraining);
        }
        if (cacheKey is not null) ModelCache.CacheStepData(cacheKey, stepData);

        return stepData;
    }

    /// <summary>
    /// Prepares and evaluates a solution, applying feature selection before checking the cache.
    /// </summary>
    /// <param name="solution">The solution to evaluate.</param>
    /// <param name="inputData">The input data for evaluation.</param>
    /// <returns>The evaluation results for the solution.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method prepares a model with a specific set of features,
    /// checks if we've already trained this exact configuration before, and if not,
    /// trains and evaluates the model with the selected features.
    /// </remarks>
    protected OptimizationStepData<T, TInput, TOutput> PrepareAndEvaluateSolution(
        IFullModel<T, TInput, TOutput> solution,
        OptimizationInputData<T, TInput, TOutput> inputData)
    {
        // #1380 FIX (part 2): EvaluateSolution wraps a SetTrainingMode(false)
        // around its PrepareAndEvaluateSolution call to prevent LayerNorm/
        // BatchNorm running-stats corruption from validation forward passes.
        // But Adam.Optimize calls PrepareAndEvaluateSolution DIRECTLY at
        // line 192 (pre-epoch baseline eval) without going through
        // EvaluateSolution. That direct call also runs Predict on the val
        // set and corrupts running stats. Wrap here as well; safe to nest
        // since SetTrainingMode is idempotent and the EvaluateSolution
        // wrapper restores correctly on the outer scope.
        // Same single-cast pattern as EvaluateSolution above — read/write
        // training mode through ONE NeuralNetworkBase<T> reference so the
        // captured wasTraining bit and the restore call target identical
        // runtime types regardless of future INeuralNetwork<T> implementers.
        var nnGuard = solution as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>;
        bool wasTrainingGuard = nnGuard?.IsTrainingMode ?? false;
        nnGuard?.SetTrainingMode(false);
        try
        {
            if (DataParallel is not { } processes) return PrepareAndEvaluateSolutionCore(solution, inputData);

            processes.SynchronizeBuffers(solution);
            var stepData = PrepareAndEvaluateSolutionCore(solution, inputData);
            stepData.FitnessScore = processes.ShareFitness(stepData.FitnessScore);
            return stepData;
        }
        finally
        {
            nnGuard?.SetTrainingMode(wasTrainingGuard);
        }
    }

    private OptimizationStepData<T, TInput, TOutput> PrepareAndEvaluateSolutionCore(
        IFullModel<T, TInput, TOutput> solution,
        OptimizationInputData<T, TInput, TOutput> inputData)
    {
        // Step 1: Generate feature selection.
        // Models that don't support parameter initialization (NB, decision trees, etc.)
        // learn their structure from ALL features during training. Random feature selection
        // can remove features that are critical for discrimination, causing 50% accuracy.
        //
        // Embedding-based models (Transformers, RNNs with token input) also MUST use all
        // features — their "feature dimension" is the sequence length, and selecting a
        // random subset of token positions breaks the shape contract between input and
        // target. Fixes #1113 / #1121 — affects ALL optimizers via OptimizerBase.
        //
        // Multi-dimensional-input models (CNN/RNN/GRU/LSTM/ViT/ResNet/etc.) are the same
        // case generalized: their input is a spatial/sequence tensor, not a flat feature
        // vector, so column-subset feature selection doesn't apply. They use all features
        // and skip data subsetting entirely (Step 4 below). Fixes #1468.
        int totalFeatures = InputHelper<T, TInput>.GetInputSize(inputData.XTrain);
        // "Non-flat" = the input is a spatial/sequence tensor, so column-subset feature selection doesn't apply.
        // HasNonFlatNeuralInput inspects the first layer's declared input rank, which misses Dense-embedding
        // forecasters (PatchTST/iTransformer start with a Dense patch/variate embedding, so their first-layer
        // rank is 1) even though they consume a rank-3 [batch, seq, features] tensor. Fall back to the ACTUAL
        // input rank so any rank>2 tensor input skips column extraction (which would otherwise index axis 1 of a
        // rank-3 tensor and throw). Matrix inputs and rank-2 tensors are unaffected.
        bool hasNonFlatInput = HasNonFlatNeuralInput(solution)
            || (inputData.XTrain is Tensor<T> nonFlatTensor && nonFlatTensor.Shape.Length > 2);
        List<int> selectedFeaturesIndices;

        if (!InterfaceGuard.Parameterizable(solution).SupportsParameterInitialization
            || IsEmbeddingBasedModel(solution)
            || hasNonFlatInput)
        {
            selectedFeaturesIndices = Enumerable.Range(0, totalFeatures).ToList();
        }
        else
        {
            selectedFeaturesIndices = RandomlySelectFeatures(
                totalFeatures, Options.MinimumFeatures, Options.MaximumFeatures);
            if (DataParallel is { } processes) selectedFeaturesIndices = processes.ShareIndices(selectedFeaturesIndices);
        }

        // Step 2: Apply feature selection to the model BEFORE we check the cache.
        // Rank-3+ tensor inputs were already classified as non-flat above, but
        // ApplyFeatureSelection can only inspect the first layer's declared
        // shape. Dense-first sequence forecasters therefore slipped through and
        // received flat per-sample indices (0..sequenceLength-1) as though they
        // were tabular columns. Keep the actual-input-rank decision consistent
        // for both model masking and data slicing.
        // Selecting every feature asks nothing of the model, so a model that cannot select is only refused a real choice.
        // A model still narrowed by an earlier step is told, so that it uses every feature again.
        if (!hasNonFlatInput
            && (!IsIdentitySelection(selectedFeaturesIndices, totalFeatures) || HasNarrowedFeatures(solution, totalFeatures)))
        {
            ApplyFeatureSelection(solution, selectedFeaturesIndices);
        }

        // Step 3: Generate cache key based on the selected features and check cache
        string? cacheKey = DataParallel is null ? GenerateCacheKey(solution, inputData) : null;
        var cachedStepData = cacheKey is null ? null : ModelCache.GetCachedStepData(cacheKey);

        if (cachedStepData != null)
        {
            return cachedStepData;
        }

        // Step 4: Apply feature selection to input data.
        // Multi-dimensional-input models train on the FULL input: flat column indices don't
        // map to a spatial/sequence tensor's feature axis (GetColumnVectors/SelectFeatures
        // index axis 1, but totalFeatures is the flattened per-sample size), so subsetting
        // would throw or corrupt the shape. The indices stay the flat identity range, which
        // AiModelResult treats as a no-op at predict time. Fixes #1468.
        TInput XTrainSubset, XValSubset, XTestSubset;
        if (hasNonFlatInput || IsIdentitySelection(selectedFeaturesIndices, totalFeatures))
        {
            // Every feature, in order: the subsets are the inputs themselves. A copy here duplicated the training,
            // validation and test sets every epoch. Evaluation and training only read them, so sharing is safe.
            XTrainSubset = inputData.XTrain;
            XValSubset = inputData.XValidation;
            XTestSubset = inputData.XTest;
        }
        else
        {
            XTrainSubset = OptimizerHelper<T, TInput, TOutput>.SelectFeatures(
                inputData.XTrain, selectedFeaturesIndices);
            XValSubset = OptimizerHelper<T, TInput, TOutput>.SelectFeatures(
                inputData.XValidation, selectedFeaturesIndices);
            XTestSubset = OptimizerHelper<T, TInput, TOutput>.SelectFeatures(
                inputData.XTest, selectedFeaturesIndices);
        }

        // Step 5: Create input data with selected features
        var subsetInputData = new OptimizationInputData<T, TInput, TOutput>
        {
            XTrain = XTrainSubset,
            YTrain = inputData.YTrain,
            XValidation = XValSubset,
            YValidation = inputData.YValidation,
            XTest = XTestSubset,
            YTest = inputData.YTest
        };

        // Step 6: Create evaluation input
        var input = new ModelEvaluationInput<T, TInput, TOutput>
        {
            Model = solution,
            InputData = subsetInputData
        };

        // Step 7: Train and evaluate.
        // On the first call, always train (SkipTrainingInEvaluation is false initially).
        // After the first training, gradient-based optimizers skip Train() because they
        // update parameters via UpdateSolution() — re-training would overwrite those.
        // The epochs of a network only have to be compared: the statistics of all sets are computed once, for the
        // solution the run returns (see CompleteEvaluation).
        bool scoreOnly = SkipTrainingInEvaluation && this is IGradientBasedOptimizer<T, TInput, TOutput>
            && solution is NeuralNetworks.NeuralNetworkBase<T>;
        var (currentFitnessScore, fitDetectionResult, evaluationData) =
            TrainAndEvaluateSolution(input, skipTraining: SkipTrainingInEvaluation, scoreOnly: scoreOnly, trainsItself: false);

        // After first successful train+evaluate, enable skip for subsequent calls
        OnInitialTrainingCompleted();

        FitnessList.Add(currentFitnessScore);

        // Step 8: Create and store step data
        // Now trained, so the snapshot is of the trained state.
        var stepData = new OptimizationStepData<T, TInput, TOutput>(
            SnapshotSolution(solution), XTrainSubset, XValSubset, XTestSubset)
        {
            SelectedFeatureIndices = new List<int>(selectedFeaturesIndices),
            FitnessScore = currentFitnessScore,
            FitDetectionResult = fitDetectionResult,
            EvaluationData = evaluationData
        };

        // Step 9: Cache the results
        if (!hasNonFlatInput)
        {
            // The column vectors are read only for the step an optimizer reports; build them then.
            var trainingInput = inputData.XTrain;
            int[] columns = [.. selectedFeaturesIndices];
            stepData.SetSelectedFeaturesFactory(
                () => ModelHelper<T, TInput, TOutput>.GetColumnVectors(trainingInput, columns));
        }

        if (cacheKey is not null) ModelCache.CacheStepData(cacheKey, stepData);

        return stepData;
    }

    private static bool HasNarrowedFeatures(IFullModel<T, TInput, TOutput> model, int totalFeatures)
    {
        if (model is not IFeatureAware featureAware) return false;
        int active = featureAware.GetActiveFeatureIndices().Count();
        return active > 0 && active < totalFeatures;
    }

    private static bool IsIdentitySelection(List<int> selected, int totalFeatures)
    {
        if (selected.Count != totalFeatures) return false;
        for (int i = 0; i < selected.Count; i++)
            if (selected[i] != i) return false;
        return true;
    }

    /// <summary>
    /// Evaluates a solution using the fit detector and fitness calculator.
    /// </summary>
    /// <param name="input">The input data for model evaluation.</param>
    /// <returns>A tuple containing the fitness score, fit detection result, and evaluation data.</returns>
    private (T CurrentFitnessScore, FitDetectorResult<T> FitDetectionResult, ModelEvaluationData<T, TInput, TOutput> EvaluationData)
        TrainAndEvaluateSolution(
            ModelEvaluationInput<T, TInput, TOutput> input, bool skipTraining = false, bool scoreOnly = false,
            bool trainsItself = true)
    {
        // Skip training when the optimizer has already updated parameters externally
        // (e.g., gradient-based optimizers use UpdateSolution to set parameters directly).
        // Training is still needed when feature selection changed the input subset,
        // since closed-form models must re-solve with the new feature combination.
        if (!skipTraining)
        {
            input.Model?.Train(input.InputData.XTrain, input.InputData.YTrain);
        }

        if (TrainsOnNonPredictInputs(input.Model))
        {
            // The training samples are not Predict inputs (a stage trained on frame pairs), so prediction statistics
            // are undefined: the model is scored by its own training objective alone.
            _scoresLoss = false;
            if (!TryTrainingObjectiveFitness(input, out var objectiveOnlyFitness))
                throw new InvalidOperationException(
                    "The model trains on inputs Predict does not take, but its training objective cannot be evaluated on tensor data.");
            _scoreIsNegated = FitnessCalculator.IsHigherScoreBetter;
            _scoredOnValidation = ScoresValidation(input.InputData);
            var objectiveOnlyFit = new FitDetectorResult<T>();
            objectiveOnlyFit.Recommendations.Add(
                "The training inputs are not prediction inputs, so the fit was judged by the model's training objective "
                + "rather than by prediction statistics.");
            if (ScoresHeldOutSplitOnTrainingData(input.InputData) is { } objectiveOnlyNotice)
                objectiveOnlyFit.Recommendations.Add(objectiveOnlyNotice);
            return (objectiveOnlyFitness, objectiveOnlyFit, new ModelEvaluationData<T, TInput, TOutput>());
        }

        if (scoreOnly)
        {
            // The score of an epoch needs the scored set alone: no predictions of the training and test sets.
            var scoredFit = new FitDetectorResult<T>();
            if (ScoresHeldOutSplitOnTrainingData(input.InputData) is { } scoredNotice)
                scoredFit.Recommendations.Add(scoredNotice);
            if (TryLossScore(input, trainsItself, scoredFit, out var epochScore))
                return (epochScore, scoredFit, new ModelEvaluationData<T, TInput, TOutput> { IsScoreOnly = true });
            // A calculator that names no set may read any of them.
            bool readsOneSet = FitnessCalculator is IPreferredDataSetFitnessCalculator<T, TInput, TOutput>;
            return (FitnessCalculator.CalculateFitnessScore(EvaluateModelDirectly(input, scoredSetOnly: readsOneSet)),
                scoredFit, new ModelEvaluationData<T, TInput, TOutput> { IsScoreOnly = true });
        }

        // Evaluate the model using inline evaluation
        var evaluationData = EvaluateModelDirectly(input);
        var fitDetectionResult = FitDetector.DetectFit(evaluationData);
        if (ScoresHeldOutSplitOnTrainingData(input.InputData) is { } notice)
            fitDetectionResult.Recommendations.Add(notice);
        var currentFitnessScore = FitnessCalculator.CalculateFitnessScore(evaluationData);
        if (TryLossScore(input, trainsItself: false, fitDetectionResult, out var lossScore)) currentFitnessScore = lossScore;

        return (currentFitnessScore, fitDetectionResult, evaluationData);
    }

    /// <summary>Adds the statistics of every set to a step that was only scored.</summary>
    private void CompleteEvaluation(
        OptimizationStepData<T, TInput, TOutput> step, IFullModel<T, TInput, TOutput> model,
        OptimizationInputData<T, TInput, TOutput> data)
    {
        if (!step.EvaluationData.IsScoreOnly) return;

        var network = model as NeuralNetworks.NeuralNetworkBase<T>;
        bool wasTraining = network?.IsTrainingMode ?? false;
        network?.SetTrainingMode(false);
        try
        {
            var evaluation = EvaluateModelDirectly(new ModelEvaluationInput<T, TInput, TOutput>
            {
                Model = model,
                InputData = new OptimizationInputData<T, TInput, TOutput>
                {
                    XTrain = step.XTrainSubset, YTrain = data.YTrain,
                    XValidation = step.XValSubset, YValidation = data.YValidation,
                    XTest = step.XTestSubset, YTest = data.YTest
                },
                PredictionTypeOverride = PredictionTypeInference.InferFromTargets<T, TOutput>(data.YTrain)
            });
            var fit = FitDetector.DetectFit(evaluation);
            fit.Recommendations.AddRange(step.FitDetectionResult.Recommendations);
            step.EvaluationData = evaluation;
            step.FitDetectionResult = fit;
        }
        finally
        {
            network?.SetTrainingMode(wasTraining);
        }
    }

    /// <summary>Scores the model by its own objective or its loss where one of them decides.</summary>
    private bool TryLossScore(
        ModelEvaluationInput<T, TInput, TOutput> input, bool trainsItself, FitDetectorResult<T> fit, out T score)
    {
        _scoresLoss = false;
        _scoreIsNegated = false;
        _scoredOnValidation = ScoresValidation(input.InputData);
        if (TryTrainingObjectiveFitness(input, out score))
        {
            _scoreIsNegated = FitnessCalculator.IsHigherScoreBetter;
            return true;
        }

        if (!TryLossFitness(input.Model, input.InputData, trainsItself, fit, out score)) return false;
        _scoresLoss = true;
        _scoreIsNegated = true;
        return true;
    }

    // Whether the current scores are a network's loss, and whether they are a loss with its sign turned because the
    // fitness calculator counts higher as better.
    private bool _scoresLoss;
    private bool _scoreIsNegated;

    // Whether the current scores come from validation samples rather than from the data trained on.
    private bool _scoredOnValidation;

    private bool ScoresValidation(OptimizationInputData<T, TInput, TOutput> data)
        => HasSamples(data.XValidation)
            && FitnessCalculator is not IPreferredDataSetFitnessCalculator<T, TInput, TOutput>
            {
                PreferredDataSetType: not Enums.DataSetType.Validation
            };

    /// <summary>Whether this run tracked mini-batch training loss instead of evaluating the returned model.</summary>
    private protected bool ScoredTrainingBatches { get; set; }

    /// <summary>Whether the options' user chose no fitness calculator.</summary>
    private bool UsesDefaultFitness => FitnessCalculator is DefaultFitnessCalculator<T, TInput, TOutput>;

    /// <summary>The loss this optimizer minimizes when it trains <paramref name="network"/>.</summary>
    private protected virtual ILossFunction<T> TrainingLossOf(NeuralNetworks.NeuralNetworkBase<T> network)
        => network.DefaultLossFunction;

    /// <summary>
    /// The default fitness of a neural network: its loss on the validation set (the training set when that is empty),
    /// negated because the default calculator counts higher as better.
    /// </summary>
    /// <remarks>
    /// R-squared compares class scores with labels as if both were measurements, so it could prefer an epoch before the
    /// network had learned anything, and it is 0 for every epoch when the targets are class indices.
    /// </remarks>
    /// <param name="model">The model to score.</param>
    /// <param name="data">The data splits.</param>
    /// <param name="trainsItself">Whether the model's own <c>Train</c> takes the steps, on the model's own loss.</param>
    /// <param name="fit">Told when the loss cannot be computed, which leaves the calculator's score.</param>
    /// <param name="fitness">The negated loss.</param>
    private bool TryLossFitness(
        IFullModel<T, TInput, TOutput>? model, OptimizationInputData<T, TInput, TOutput> data, bool trainsItself,
        FitDetectorResult<T> fit, out T fitness)
    {
        fitness = NumOps.Zero;
        if (!UsesDefaultFitness) return false;
        while (model is DistributedTraining.IShardedModel<T, TInput, TOutput> sharded) model = sharded.WrappedModel;
        bool validates = HasSamples(data.XValidation);
        if (model is not NeuralNetworks.NeuralNetworkBase<T> network
            || (validates ? data.XValidation : data.XTrain) is not Tensor<T> { Length: > 0 } input
            || (validates ? data.YValidation : data.YTrain) is not Tensor<T> target)
        {
            return false;
        }

        try
        {
            var loss = trainsItself ? network.DefaultLossFunction : TrainingLossOf(network);
            fitness = NumOps.Negate(MeanHeldOutLoss(network, loss, input, target));
            return true;
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or NotSupportedException)
        {
            fit.Recommendations.Add(
                "The model's loss on this data could not be computed, so the epochs were compared by R-squared: "
                + ex.Message);
            return false;
        }
    }

    // A target per token also matches input.Shape[0]. Only split when every matching
    // input layout agrees that axis zero represents independent samples.
    internal static bool DeclaresLeadingBatch(Type modelType, int rank)
    {
        bool matched = false;
        foreach (var layout in ShapeInference.InputLayouts(modelType))
        {
            var axes = layout.AxesForRank(rank);
            if (axes is null) continue;
            if (axes.Length == 0 || axes[0] != AiDotNet.Enums.TensorAxis.Batch) return false;
            matched = true;
        }
        return matched;
    }

    // Whether the rows of the input are samples that can be scored apart. The model's declared axes decide where it has
    // any for this rank; most models declare none, and for them the rule of training batches and predictions decides.
    // The nodes of a graph are never apart.
    private static bool SplitsByRow(NeuralNetworks.NeuralNetworkBase<T> network, Tensor<T> input)
    {
        if (input.Rank < 2 || network.IsOneSample(input) || network.Layers.Any(layer => layer is IGraphConvolutionLayer<T>)) return false;
        var type = network.GetType();
        return !ShapeInference.InputLayouts(type).Any(layout => layout.AxesForRank(input.Rank) is not null)
            || DeclaresLeadingBatch(type, input.Rank);
    }

    // The loss in chunks of EvaluationBatchSize rows, as predictions are made, so its memory is that of one chunk.
    internal T MeanHeldOutLoss(
        NeuralNetworks.NeuralNetworkBase<T> network, ILossFunction<T> loss, Tensor<T> input, Tensor<T> target)
    {
        int rows = SplitsByRow(network, input) ? input.Shape[0] : 1;
        bool splits = rows > 1 && target.Rank > 0 && target.Shape[0] == rows;
        while (true)
        {
            int chunk = Math.Max(1, Math.Min(EvaluationBatchSize, _heldOutRows));
            try
            {
                return splits && rows > chunk
                    ? MeanHeldOutLoss(network, loss, input, target, rows, chunk)
                    : network.EvaluateHeldOutLoss(input, target, loss);
            }
            catch (OutOfMemoryException) when (splits && Math.Min(rows, chunk) > 1)
            {
                _heldOutRows = Math.Min(rows, chunk) / 2;
            }
        }
    }

    // The most rows of held-out data that fitted in memory at once.
    private int _heldOutRows = int.MaxValue;

    // A loss that reports what its mean divides by is summed chunk by chunk, so outputs over a large vocabulary are never
    // held together. For any other loss the outputs are collected and scored once.
    internal T MeanHeldOutLoss(
        NeuralNetworks.NeuralNetworkBase<T> network, ILossFunction<T> loss, Tensor<T> input, Tensor<T> target, int rows, int chunk)
    {
        double sum = 0.0;
        long weight = 0;
        for (int start = 0; start < rows; start += chunk)
        {
            int[] indices = Enumerable.Range(start, Math.Min(chunk, rows - start)).ToArray();
            var batchTarget = InputHelper<T, Tensor<T>>.GetBatch(target, indices);
            using var reduction = LossFunctions.MeanReductionCapture<T>.Begin();
            T part = network.EvaluateHeldOutLoss(InputHelper<T, Tensor<T>>.GetBatch(input, indices), batchTarget, loss);

            // Terms the model adds belong to the forward of the whole set.
            if (network.HeldOutLossHasOwnTerms) return network.EvaluateHeldOutLoss(input, target, loss);

            // Use the layout of this forward. An ignored target contributes neither
            // a loss nor a unit to the denominator, even in an entirely masked chunk.
            if (reduction.Captured is not { } record || !ReferenceEquals(record.Loss, loss)
                || record.Loss.CountMeanReductionElements(batchTarget, record.Layout) is not long count)
            {
                T whole = network.EvaluateHeldOutLoss(input, target, loss, chunk);
                return network.HeldOutLossHasOwnTerms ? network.EvaluateHeldOutLoss(input, target, loss) : whole;
            }
            if (count == 0) continue;
            sum += NumOps.ToDouble(part) * count;
            weight += count;
        }

        return weight == 0 ? NumOps.Zero : NumOps.FromDouble(sum / weight);
    }

    /// <summary>Turns a loss into a score in the direction of the fitness calculator.</summary>
    private protected T ScoreOfLoss(T loss)
    {
        _scoresLoss = true;
        _scoredOnValidation = false;
        _scoreIsNegated = FitnessCalculator.IsHigherScoreBetter;
        return _scoreIsNegated ? NumOps.Negate(loss) : loss;
    }

    /// <summary>Says that the run's scores come from elsewhere than this class's evaluation, so none is a turned loss.</summary>
    private protected void TakeScoresAsTheyAre()
    {
        _scoresLoss = false;
        _scoreIsNegated = false;
    }

    /// <summary>The loss behind a score that is a negated loss, or else the score itself.</summary>
    private protected T LossOrScore(T score) => _scoreIsNegated ? NumOps.Negate(score) : score;

    /// <summary>
    /// What a finished run is judged by, lower being better: the score of the fitness calculator the user chose, else the
    /// loss. Mini-batch scores may describe an earlier epoch, so a search must measure the returned solution.
    /// False when neither a usable score nor the data to measure one are available.
    /// </summary>
    internal bool TryGetRunError(OptimizationResult<T, TInput, TOutput> result, out T error,
        OptimizationInputData<T, TInput, TOutput>? trialData = null)
    {
        if (ScoredTrainingBatches)
        {
            error = NumOps.Zero;
            if (trialData is null || result.BestSolution is not { } returned) return false;
            var input = new ModelEvaluationInput<T, TInput, TOutput> { Model = returned, InputData = trialData };
            var network = returned as NeuralNetworks.NeuralNetworkBase<T>;
            bool wasTraining = network?.IsTrainingMode ?? false;
            network?.SetTrainingMode(false);
            try
            {
                if (!TryTrainingObjectiveFitness(input, out T score))
                {
                    if (UsesDefaultFitness)
                    {
                        if (!TryLossFitness(returned, trialData, trainsItself: false, new FitDetectorResult<T>(), out score))
                            return false;
                        error = NumOps.Negate(score);
                        return true;
                    }

                    bool oneSet = FitnessCalculator is IPreferredDataSetFitnessCalculator<T, TInput, TOutput>;
                    score = FitnessCalculator.CalculateFitnessScore(EvaluateModelDirectly(input, scoredSetOnly: oneSet));
                }
                error = FitnessCalculator.IsHigherScoreBetter ? NumOps.Negate(score) : score;
                return true;
            }
            finally
            {
                network?.SetTrainingMode(wasTraining);
            }
        }

        bool chosen = !UsesDefaultFitness;
        if (!chosen && !_scoreIsNegated && PredictsClassLabels(result.BestSolution))
        {
            // The default score of a classifier is its accuracy; what is judged is the share of wrong labels.
            error = NumOps.Subtract(NumOps.One, result.BestFitnessScore);
            return true;
        }

        error = _scoreIsNegated || (chosen && FitnessCalculator.IsHigherScoreBetter)
            ? NumOps.Negate(result.BestFitnessScore)
            : result.BestFitnessScore;
        return chosen || _scoreIsNegated;
    }

    /// <summary>The calculator's score of predictions made elsewhere, whichever of the data sets it reads.</summary>
    internal T ScorePredictions(
        IFitnessCalculator<T, TInput, TOutput> calculator, IFullModel<T, TInput, TOutput> model,
        TInput inputs, TOutput targets, TOutput predictions)
    {
        targets = PredictionTargetOf(model, targets);
        var stats = SurvivalStats.TryScore(model, inputs, targets, predictions)
            ?? StatsOfPredictions(inputs, targets, predictions, PredictionTypeInference.InferFromTargets<T, TOutput>(targets),
                // A calculator that reads the targets and predictions themselves still scores them.
                withoutPairs: "The predictions do not match the targets value by value, for example class scores against " +
                    "class indices, so these statistics cannot be calculated. Choose a fitness calculator that compares such " +
                    "outputs, or give the targets the shape of the predictions.");
        stats.HoldsClassLabels = PredictsClassLabels(model);
        return calculator.CalculateFitnessScore(new ModelEvaluationData<T, TInput, TOutput>
        {
            TrainingSet = stats,
            ValidationSet = stats,
            TestSet = stats,
        });
    }

    /// <summary>Whether the predictions of the model are class labels, which are right or wrong but not near.</summary>
    internal static bool PredictsClassLabels(IFullModel<T, TInput, TOutput>? model)
    {
        while (model is DistributedTraining.IShardedModel<T, TInput, TOutput> sharded) model = sharded.WrappedModel;
        return model is IClassifier<T>;
    }

    /// <summary>Scores with <paramref name="calculator"/> until the returned action puts the previous one back.</summary>
    internal virtual Action UseFitnessCalculator(IFitnessCalculator<T, TInput, TOutput> calculator)
    {
        var previous = FitnessCalculator;
        var previousOption = Options.FitnessCalculator;
        Options.FitnessCalculator = calculator;
        FitnessCalculator = calculator;
        return () =>
        {
            Options.FitnessCalculator = previousOption;
            FitnessCalculator = previous;
        };
    }

    /// <summary>
    /// The fitness of a model whose training objective is not supervised prediction (a self-supervised, denoising or
    /// multi-task objective): its own objective on the dataset the fitness calculator scores (its
    /// <see cref="IPreferredDataSetFitnessCalculator{T, TInput, TOutput}.PreferredDataSetType"/>, validation by default,
    /// falling back to training data when that split is empty, as <see cref="EvaluateModelDirectly"/> does), oriented
    /// for <see cref="FitnessCalculator"/>.
    /// </summary>
    /// <remarks>
    /// Such a model ignores the supplied targets (GloVe regresses on co-occurrence counts it builds from the input), so
    /// scoring its predictions against them ranks epochs by how close the outputs are to placeholder targets, not by how
    /// well the model fits; the best-epoch choice, early stopping and convergence then follow the wrong signal.
    /// </remarks>
    private bool TryTrainingObjectiveFitness(ModelEvaluationInput<T, TInput, TOutput> input, out T fitness)
    {
        fitness = NumOps.Zero;
        if (input.Model is not ITrainingObjectiveProvider<T> provider
            || (provider.TrainingObjectiveKind == TrainingObjectiveKind.Supervised && !TrainsOnNonPredictInputs(input.Model)))
            return false;

        // Score the same split the fitness calculator would: held-out model selection must not silently follow the
        // training objective.
        var data = input.InputData;
        var preferred = FitnessCalculator is IPreferredDataSetFitnessCalculator<T, TInput, TOutput> pds
            ? pds.PreferredDataSetType
            : Enums.DataSetType.Validation;
        TInput xSelected = data.XTrain;
        TOutput ySelected = data.YTrain;
        if (preferred == Enums.DataSetType.Validation
            && HasSamples(data.XValidation))
        {
            xSelected = data.XValidation;
            ySelected = data.YValidation;
        }
        else if (preferred == Enums.DataSetType.Testing
            && HasSamples(data.XTest))
        {
            xSelected = data.XTest;
            ySelected = data.YTest;
        }

        if (xSelected is not Tensor<T> x || ySelected is not Tensor<T> y)
            return false;

        double evalScale = data.XTrain is Tensor<T> xTrain && !ReferenceEquals(xTrain, x) && x.Length > 0 && xTrain.Length > 0
            ? (double)xTrain.Length / x.Length
            : 1.0;

        var nn = input.Model as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>;
        bool wasTraining = nn?.IsTrainingMode ?? false;
        nn?.SetTrainingMode(false);
        using System.IDisposable? evalScaleScope = evalScale != 1.0
            ? AiDotNet.NeuralNetworks.NeuralNetworkBase<T>.ScopeEvaluationCorpusScale(evalScale)
            : null;
        try
        {
            T objective = provider.EvaluateTrainingObjective(x, provider.ResolveTrainingTarget(x, y));
            fitness = FitnessCalculator.IsHigherScoreBetter ? NumOps.Negate(objective) : objective;
            return true;
        }
        finally
        {
            nn?.SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// Whether the model declares (<see cref="ITrainingInputContract"/>) that its training samples are not inputs to
    /// <c>Predict</c> and can score itself through <see cref="ITrainingObjectiveProvider{T}"/> instead.
    /// </summary>
    private static bool TrainsOnNonPredictInputs(IFullModel<T, TInput, TOutput>? model)
        => model is ITrainingInputContract contract && !contract.TrainsOnPredictInputs
            && model is ITrainingObjectiveProvider<T>;

    // The training targets do not change between epochs, so their prediction type is inferred once per target object
    // rather than re-scanning every label each epoch.
    private object? _predictionTypeTargets;
    private PredictionType _predictionTypeForTargets;

    /// <summary>
    /// Whether a validation or test partition holds any sample to score.
    /// </summary>
    /// <remarks>
    /// The sample count is the batch axis. The input size counts features, so an empty partition of a dataset too small
    /// for every split (the splitter gives training priority) still reported a positive size and was scored as if it
    /// held rows; the fallbacks below exist to score on the training data instead.
    /// </remarks>
    private static bool HasSamples(TInput partition)
        => partition is not null
            && InputHelper<T, TInput>.GetBatchSize(partition) > 0
            && InputHelper<T, TInput>.GetInputSize(partition) > 0;

    /// <summary>
    /// The notice the fit detection result carries when the split the fitness calculator scores (validation by default)
    /// has no samples, so the fitness, the best-solution choice and early stopping were judged on the training data; null
    /// when the scored split holds samples.
    /// </summary>
    /// <remarks>
    /// The fallback keeps a dataset too small for every partition trainable, but a score on the training data cannot
    /// detect overfitting, so the user is told through the result's recommendations rather than left to read a training
    /// score as a held-out one.
    /// </remarks>
    private string? ScoresHeldOutSplitOnTrainingData(OptimizationInputData<T, TInput, TOutput> data)
    {
        var preferred = FitnessCalculator is IPreferredDataSetFitnessCalculator<T, TInput, TOutput> pds
            ? pds.PreferredDataSetType
            : Enums.DataSetType.Validation;
        string? split = preferred switch
        {
            Enums.DataSetType.Validation when !HasSamples(data.XValidation) => "validation",
            Enums.DataSetType.Testing when !HasSamples(data.XTest) => "test",
            _ => null,
        };
        return split is null
            ? null
            : $"The {split} set has no samples, so fitness, best-model selection and early stopping were judged on the "
              + "training data, which cannot detect overfitting. Provide more data or a larger "
              + $"{split} split for a held-out score.";
    }

    private PredictionType InferPredictionTypeOnce(TOutput targets)
    {
        if (targets is not null && ReferenceEquals(targets, _predictionTypeTargets)) return _predictionTypeForTargets;
        var inferred = PredictionTypeInference.InferFromTargets<T, TOutput>(targets);
        _predictionTypeTargets = targets;
        _predictionTypeForTargets = inferred;
        return inferred;
    }

    /// <summary>
    /// Directly evaluates a model without external evaluator dependency.
    /// </summary>
    private ModelEvaluationData<T, TInput, TOutput> EvaluateModelDirectly(
        ModelEvaluationInput<T, TInput, TOutput> input, bool scoredSetOnly = false)
    {
        var model = input.Model;
        var inputData = input.InputData;
        var predictionType = input.PredictionTypeOverride
            ?? InferPredictionTypeOnce(inputData.YTrain);

        // Only compute stats for the dataset the fitness calculator actually uses.
        // Computing all 3 datasets every epoch (Predict + ErrorStats + PredictionStats each)
        // was the dominant cost — 2/3 of the work was wasted.
        //
        // Probe for the optional IPreferredDataSetFitnessCalculator extension instead of
        // requiring it on the base IFitnessCalculator interface, so external calculators
        // that pre-date this perf work continue to compile and run. Calculators that don't
        // opt in fall back to validation — the historical default before this optimization.
        var preferred = FitnessCalculator is IPreferredDataSetFitnessCalculator<T, TInput, TOutput> pds
            ? pds.PreferredDataSetType
            : Enums.DataSetType.Validation;

        DataSetStats<T, TInput, TOutput>? trainingSet = null;
        DataSetStats<T, TInput, TOutput>? validationSet = null;
        DataSetStats<T, TInput, TOutput>? testSet = null;
        // Track which dataset was actually scored against so we can correctly populate
        // the slot the FitnessCalculator reads from (and avoid silently scoring against
        // an Empty dataset when a fallback fires).
        Enums.DataSetType actualPreferred = preferred;

        // Always compute the preferred dataset (with full stats) — this is what the
        // FitnessCalculator scores against.
        switch (preferred)
        {
            case Enums.DataSetType.Training:
                trainingSet = CalculateDataSetStatsForOptimizer(model, inputData.XTrain, inputData.YTrain, predictionType);
                break;
            case Enums.DataSetType.Validation:
                if (HasSamples(inputData.XValidation))
                {
                    validationSet = CalculateDataSetStatsForOptimizer(model, inputData.XValidation, inputData.YValidation, predictionType);
                }
                else
                {
                    // Fallback: training data fills the validation slot too. This keeps
                    // the FitnessCalculator (which reads PreferredDataSetType=Validation)
                    // from scoring against an empty stats object.
                    trainingSet = CalculateDataSetStatsForOptimizer(model, inputData.XTrain, inputData.YTrain, predictionType);
                    validationSet = trainingSet;
                    actualPreferred = Enums.DataSetType.Training;
                }
                break;
            case Enums.DataSetType.Testing:
                if (HasSamples(inputData.XTest))
                {
                    testSet = CalculateDataSetStatsForOptimizer(model, inputData.XTest, inputData.YTest, predictionType);
                }
                else
                {
                    // Same fallback rationale as the Validation branch above.
                    trainingSet = CalculateDataSetStatsForOptimizer(model, inputData.XTrain, inputData.YTrain, predictionType);
                    testSet = trainingSet;
                    actualPreferred = Enums.DataSetType.Training;
                }
                break;
            default:
                trainingSet = CalculateDataSetStatsForOptimizer(model, inputData.XTrain, inputData.YTrain, predictionType);
                break;
        }

        // Lightweight R²-only stats for the non-preferred datasets, so FitDetector
        // (which reads TrainingSet/ValidationSet/TestSet PredictionStats.R2) gets accurate
        // overfitting/underfitting signals without paying the cost of full stats
        // construction (learning curves, confidence intervals, etc.) for every dataset
        // on every epoch. The FitnessCalculator still scores only against the
        // fully-computed preferred dataset.
        if (trainingSet is null && !scoredSetOnly)
            trainingSet = CalculateR2OnlyStatsForOptimizer(model, inputData.XTrain, inputData.YTrain, predictionType);
        if (validationSet is null && !scoredSetOnly && HasSamples(inputData.XValidation))
            validationSet = CalculateR2OnlyStatsForOptimizer(model, inputData.XValidation, inputData.YValidation, predictionType);
        if (testSet is null && !scoredSetOnly && HasSamples(inputData.XTest))
            testSet = CalculateR2OnlyStatsForOptimizer(model, inputData.XTest, inputData.YTest, predictionType);

        // For model stats calculation, prefer whichever full set was computed
        // (validation, then training, then test).
        var statsForModelCalc = (actualPreferred == Enums.DataSetType.Validation ? validationSet : null)
            ?? (actualPreferred == Enums.DataSetType.Testing ? testSet : null)
            ?? trainingSet ?? validationSet ?? testSet
            ?? new DataSetStats<T, TInput, TOutput>();

        return new ModelEvaluationData<T, TInput, TOutput>
        {
            TrainingSet = trainingSet ?? new DataSetStats<T, TInput, TOutput>(),
            ValidationSet = validationSet ?? new DataSetStats<T, TInput, TOutput>(),
            TestSet = testSet ?? new DataSetStats<T, TInput, TOutput>(),
            ModelStats = TryCalculateModelStatsForOptimizer(
                model, statsForModelCalc.Features, statsForModelCalc.Actual, statsForModelCalc.Predicted, input.PreprocessingInfo)
        };
    }

    /// <summary>
    /// Routes the evaluator's <c>model.Predict(X)</c> through
    /// <see cref="NeuralBatchHelper.PredictMaybeBatched{T,TInput,TOutput}"/>
    /// at the optimizer's <see cref="EvaluationBatchSize"/> chunk size,
    /// so the per-epoch full-dataset forward inside
    /// <c>EvaluateModelDirectly</c> is bounded for neural-network models
    /// while staying identical for all other model types.
    /// </summary>
    private TOutput PredictForEvaluation(
        IFullModel<T, TInput, TOutput> model,
        TInput X)
        => NeuralBatchHelper.PredictMaybeBatched(model, X, EvaluationBatchSize);

    /// <summary>
    /// Lightweight stats helper: computes R² only (the metric FitDetector reads) for a
    /// dataset, skipping the expensive PredictionStats / ErrorStats / BasicStats
    /// construction. The Predict call still happens because R² requires per-sample
    /// predictions, but the heavier per-sample metric calculations are skipped.
    /// </summary>
    private DataSetStats<T, TInput, TOutput> CalculateR2OnlyStatsForOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        TInput X,
        TOutput y,
        PredictionType predictionType)
    {
        if (model is null)
        {
            return new DataSetStats<T, TInput, TOutput>
            {
                ErrorStats = ErrorStats<T>.Empty(),
                ActualBasicStats = BasicStats<T>.Empty(),
                PredictedBasicStats = BasicStats<T>.Empty(),
                PredictionStats = PredictionStats<T>.Empty(),
                IsDataProvided = true
            };
        }

        y = PredictionTargetOf(model, y);
        var predictions = PredictForEvaluation(model, X);
        // This split does not drive fitness. Keep the candidate scores, but count pairs only on demand.
        if (SurvivalStats.TryScore(model, X, y, predictions, deferConcordance: true) is { } survivalSet)
        {
            return survivalSet;
        }


        // First-class multi-output (n×H) regression: score by uniform-average R² instead of collapsing to a
        // single vector (which is meaningless for an n×H target and which ConvertToVector cannot even flatten).
        var multiOutputR2 = TryCalculateMultiOutputRegressionStats(X, y, predictions, predictionType, r2Only: true);
        if (multiOutputR2 is not null)
        {
            return multiOutputR2;
        }

        // R2 only reads the two vectors, so dense outputs are read in place rather than copied every epoch.
        if (!TryGetAlignedVectorsForOptimizer(y, predictions, predictionType, out var actual, out var predicted, readOnly: true))
        {
            return new DataSetStats<T, TInput, TOutput>
            {
                ErrorStats = ErrorStats<T>.Empty(),
                ActualBasicStats = BasicStats<T>.Empty(),
                PredictedBasicStats = BasicStats<T>.Empty(),
                PredictionStats = PredictionStats<T>.Empty(),
                Predicted = predictions,
                Features = X,
                Actual = y,
                IsDataProvided = true
            };
        }

        // R² = 1 - SS_res / SS_tot. Computed inline to avoid the cost of constructing
        // a full PredictionStats (which would also compute MAE, RMSE, learning curves,
        // confidence intervals, etc. that nothing in the FitDetector path consumes).
        // Both sums in double: in Half each passes 65504 on modest data, and inf / inf made R^2 NaN.
        double ssRes = 0.0;
        double ssTot = 0.0;
        if (actual.Length > 0)
        {
            var engine = Engine;
            T meanActual = NumOps.Divide(engine.Sum(actual), NumOps.FromDouble(actual.Length));
            if (NumOps.IsInfinity(meanActual))
            {
                // A Half sum of targets past 65504 is infinite where their mean is not, and an infinite mean made
                // ssTot infinite and R^2 exactly 1: sum the targets as doubles instead.
                meanActual = NumOps.FromDouble(engine.TensorSum(actual.AsTensor().Cast<double>()) / actual.Length);
            }
            if (actual is Vector<float> actualFloat && predicted is Vector<float> predictedFloat)
            {
                (ssRes, ssTot) = SumsOfSquaredResiduals(actualFloat.AsSpan(), predictedFloat.AsSpan(), NumOps.ToDouble(meanActual));
            }
            else
            {
                ssRes = TensorReductionHelper.SumOfSquaresAsDouble(engine, engine.Subtract(actual, predicted).AsTensor());
                ssTot = TensorReductionHelper.SumOfSquaresAsDouble(engine, engine.TensorSubtractScalar(actual.AsTensor(), meanActual));
            }
        }
        T r2 = ssTot == 0.0
            ? NumOps.Zero
            : NumOps.FromDouble(1.0 - ssRes / ssTot);

        return new DataSetStats<T, TInput, TOutput>
        {
            ErrorStats = ErrorStats<T>.Empty(),
            ActualBasicStats = BasicStats<T>.Empty(),
            PredictedBasicStats = BasicStats<T>.Empty(),
            PredictionStats = PredictionStats<T>.WithR2Only(r2),
            Predicted = predictions,
            Features = X,
            Actual = y,
            IsDataProvided = true
        };
    }

    // Sum((a - p)^2) and Sum((a - mean)^2) in one pass, in double, without the two difference tensors the engine
    // subtractions would allocate on every evaluation.
    private static (double Residual, double Total) SumsOfSquaredResiduals(ReadOnlySpan<float> actual, ReadOnlySpan<float> predicted, double mean)
    {
        double residual = 0.0, total = 0.0;
        for (int i = 0; i < actual.Length; i++)
        {
            double r = (double)actual[i] - predicted[i], d = actual[i] - mean;
            residual += r * r;
            total += d * d;
        }
        return (residual, total);
    }

    private DataSetStats<T, TInput, TOutput> CalculateDataSetStatsForOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        TInput X,
        TOutput y,
        PredictionType predictionType)
    {
        if (model == null)
        {
            return new DataSetStats<T, TInput, TOutput>
            {
                ErrorStats = ErrorStats<T>.Empty(),
                ActualBasicStats = BasicStats<T>.Empty(),
                PredictedBasicStats = BasicStats<T>.Empty(),
                PredictionStats = PredictionStats<T>.Empty(),
                IsDataProvided = true
            };
        }

        y = PredictionTargetOf(model, y);
        var predictions = PredictForEvaluation(model, X);
        if (SurvivalStats.TryScore(model, X, y, predictions) is { } survivalSet)
        {
            return survivalSet;
        }

        var stats = StatsOfPredictions(X, y, predictions, predictionType);
        stats.HoldsClassLabels = PredictsClassLabels(model);
        return stats;
    }

    /// <summary>
    /// All statistics of a finished result. The scoring of a training step calculates only R² for the datasets it does
    /// not select by, and the other values were reported as zero. They are built from the stored predictions, without
    /// running the model again, and each is calculated when it is first read.
    /// </summary>
    private DataSetStats<T, TInput, TOutput> CompleteStatistics(
        DataSetStats<T, TInput, TOutput> stats, PredictionType predictionType)
        => stats.SurvivalStats is null && stats.PredictionStats.HoldsOnlyR2
            ? StatsOfPredictions(stats.Features, stats.Actual, stats.Predicted, predictionType)
            : stats;

    // withoutPairs: why there are no scores when predictions and targets do not pair up; null leaves empty statistics.
    private DataSetStats<T, TInput, TOutput> StatsOfPredictions(
        TInput X, TOutput y, TOutput predictions, PredictionType predictionType, string? withoutPairs = null)
    {
        var inputSize = InputHelper<T, TInput>.GetInputSize(X);

        // First-class multi-output (n×H) regression: uniform-average R² + pooled error stats (see helper).
        var multiOutputStats = TryCalculateMultiOutputRegressionStats(X, y, predictions, predictionType, r2Only: false);
        if (multiOutputStats is not null)
        {
            return multiOutputStats;
        }

        if (!TryGetAlignedVectorsForOptimizer(y, predictions, predictionType, out var actual, out var predicted))
        {
            return new DataSetStats<T, TInput, TOutput>
            {
                NoScoreReason = withoutPairs,
                ErrorStats = ErrorStats<T>.Empty(),
                ActualBasicStats = BasicStats<T>.Empty(),
                PredictedBasicStats = BasicStats<T>.Empty(),
                PredictionStats = PredictionStats<T>.Empty(),
                Predicted = predictions,
                Features = X,
                Actual = y,
                IsDataProvided = true
            };
        }

        return new DataSetStats<T, TInput, TOutput>
        {
            ErrorStats = new ErrorStats<T>(new ErrorStatsInputs<T>
            {
                Actual = actual,
                Predicted = predicted,
                FeatureCount = inputSize,
                PredictionType = predictionType
            }),
            ActualBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = actual }),
            PredictedBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = predicted }),
            PredictionStats = new PredictionStats<T>(new PredictionStatsInputs<T>
            {
                Actual = actual,
                Predicted = predicted,
                NumberOfParameters = inputSize,
                ConfidenceLevel = PredictionOptions.ConfidenceLevel,
                LearningCurveSteps = PredictionOptions.LearningCurveSteps,
                PredictionType = predictionType
            }),
            Predicted = predictions,
            Features = X,
            Actual = y,
            IsDataProvided = true
        };
    }

    /// <summary>
    /// First-class evaluation for a multi-output (n×H) REGRESSION target. The generic single-vector path
    /// (<see cref="TryGetAlignedVectorsForOptimizer"/>) collapses TOutput to one <see cref="Vector{T}"/>, which is
    /// meaningless for an n×H target — and for a <see cref="Matrix{T}"/> it cannot flatten at all, so a correctly
    /// trained multi-output model scores as garbage and loses selection to the default untrained model. This scores
    /// by the INDUSTRY-STANDARD uniform-average R² (the mean of the per-column R², i.e. scikit-learn's
    /// <c>multioutput='uniform_average'</c>) as the selection signal, plus pooled error stats over the flattened
    /// residuals. Returns <c>null</c> for anything that is not a genuine (&gt;1 column) regression matrix, so every
    /// existing single-output and classification path is left completely untouched.
    /// </summary>
    private DataSetStats<T, TInput, TOutput>? TryCalculateMultiOutputRegressionStats(
        TInput X, TOutput y, TOutput predictions, PredictionType predictionType, bool r2Only)
    {
        if (predictionType != PredictionType.Regression
            || y is not Matrix<T> actualMatrix
            || predictions is not Matrix<T> predictedMatrix
            || actualMatrix.Columns <= 1
            || actualMatrix.Rows != predictedMatrix.Rows
            || actualMatrix.Columns != predictedMatrix.Columns)
        {
            return null;
        }

        int rows = actualMatrix.Rows;
        int cols = actualMatrix.Columns;

        // Uniform-average R²: per-column R² = 1 - SS_res/SS_tot (0 where SS_tot = 0), then the mean across columns.
        var engine = Engine;
        int[] shape = { rows, cols };
        int[] rowAxis = { 0 };
        var actualFlat = actualMatrix.ToRowVector();
        var predictedFlat = predictedMatrix.ToRowVector();
        var a = engine.Reshape(actualFlat.AsTensor(), shape);
        var p = engine.Reshape(predictedFlat.AsTensor(), shape);

        var columnMean = rows > 0
            ? engine.TensorDivideScalar(engine.ReduceSum(a, rowAxis), NumOps.FromDouble(rows))
            : new Tensor<T>(new[] { cols });
        var ones = new Vector<T>(rows);
        ones.Fill(NumOps.One);
        var centered = engine.TensorSubtract(a, engine.TensorOuter(ones.AsTensor(), columnMean));
        var residual = engine.TensorSubtract(a, p);
        var ssRes = engine.ReduceSum(engine.TensorMultiply(residual, residual), rowAxis);
        var ssTot = engine.ReduceSum(engine.TensorMultiply(centered, centered), rowAxis);

        var zeroTotal = engine.TensorEquals(ssTot, NumOps.Zero);
        var zeros = new Tensor<T>(new[] { cols });
        var safeTotal = engine.TensorWhere(zeroTotal, engine.TensorAddScalar(zeros, NumOps.One), ssTot);
        var columnR2 = engine.TensorWhere(
            zeroTotal,
            zeros,
            engine.TensorAddScalar(engine.TensorNegate(engine.TensorDivide(ssRes, safeTotal)), NumOps.One));
        T sumR2 = engine.TensorSum(columnR2);

        T meanR2 = cols > 0 ? NumOps.Divide(sumR2, NumOps.FromDouble(cols)) : NumOps.Zero;

        if (r2Only)
        {
            return new DataSetStats<T, TInput, TOutput>
            {
                ErrorStats = ErrorStats<T>.Empty(),
                ActualBasicStats = BasicStats<T>.Empty(),
                PredictedBasicStats = BasicStats<T>.Empty(),
                PredictionStats = PredictionStats<T>.WithR2Only(meanR2),
                Predicted = predictions,
                Features = X,
                Actual = y,
                IsDataProvided = true
            };
        }

        // Full path: pooled error stats over the flattened (row-major) residuals, with the uniform-average R² as
        // the authoritative selection signal (RSquaredFitnessCalculator, the default, reads PredictionStats.R2).
        var inputSize = InputHelper<T, TInput>.GetInputSize(X);
        return new DataSetStats<T, TInput, TOutput>
        {
            ErrorStats = new ErrorStats<T>(new ErrorStatsInputs<T>
            {
                Actual = actualFlat,
                Predicted = predictedFlat,
                FeatureCount = inputSize,
                PredictionType = predictionType
            }),
            ActualBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = actualFlat }),
            PredictedBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = predictedFlat }),
            // Full stats over the flattened residuals, but seeded with the uniform-average R² (the
            // authoritative selection signal) rather than the pooled R² — so AdjustedR², intervals,
            // correlations and the learning curve are populated on the preferred dataset too (#1793).
            PredictionStats = PredictionStats<T>.WithFullStatsAndSeededR2(new PredictionStatsInputs<T>
            {
                Actual = actualFlat,
                Predicted = predictedFlat,
                NumberOfParameters = inputSize,
                ConfidenceLevel = PredictionOptions.ConfidenceLevel,
                LearningCurveSteps = PredictionOptions.LearningCurveSteps,
                PredictionType = predictionType
            }, meanR2),
            Predicted = predictions,
            Features = X,
            Actual = y,
            IsDataProvided = true
        };
    }

    // A vector over a dense output's own storage, for a caller that only reads it; otherwise a converted copy.
    private static Vector<T> ReadOnlyVectorOf(TOutput values)
    {
        if (values is Tensor<T> tensor && tensor.IsContiguous && tensor.StorageOffset == 0 && !tensor.IsSparse
            && tensor.Length > 0)
            return (tensor.Rank == 1 ? tensor : tensor.Reshape([tensor.Length])).AsVector();
        return ConversionsHelper.ConvertToVector<T, TOutput>(values);
    }

    /// <summary>The part of a target that <paramref name="model"/>'s predictions are scored against
    /// (<see cref="IPredictionTargetProjection{T}"/>); the target itself for other models.</summary>
    private static TOutput PredictionTargetOf(IFullModel<T, TInput, TOutput>? model, TOutput y)
        => model is IPredictionTargetProjection<T> projection && y is Tensor<T> target
            ? (TOutput)(object)projection.PredictionTarget(target)
            : y;

    private static bool TryGetAlignedVectorsForOptimizer(
        TOutput actualOutput,
        TOutput predictedOutput,
        PredictionType predictionType,
        out Vector<T> actual,
        out Vector<T> predicted,
        bool readOnly = false)
    {
        actual = Vector<T>.Empty();
        predicted = Vector<T>.Empty();

        try
        {
            actual = readOnly ? ReadOnlyVectorOf(actualOutput) : ConversionsHelper.ConvertToVector<T, TOutput>(actualOutput);
            predicted = readOnly ? ReadOnlyVectorOf(predictedOutput) : ConversionsHelper.ConvertToVector<T, TOutput>(predictedOutput);

            if (actual.Length == predicted.Length)
            {
                return true;
            }
        }
        catch (InvalidOperationException) { }
        catch (ArgumentException) { }
        catch (NotSupportedException) { }

        return false;
    }

    private static ModelStats<T, TInput, TOutput> TryCalculateModelStatsForOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        TInput xForStatistics,
        TOutput actual,
        TOutput predicted,
        Preprocessing.PreprocessingInfo<T, TInput, TOutput>? preprocessingInfo)
    {
        try
        {
            return new ModelStats<T, TInput, TOutput>(new ModelStatsInputs<T, TInput, TOutput>
            {
                XMatrix = xForStatistics,
                FeatureCount = InputHelper<T, TInput>.GetInputSize(xForStatistics),
                Actual = actual,
                Predicted = predicted,
                Model = model
            });
        }
        catch (InvalidOperationException) { return ModelStats<T, TInput, TOutput>.Empty(); }
        catch (ArgumentException) { return ModelStats<T, TInput, TOutput>.Empty(); }
        catch (NotSupportedException) { return ModelStats<T, TInput, TOutput>.Empty(); }
        catch (ArithmeticException) { return ModelStats<T, TInput, TOutput>.Empty(); }
        catch (IndexOutOfRangeException) { return ModelStats<T, TInput, TOutput>.Empty(); }
    }

    /// <summary>
    /// Calculates the loss for a given solution.
    /// </summary>
    /// <param name="solution">The solution to evaluate.</param>
    /// <param name="inputData">The input data for evaluation.</param>
    /// <returns>The calculated loss value.</returns>
    protected virtual T CalculateLoss(
        IFullModel<T, TInput, TOutput> solution,
        OptimizationInputData<T, TInput, TOutput> inputData)
    {
        var stepData = EvaluateSolution(solution, inputData);
        // A model scored by its training objective has no prediction statistics to recompute a score from.
        if (TrainsOnNonPredictInputs(solution)) return stepData.FitnessScore;
        CompleteEvaluation(stepData, solution, inputData);
        return FitnessCalculator.CalculateFitnessScore(stepData.EvaluationData);
    }

    /// <summary>
    /// Called as an optimization run builds its result: releases what only the run itself needed. The base drops the
    /// run's targets (also so a later run that reuses the target object infers its prediction type afresh) and its
    /// best-solution reference.
    /// </summary>
    private protected virtual void ReleaseRunScratch()
    {
        _predictionTypeTargets = null;
        BestSolutionReference = null;
    }

    /// <summary>
    /// Creates a new optimization result based on the best step data found during optimization.
    /// </summary>
    /// <param name="bestStepData">The data from the best optimization step.</param>
    /// <param name="input">The original input data used for optimization.</param>
    /// <returns>A structured optimization result containing all relevant information.</returns>
    /// <remarks>
    /// <para>
    /// This method packages all the optimization results into a single structured object that can be returned to the caller.
    /// It includes the best solution found, its fitness score, training metrics, validation metrics, and test metrics.
    /// </para>
    /// <para><b>For Beginners:</b> Think of this method as packaging up all the results from your optimization process
    /// into one neat container.
    /// 
    /// It's like finishing a science experiment and organizing all your findings into a clear report:
    /// - It includes the best solution found
    /// - It shows how well that solution performed (fitness score)
    /// - It contains detailed statistics about how the solution performed on different datasets
    /// - It records other important information like selected features and iteration count
    /// 
    /// This makes it easy for you or other code to work with the results.
    /// </para>
    /// </remarks>
    protected OptimizationResult<T, TInput, TOutput> CreateOptimizationResult(OptimizationStepData<T, TInput, TOutput> bestStepData, OptimizationInputData<T, TInput, TOutput> input)
    {
        ReleaseRunScratch();
        RestoreRunSettings();
        // Single-trajectory contract (Adam, SGD, RMSProp, etc.): the working
        // solution IS the user's model — already trained in place by the
        // optimizer's per-iteration UpdateSolution. ReferenceEquals returns
        // true and the writeback below is a no-op.
        //
        // Population/structural-training contract (PSO, GA, CMAES, Bayesian,
        // DE, SimulatedAnnealing, etc.): bestStepData.Solution is the best
        // individual — a Clone with its own trained parameters. The user's
        // model reference (RequireModel) is unchanged. To honor the
        // PyTorch-style "model you passed in is the model you get back,
        // trained" contract, copy the best individual's parameters back
        // into the user's model and use the user's reference as
        // BestSolution.
        var userModel = RequireModel();
        var bestSolutionForResult = bestStepData.Solution;
        if (!ReferenceEquals(bestSolutionForResult, userModel))
        {
            var userParameterizable = InterfaceGuard.TryParameterizable(userModel);
            var bestParameterizable = InterfaceGuard.TryParameterizable(bestSolutionForResult);
            if (userParameterizable is not null
                && bestParameterizable is not null
                && bestParameterizable.ParameterCount > 0)
            {
                // Lazy-init NN case: user's model has ParameterCount=0 (no
                // forward pass yet). The best individual has fully-materialized
                // parameters. SetParameters on a lazy-init NN should grow the
                // parameter vector to match. NeuralNetworkBase.UpdateParameters
                // handles this via right-sizing. If the user's model already
                // has a different (non-zero) param count, sizes must match
                // exactly — otherwise this is a structural mismatch (e.g.,
                // GA evolved a different architecture) and we leave the best
                // individual as-is.
                if (userParameterizable.ParameterCount == 0
                    || userParameterizable.ParameterCount == bestParameterizable.ParameterCount)
                {
                    try
                    {
                        AiDotNet.Models.Parameters.ParameterTransfer.Copy(bestParameterizable, userParameterizable);
                        bestSolutionForResult = userModel;
                    }
                    catch (ArgumentException)
                    {
                        // Size mismatch after lazy-init growth attempt — fall
                        // back to returning the trained clone unchanged.
                        // Caller still gets a working trained model via
                        // result.Model, just not the same instance as their
                        // ConfigureModel reference.
                    }
                }
            }
        }

        CompleteEvaluation(bestStepData, bestSolutionForResult, input);

        // ReleaseRunScratch already retired the run's targets. Do not cache them again.
        var finalPredictionType = PredictionTypeInference.InferFromTargets<T, TOutput>(input.YTrain);
        var training = CompleteStatistics(bestStepData.EvaluationData.TrainingSet, finalPredictionType);
        var validation = CompleteStatistics(bestStepData.EvaluationData.ValidationSet, finalPredictionType);
        var test = CompleteStatistics(bestStepData.EvaluationData.TestSet, finalPredictionType);

        return OptimizerHelper<T, TInput, TOutput>.CreateOptimizationResult(
            bestSolutionForResult,
            bestStepData.FitnessScore,
            FitnessList,
            bestStepData.SelectedFeatures,
            new OptimizationResult<T, TInput, TOutput>.DatasetResult
            {
                X = bestStepData.XTrainSubset,
                Y = input.YTrain,
                Predictions = bestStepData.EvaluationData.TrainingSet.Predicted,
                ErrorStats = training.ErrorStats,
                ActualBasicStats = training.ActualBasicStats,
                PredictedBasicStats = training.PredictedBasicStats,
                PredictionStats = training.PredictionStats,
                SurvivalStats = training.SurvivalStats
            },
            new OptimizationResult<T, TInput, TOutput>.DatasetResult
            {
                X = bestStepData.XValSubset,
                Y = input.YValidation,
                Predictions = bestStepData.EvaluationData.ValidationSet.Predicted,
                ErrorStats = validation.ErrorStats,
                ActualBasicStats = validation.ActualBasicStats,
                PredictedBasicStats = validation.PredictedBasicStats,
                PredictionStats = validation.PredictionStats,
                SurvivalStats = validation.SurvivalStats
            },
            new OptimizationResult<T, TInput, TOutput>.DatasetResult
            {
                X = bestStepData.XTestSubset,
                Y = input.YTest,
                Predictions = bestStepData.EvaluationData.TestSet.Predicted,
                ErrorStats = test.ErrorStats,
                ActualBasicStats = test.ActualBasicStats,
                PredictedBasicStats = test.PredictedBasicStats,
                PredictionStats = test.PredictionStats,
                SurvivalStats = test.SurvivalStats
            },
            bestStepData.FitDetectionResult,
            IterationHistoryList.Count,
            bestStepData.SelectedFeatureIndices
        );
    }

    /// <summary>
    /// Applies feature selection to a model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method selects a subset of features to be used by the model, potentially
    /// improving its performance by focusing on the most relevant data dimensions.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like deciding which ingredients to include in your recipe. Some ingredients
    /// might not be necessary or might even make the dish worse, so you're experimenting
    /// with different combinations to find which ones are truly important.
    /// </para>
    /// </remarks>
    /// <param name="model">The model to apply feature selection to.</param>
    /// <param name="totalFeatures">The total number of available features.</param>
    protected virtual void ApplyFeatureSelection(IFullModel<T, TInput, TOutput> model, int totalFeatures)
    {
        // Randomly select features
        var selectedFeatures = RandomlySelectFeatures(
            totalFeatures,
            Options.MinimumFeatures,
            Options.MaximumFeatures);

        // Apply the selected features to the model using the base class method
        ApplyFeatureSelection(model, selectedFeatures);
    }

    /// <summary>
    /// Creates a potential solution based on the optimization mode.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method creates a new model variant by either selecting features, adjusting parameters,
    /// or both, depending on the optimization mode.
    /// </para>
    /// <para><b>For Beginners:</b> This is like creating a new version of the recipe. Depending on what you're focusing on,
    /// you might change which ingredients you use, how much of each ingredient you add,
    /// or both aspects at once.
    /// </para>
    /// </remarks>
    /// <param name="xTrain">Training data used to determine data dimensions.</param>
    /// <returns>A new potential solution (model variant).</returns>
    protected virtual IFullModel<T, TInput, TOutput> CreateSolution(TInput xTrain)
    {
        // Create a deep copy of the model to avoid modifying the original
        var solution = RequireModel().DeepCopy();

        // Return the deep copy - subclasses can override to add custom solution creation logic
        return solution;
    }

    /// <summary>
    /// Generates a cache key for the given solution and input data.
    /// </summary>
    /// <param name="solution">The solution model.</param>
    /// <param name="inputData">The optimization input data.</param>
    /// <returns>A unique cache key string.</returns>
    protected virtual string GenerateCacheKey(IFullModel<T, TInput, TOutput> solution, OptimizationInputData<T, TInput, TOutput> inputData)
    {
        // Models that don't support parameter initialization (time series, density-based clustering)
        // may not have parameters before training — use type name + hash code as fallback.
        if (!InterfaceGuard.Parameterizable(solution).SupportsParameterInitialization)
        {
            return $"{solution.GetType().Name}_{solution.GetHashCode()}";
        }

        // Content-based hash from actual parameter values.
        // Vector<T>.GetHashCode() returns the default object hash (memory address),
        // which changes every time UpdateSolution creates a new model via WithParameters().
        // This caused the cache to ALWAYS miss, making model.Train() run every epoch
        // even when parameters hadn't changed — 1000x redundant training for closed-form models.
        //
        // Collision-resistance note: an earlier version hashed only 3 sampled parameters
        // (first/middle/last). That made it trivial for two genuinely-different parameter
        // vectors to collide, causing the cache to return STALE evaluation results for a
        // different solution (silent correctness bug flagged in PR review). We now hash
        // every parameter via a stable rolling hash. Cost is O(n) but n is typically
        // a few thousand floats, and the alternative (always re-training) is orders of
        // magnitude more expensive than the hash itself.
        var parameterizable = InterfaceGuard.Parameterizable(solution);
        unchecked
        {
            // FNV-1a-style rolling hash over all parameters: each new value is mixed
            // multiplicatively, so transposing two values changes the hash. Length is
            // folded in at the end to disambiguate same-prefix vectors of different sizes.
            const int fnvOffsetBasis = unchecked((int)2166136261);
            const int fnvPrime = 16777619;
            int hash = fnvOffsetBasis;
            long len = 0;
            // Hashing, not arithmetic: each element's own hash code, read straight from the backing span.
            var comparer = EqualityComparer<T>.Default;
#if !AIDN_LEGACY_TFM
            // The key is computed every epoch. A model on the chunk contract exposes its parameters as views of its own
            // storage, in exactly the order GetParameters concatenates them, so hashing them in place gives the same key
            // without copying every parameter into a fresh vector (two activation-sized copies per epoch for a network:
            // each layer's, then the network's).
            if (Models.Parameters.ParameterTransfer.UsesChunkContract(parameterizable))
            {
                foreach (var chunk in parameterizable.GetParameterChunks())
                {
                    if (chunk is null || chunk.Length == 0) continue;
                    using var chunkKeep = new Tensors.LinearAlgebra.KeepAliveScope(chunk);
                    foreach (T value in chunk.AsSpanUnmarked())
                    {
                        hash = (hash ^ (value is null ? 0 : comparer.GetHashCode(value))) * fnvPrime;
                    }
                    len += chunk.Length;
                }
            }
            else
#endif
            {
                var parameters = parameterizable.GetParameters();
                foreach (T value in parameters.AsSpan())
                {
                    hash = (hash ^ (value is null ? 0 : comparer.GetHashCode(value))) * fnvPrime;
                }
                len = parameters.Length;
            }
            hash = (hash ^ (int)len) * fnvPrime;

            // Fold the model's active feature indices into the key, since two
            // identical parameter vectors evaluated against different feature subsets
            // produce different evaluation results — using the same cache key would
            // serve a stale entry. Falls back to no-op when the model isn't
            // IFeatureAware (e.g., dense models that consume all input features).
            if (solution is IFeatureAware featureAware)
            {
                var indices = featureAware.GetActiveFeatureIndices();
                if (indices is not null)
                {
                    foreach (int idx in indices)
                    {
                        hash = (hash ^ idx) * fnvPrime;
                    }
                }
            }

            return $"{solution.GetType().Name}_{hash}";
        }
    }

    /// <summary>
    /// Compares the current model result with the best result found so far and updates the best result if the current one is better.
    /// </summary>
    /// <param name="currentResult">The most recent model result.</param>
    /// <param name="bestResult">The best model result found so far, passed by reference so it can be updated.</param>
    /// <remarks>
    /// <para>
    /// This method compares fitness scores between the current and best results using the fitness calculator.
    /// If the current result has a better fitness score, all properties of the best result are updated
    /// with the values from the current result.
    /// </para>
    /// <para><b>For Beginners:</b> This method is like keeping track of a high score in a game.
    ///
    /// When you get a new score (currentResult), it checks:
    /// - Is this score better than the previous best score?
    /// - If yes, it updates the high score (bestResult) with this new score
    /// - It also saves all the details about how that high score was achieved
    ///
    /// The "ref" keyword means it directly updates the bestResult that was passed in,
    /// so the caller immediately sees the updated values.
    /// </para>
    /// </remarks>
    private void UpdateAndApplyBestSolution(ModelResult<T, TInput, TOutput> currentResult, ref ModelResult<T, TInput, TOutput> bestResult)
    {
        if (FitnessCalculator.IsBetterFitness(currentResult.Fitness, bestResult.Fitness))
        {
            _bestChanged = true;
            bestResult.Solution = currentResult.Solution;
            bestResult.Fitness = currentResult.Fitness;
            bestResult.FitDetectionResult = currentResult.FitDetectionResult;
            bestResult.EvaluationData = currentResult.EvaluationData;
            bestResult.SelectedFeatures = currentResult.SelectedFeatures;
            bestResult.SelectedFeatureIndices = currentResult.SelectedFeatureIndices;
        }
    }

    /// <summary>
    /// The independent copy of <paramref name="solution"/> an evaluation stores in its step data (and so in the model
    /// cache and, if it wins, as the best solution) while the live solution keeps training.
    /// </summary>
    /// <remarks>
    /// A fresh <see cref="IFullModel{T, TInput, TOutput}.DeepCopy"/> here. Population optimizers keep it: their step
    /// data can live in a population outside the cache, where a reused snapshot would be overwritten under them.
    /// <see cref="GradientBasedOptimizerBase{T, TInput, TOutput}"/> follows one trajectory and reuses snapshots the cache
    /// has evicted.
    /// </remarks>
    private protected virtual IFullModel<T, TInput, TOutput> SnapshotSolution(IFullModel<T, TInput, TOutput> solution)
        => solution.DeepCopy();

    /// <summary>The solution <see cref="UpdateBestSolution"/> last recorded as best, so it is never reused.</summary>
    private protected IFullModel<T, TInput, TOutput>? BestSolutionReference { get; private set; }

    /// <summary>
    /// Updates the best step data if the current step data has a better solution.
    /// </summary>
    /// <param name="currentStepData">The current optimization step data.</param>
    /// <param name="bestStepData">The best optimization step data found so far, passed by reference to be updated.</param>
    /// <remarks>
    /// <para>
    /// This method wraps the current and best step data in ModelResult objects and calls UpdateAndApplyBestSolution
    /// to determine if the current step data is better. If it is, the bestStepData reference is updated with values
    /// from the current step data.
    /// </para>
    /// <para><b>For Beginners:</b> This method compares two sets of optimization results to keep the better one.
    /// 
    /// Think of it like a talent competition:
    /// - You have a current contestant (currentStepData)
    /// - You have the current champion (bestStepData)
    /// - This method compares them to see who performs better
    /// - If the contestant wins, they become the new champion
    /// 
    /// This is a key part of optimization - always keeping track of the best solution found so far.
    /// </para>
    /// </remarks>
    /// <summary>Set by <see cref="RestartBestSolutionTracking"/>: the next evaluated step becomes the best outright.</summary>
    private bool _restartBestSolution;

    // Whether the best solution changed since the last recorded iteration.
    private bool _bestChanged;

    /// <summary>
    /// For a loop whose best solution is always the model as it is now: the current epoch is the one returned.
    /// </summary>
    private protected void ReturnCurrentEpoch() => _bestChanged = true;

    /// <summary>The epoch, counted from 1, of the solution the last run returns; null when none was recorded.</summary>
    internal int? ReturnedEpoch { get; private set; }

    /// <summary>Why early stopping ended the last run, or null when it did not.</summary>
    internal string? EarlyStopReason { get; set; }

    /// <summary>
    /// Makes the next evaluated step the best solution regardless of earlier ones, so best-epoch tracking starts over.
    /// Structured pruning calls this after its last pruning: a snapshot from before it is a different (unpruned)
    /// network, so only steps after it compete for best.
    /// </summary>
    internal void RestartBestSolutionTracking()
    {
        _restartBestSolution = true;
        RestartRefusedNonFiniteCandidate = false;
    }

    /// <summary>
    /// True when a restart <see cref="RestartBestSolutionTracking"/> asked for is still pending because every step
    /// evaluated since had a non-finite fitness: the recorded best is from before the restart, and no finite candidate
    /// replaced it.
    /// </summary>
    internal bool RestartRefusedNonFiniteCandidate { get; private set; }

    /// <summary>Drops a pending restart and its state (a new training run starts its own tracking).</summary>
    internal void ClearBestSolutionRestart()
    {
        _restartBestSolution = false;
        RestartRefusedNonFiniteCandidate = false;
    }

    protected void UpdateBestSolution(OptimizationStepData<T, TInput, TOutput> currentStepData, ref OptimizationStepData<T, TInput, TOutput> bestStepData)
    {
        try
        {
            UpdateBestSolutionCore(currentStepData, ref bestStepData);
        }
        finally
        {
            BestSolutionReference = bestStepData.Solution;
        }
    }

    private void UpdateBestSolutionCore(OptimizationStepData<T, TInput, TOutput> currentStepData, ref OptimizationStepData<T, TInput, TOutput> bestStepData)
    {
        // Stash the CURRENT step's fitness so the per-epoch progress callback can report the
        // live loss (which may be diverging / NaN) rather than the monotonic best-so-far
        // fitness that UpdateIterationHistoryAndCheckEarlyStopping otherwise receives. Gradient
        // optimizers call this exactly once per epoch with the freshly evaluated step, giving
        // the callback (and any health monitor) an accurate divergence signal. Guarded so this
        // is a strict no-op when no progress observer is attached (zero behaviour change on the
        // default training paths). An optimizer that evaluates multiple candidates per iteration overwrites
        // this on each call, so the value consumed once per iteration in
        // UpdateIterationHistoryAndCheckEarlyStopping is the LAST candidate stashed that iteration (the
        // consumer then resets the stash so it can't go stale across iterations); the seam is designed for
        // the once-per-epoch gradient optimizers described above.
        if (_epochProgressCallback is not null)
        {
            _lastObservedFitness = currentStepData.FitnessScore;
            _hasObservedFitness = true;
            _observedEvaluation = currentStepData.EvaluationData;
        }

        // If bestStepData has never been set by a real evaluation, always accept the
        // first real result. This prevents a bug where the default FitnessScore of 0 is
        // considered "better" than real evaluations by fitness calculators that treat
        // lower scores as better.
        //
        // The uninitialized signal is "no solution recorded yet" (Solution is null until
        // the first accept below sets it). It must NOT key off SelectedFeatures.Count == 0:
        // multi-dimensional-input models (CNN/RNN/etc.) legitimately produce an empty
        // SelectedFeatures list (feature subsetting doesn't apply — #1468), so a Count==0
        // sentinel would treat every such step as uninitialized and overwrite a real best
        // without a fitness comparison whenever the score is 0.
        // Captured as a local and tested inline (not via an intermediate bool) so the
        // compiler narrows it to non-null past this guard for the bestResult build below.
        // Accept the first real evaluation unconditionally when the best slot is either
        // unset (Solution null) OR still the throwaway placeholder from the parameterless
        // OptimizationStepData ctor (default model + FitnessScore 0). Without the placeholder
        // check, a real evaluation whose score can't beat the placeholder's 0 — an
        // error-minimizing fitness, or a NaN/zero score produced under heavy parallel
        // contention — would never replace it, leaking the throwaway default model out as the
        // optimization result (observed as a Transformer build returning a 3-layer default
        // NeuralNetwork only under parallel test execution).
        var bestSolution = bestStepData.Solution;
        // A restart takes the next FINITE step: a diverged step never replaces a recorded best, so the restart stays
        // pending and the comparison below keeps the current best (a non-finite score never wins it).
        // With RestoreBestModel off, a gradient optimizer returns its last finite epoch instead.
        if (bestSolution is null || bestStepData.IsUninitializedPlaceholder
            || (_restartBestSolution || !Options.RestoreBestModel && this is IGradientBasedOptimizer<T, TInput, TOutput>)
                && IsFiniteFitness(currentStepData.FitnessScore))
        {
            _bestChanged = true;
            _restartBestSolution = false;
            RestartRefusedNonFiniteCandidate = false;
            bestStepData.Solution = currentStepData.Solution;
            bestStepData.FitnessScore = currentStepData.FitnessScore;
            bestStepData.FitDetectionResult = currentStepData.FitDetectionResult;
            bestStepData.EvaluationData = currentStepData.EvaluationData;
            bestStepData.CopySelectedFeaturesFrom(currentStepData);
            bestStepData.SelectedFeatureIndices = currentStepData.SelectedFeatureIndices;
            CopyDataSubsets(currentStepData, bestStepData);
            bestStepData.IsUninitializedPlaceholder = false;
            return;
        }

        if (_restartBestSolution) RestartRefusedNonFiniteCandidate = true;

        var currentResult = new ModelResult<T, TInput, TOutput>
        {
            Solution = currentStepData.Solution,
            Fitness = currentStepData.FitnessScore,
            FitDetectionResult = currentStepData.FitDetectionResult,
            EvaluationData = currentStepData.EvaluationData,
            SelectedFeatureIndices = currentStepData.SelectedFeatureIndices
        };

        var bestResult = new ModelResult<T, TInput, TOutput>
        {
            Solution = bestSolution,
            Fitness = bestStepData.FitnessScore,
            FitDetectionResult = bestStepData.FitDetectionResult,
            EvaluationData = bestStepData.EvaluationData,
            SelectedFeatureIndices = bestStepData.SelectedFeatureIndices
        };

        // The selected features stay on the step data, deferred (see SetSelectedFeaturesFactory): routing them
        // through these results would build them every epoch. They follow whichever step stays best.
        UpdateAndApplyBestSolution(currentResult, ref bestResult);
        bool currentWon = ReferenceEquals(bestResult.Solution, currentStepData.Solution)
            && !ReferenceEquals(bestSolution, currentStepData.Solution);

        // Update the bestStepData with the new best values
        bestStepData.Solution = bestResult.Solution;
        bestStepData.FitnessScore = bestResult.Fitness;
        bestStepData.FitDetectionResult = bestResult.FitDetectionResult;
        bestStepData.EvaluationData = bestResult.EvaluationData;
        if (currentWon)
        {
            bestStepData.CopySelectedFeaturesFrom(currentStepData);
            CopyDataSubsets(currentStepData, bestStepData);
        }
        bestStepData.SelectedFeatureIndices = bestResult.SelectedFeatureIndices;
    }

    private static bool IsFiniteFitness(T fitness)
    {
        double value = Convert.ToDouble(fitness);
        return !double.IsNaN(value) && !double.IsInfinity(value);
    }

    // The best step's data subsets go with it into the optimization result (its TrainingResult / ValidationResult /
    // TestResult X): without this they stayed the placeholder's empty inputs, so the result reported no data.
    private static void CopyDataSubsets(OptimizationStepData<T, TInput, TOutput> source,
        OptimizationStepData<T, TInput, TOutput> destination)
    {
        destination.XTrainSubset = source.XTrainSubset;
        destination.XValSubset = source.XValSubset;
        destination.XTestSubset = source.XTestSubset;
    }

    /// <summary>
    /// Initializes the adaptive parameters used during optimization to their starting values.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets the initial values for parameters that can adapt during optimization, such as
    /// learning rate and momentum. It also resets tracking variables for monitoring improvement.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up the starting values for parameters that will change
    /// during the optimization process.
    /// 
    /// Think of it like setting up a car before a long journey:
    /// - Setting the initial speed (learning rate)
    /// - Setting the initial acceleration (momentum)
    /// - Resetting the trip counters (improvement trackers)
    /// 
    /// These values will adjust automatically during optimization to help find the best solution efficiently.
    /// The learning rate controls how big each step is, while momentum helps move through flat areas.
    /// </para>
    /// </remarks>
    protected virtual void InitializeAdaptiveParameters()
    {
        CurrentLearningRate = NumOps.FromDouble(Options.InitialLearningRate);
        CurrentMomentum = NumOps.FromDouble(Options.InitialMomentum);
        IterationsWithoutImprovement = 0;
        IterationsWithImprovement = 0;
        _plateauReductionsUsed = 0;
        _earlyStopHistoryFloor = 0;
    }

    /// <summary>
    /// Resets the optimizer state, clearing the model cache.
    /// </summary>
    public virtual void Reset()
    {
        ModelCache.ClearCache();
        // Early stopping compares a run with this history; left in place, it would stop the next run in its first epochs.
        FitnessList.Clear();
        IterationHistoryList.Clear();
        _hasObservedFitness = false;
        ResetAdaptiveParameters();
        // Not every optimizer's own initialization calls the shared one, which clears these.
        IterationsWithoutImprovement = 0;
        IterationsWithImprovement = 0;
        _plateauReductionsUsed = 0;
        _earlyStopHistoryFloor = 0;
        ResetSolverState();
    }

    /// <summary>
    /// Starts over with the present values of its options, for a caller that changed them after construction. What an
    /// optimizer derives from its options once, such as a regularizer, is derived again.
    /// </summary>
    internal void RestartWithItsOptions()
    {
        UpdateOptions(GetOptions());
        Reset();
    }

    /// <summary>
    /// Clears what a second-order or splitting method remembers from its earlier steps (curvature, directions, duals), and
    /// derives again what a method takes from its options.
    /// </summary>
    private protected virtual void ResetSolverState()
    {
    }

    /// <summary>
    /// Resets the adaptive parameters back to their initial values.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method calls InitializeAdaptiveParameters to reset all adaptive parameters to their starting values.
    /// This can be useful when the optimization process needs to be restarted or when a significant change occurs.
    /// </para>
    /// <para><b>For Beginners:</b> This method resets the optimization process parameters to start fresh.
    /// 
    /// It's like restarting a navigation system when you've gone off course:
    /// - You reset your speed back to the initial value
    /// - You reset your direction and momentum
    /// - You clear any history of previous attempts
    /// 
    /// This gives the optimization a clean slate to try again from the beginning.
    /// </para>
    /// </remarks>
    protected virtual void ResetAdaptiveParameters()
    {
        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Updates the adaptive parameters based on the progress of optimization.
    /// </summary>
    /// <param name="currentStepData">The current optimization step data.</param>
    /// <param name="previousStepData">The previous optimization step data.</param>
    /// <remarks>
    /// <para>
    /// This method adjusts the learning rate and momentum based on whether the optimization is improving.
    /// If the fitness is improving, it may increase certain parameters to move faster.
    /// If the fitness is not improving, it may decrease certain parameters to explore more carefully.
    /// </para>
    /// <para><b>For Beginners:</b> This method changes how the optimization behaves based on its progress.
    /// 
    /// Think of it like adjusting your driving based on the road conditions:
    /// - If you're making good progress, you might speed up (decrease learning rate, increase momentum)
    /// - If you're not improving, you might slow down and try different directions (increase learning rate, decrease momentum)
    /// 
    /// These automatic adjustments help the optimizer find better solutions by being more efficient:
    /// - When close to a good solution, it takes smaller, more precise steps
    /// - When stuck in a difficult area, it tries different approaches
    /// 
    /// The learning rate controls how big each step is in the optimization process.
    /// The momentum helps maintain direction through flat or noisy areas.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Called whenever a fitness score is observed, so a subclass can forward it to whatever reacts
    /// to it. Base implementation does nothing; gradient optimizers route it to their schedule.
    /// </summary>
    /// <param name="fitness">The fitness score, in the fitness calculator's direction.</param>
    protected virtual void OnFitnessObserved(T fitness)
    {
    }

    protected virtual void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        if (Options.UseAdaptiveLearningRate)
        {
            // Adaptive-LR semantics:
            //   improving fitness → reduce LR (we are converging; take smaller, finer steps)
            //   stagnant or worse → increase LR (we are stuck; take larger steps to escape)
            //
            // The rate itself is NOT written here. That rule now lives in AdaptiveFitnessScheduler,
            // which gradient optimizers install automatically when this flag is set and no explicit
            // scheduler was configured (see GradientBasedOptimizerBase). Keeping it here as well
            // meant two mechanisms wrote CurrentLearningRate: any attached scheduler set a rate and
            // this branch immediately overwrote it, so a configured schedule silently did nothing.
            // One writer, one schedule — and an explicit scheduler simply replaces this one instead
            // of fighting it.
            //
            // The counter pair still belongs here: it tracks improvement/stagnation streaks for the
            // adaptive-momentum logic below and for scheduler step decisions, neither of which the
            // scheduler owns. Correct mapping is "improving ⇒ IterationsWithImprovement++"; earlier
            // code had both branches reversed, which broke every downstream branch keyed off them.
            if (FitnessCalculator.IsBetterFitness(currentStepData.FitnessScore, previousStepData.FitnessScore))
            {
                IterationsWithImprovement++;
                IterationsWithoutImprovement = 0;
            }
            else
            {
                IterationsWithoutImprovement++;
                IterationsWithImprovement = 0;
            }
        }

        // Hand the schedule the value it reacts to. Done unconditionally: an explicitly configured
        // scheduler is metric-driven regardless of whether UseAdaptiveLearningRate was set.
        OnFitnessObserved(currentStepData.FitnessScore);

        if (Options.UseAdaptiveMomentum)
        {
            if (IterationsWithImprovement > 2)
            {
                CurrentMomentum = NumOps.Multiply(CurrentMomentum, NumOps.FromDouble(Options.MomentumIncreaseFactor));
            }
            else if (IterationsWithoutImprovement > 2)
            {
                CurrentMomentum = NumOps.Multiply(CurrentMomentum, NumOps.FromDouble(Options.MomentumDecreaseFactor));
            }

            CurrentMomentum = MathHelper.Max(NumOps.FromDouble(Options.MinMomentum),
                MathHelper.Min(NumOps.FromDouble(Options.MaxMomentum), CurrentMomentum));
        }
    }

    /// <summary>
    /// True when |previous - current| is below <paramref name="tolerance"/>: the scalar per-iteration convergence
    /// test shared by the iterative optimizers (one comparison per iteration, not per element). A network's loss is
    /// compared relative to its size, because its scale is that of the targets.
    /// Always false when <c>UseEarlyStopping</c> is off: such a run takes all its iterations.
    /// </summary>
    protected bool FitnessChangeBelow(T previous, T current, double tolerance)
    {
        if (!Options.UseEarlyStopping) return false;
        T threshold = NumOps.FromDouble(tolerance);
        if (_scoresLoss)
        {
            var scale = MathHelper.Max(NumOps.Abs(previous), NumOps.Abs(current));
            if (NumOps.Equals(scale, NumOps.Zero)) return tolerance > 0;
            threshold = NumOps.Multiply(threshold, scale);
        }
        return NumOps.LessThan(NumOps.Abs(NumOps.Subtract(previous, current)), threshold);
    }

    /// <summary>
    /// Updates the iteration history with the current step data and checks if early stopping should be applied.
    /// </summary>
    /// <param name="iteration">The current iteration number.</param>
    /// <param name="stepData">The current step data.</param>
    /// <returns>True if optimization should stop early, false if it should continue.</returns>
    /// <remarks>
    /// <para>
    /// This method adds the current iteration's data to the history list and then checks if early stopping
    /// criteria have been met. Early stopping helps prevent overfitting by stopping the optimization process
    /// when progress stagnates for a number of iterations.
    /// </para>
    /// <para><b>For Beginners:</b> This method keeps track of progress and decides if it's time to stop trying.
    /// 
    /// Imagine you're trying to climb a hill to find the highest point:
    /// - You keep a record of your altitude at each step (the iteration history)
    /// - If you haven't gone any higher after walking for a while, you might decide to stop
    /// - This saves time and prevents you from wandering too far
    /// 
    /// Early stopping is important because:
    /// - It saves computation time when further optimization isn't helping
    /// - It can prevent overfitting (when a model works too well on training data but poorly on new data)
    /// - It tells you when you've found a good enough solution
    /// </para>
    /// </remarks>
    protected bool UpdateIterationHistoryAndCheckEarlyStopping(int iteration, OptimizationStepData<T, TInput, TOutput> stepData)
        => RecordIterationAndCheckEarlyStopping(iteration, stepData, isLoss: false);

    private bool RecordIterationAndCheckEarlyStopping(
        int iteration,
        OptimizationStepData<T, TInput, TOutput> stepData,
        bool isLoss,
        (int Patience, double MinDelta)? threshold = null)
    {
        bool stop = RecordIterationAndDecideToStop(iteration, stepData, isLoss, threshold);
        return DataParallel?.Any(stop) ?? stop;
    }

    /// <summary>
    /// The first iteration that early stopping counts. A network's validation score means little until its running
    /// statistics have settled, so a training loop sets this past that point.
    /// </summary>
    internal int PatienceStartsAt { get; set; }

    private bool RecordIterationAndDecideToStop(
        int iteration,
        OptimizationStepData<T, TInput, TOutput> stepData,
        bool isLoss,
        (int Patience, double MinDelta)? threshold)
    {
        // Iterations count up within a run, so one that does not follow the last entry starts a new run. Its patience
        // must not be spent against the best of the run before it.
        int recorded = IterationHistoryList.Count;
        if (recorded > 0
            && (isLoss != _historyHoldsLosses || iteration <= IterationHistoryList[recorded - 1].Iteration))
        {
            _earlyStopHistoryFloor = recorded;
        }

        EarlyStopReason = null;
        _historyHoldsLosses = isLoss;
        if (_bestChanged) ReturnedEpoch = iteration + 1;
        _bestChanged = false;

        IterationHistoryList.Add(new OptimizationIterationInfo<T>
        {
            Iteration = iteration,
            Fitness = stepData.FitnessScore,
            FitDetectionResult = stepData.FitDetectionResult
        });

        // The CURRENT iteration's live fitness (stashed by UpdateBestSolution) — including a diverging or NaN
        // loss — rather than the monotonic best-so-far in stepData. Captured BEFORE the observer block consumes
        // the stash so both the observer and the divergence guard below see the same live value. When an
        // optimizer evaluates multiple candidates per iteration this is the LAST candidate stashed this
        // iteration (falling back to the monotonic best when nothing was stashed).
        T liveFitness = (_hasObservedFitness && _lastObservedFitness is { } observed) ? observed : stepData.FitnessScore;

        // Notify the per-epoch progress observer (if any). A false return means an observer (e.g. a user
        // training callback or health monitor) requested an abort, which we honor by signalling a stop.
        if (_epochProgressCallback is not null)
        {
            // Consume the stash so each iteration reports a value stashed DURING that iteration (see
            // SetEpochProgressCallback): without this reset an iteration that never calls UpdateBestSolution
            // would re-report the previous iteration's stale fitness.
            _hasObservedFitness = false;
            // An observer reads the loss; what the epochs are compared by is a metric of its own.
            if (!_epochProgressCallback(iteration, isLoss ? liveFitness : ObservedLoss(liveFitness)))
            {
                return true; // Observer requested an early stop
            }
        }

        // The build was cancelled, possibly in the middle of this epoch. Processes that train together agree on a stop
        // elsewhere.
        if (DataParallel is null && BuildCancellation.Token.IsCancellationRequested) return true;

        // Divergence guard — ALWAYS on, independent of any configured observer. A non-finite live fitness means
        // the optimization has blown up (NaN/Inf gradients/loss); stop now so the run returns the best FINITE
        // solution tracked so far (a NaN never wins UpdateBestSolution) instead of iterating on NaNs. This fires
        // even on the facade's bare no-observer path, where nothing else would catch divergence — a safety floor
        // under every model trained through the optimizer. Most optimizers keep iterating on NaN.
        double liveFitnessMagnitude = Convert.ToDouble(liveFitness);
        if (double.IsNaN(liveFitnessMagnitude) || double.IsInfinity(liveFitnessMagnitude))
        {
            return true; // stop before NaNs corrupt the model
        }

        // Epochs before this one do not use up the patience.
        if (iteration < PatienceStartsAt) _earlyStopHistoryFloor = IterationHistoryList.Count;

        // Check for early stopping — coordinated with ReduceLROnPlateau when enabled.
        if (Options.UseEarlyStopping
            && (threshold is { } own
                ? HasStoppedImproving(_earlyStopHistoryFloor, own.Patience, own.MinDelta)
                : ShouldEarlyStop()))
        {
            // Reduce-first, stop-only-once-reduction-stops-helping: on a plateau, HALVE the learning rate up to
            // MaxLearningRateReductionsOnPlateau times before actually stopping, each reduction clearing the
            // plateau window so the lowered LR gets a fresh patience budget. Only stop once reductions are
            // exhausted (or the LR is already at the floor). Default (0 reductions) stops immediately, exactly
            // as before. The returned model is still the global best (UpdateBestSolution is unaffected), so a
            // reduction can only help — it trades a few more epochs at a finer LR for a possibly-better optimum.
            if (Options.MaxLearningRateReductionsOnPlateau > 0
                && _plateauReductionsUsed < Options.MaxLearningRateReductionsOnPlateau
                && Convert.ToDouble(CurrentLearningRate) > Options.MinLearningRate)
            {
                _plateauReductionsUsed++;
                double reduced = Math.Max(
                    Options.MinLearningRate,
                    Convert.ToDouble(CurrentLearningRate) * Options.PlateauLearningRateReductionFactor);
                CurrentLearningRate = NumOps.FromDouble(reduced);
                _earlyStopHistoryFloor = IterationHistoryList.Count; // fresh window for the reduced LR
                return false; // keep training at the lower learning rate
            }

            EarlyStopReason =
                $"early stopping at epoch {iteration + 1}: the score has not improved for {threshold?.Patience ?? Options.EarlyStoppingPatience} epochs";
            return true; // Signal to stop the optimization
        }

        return false; // Continue optimization
    }

    /// <summary>
    /// Registers a per-epoch progress callback invoked once per outer optimization iteration.
    /// </summary>
    /// <param name="callback">
    /// A delegate receiving the zero-based iteration index and that iteration's loss (see
    /// <see cref="ObservedMetrics"/> for its score). It should return <c>true</c> to continue optimizing or <c>false</c> to
    /// request an early, graceful stop. Pass <c>null</c> to clear a previously registered
    /// callback.
    /// </param>
    /// <remarks>
    /// <para>
    /// This is the seam the <c>AiModelBuilder</c> facade uses to stream per-epoch metrics to a
    /// training monitor and to invoke user-registered training callbacks against the in-memory
    /// supervised path (where the optimizer owns the epoch loop). It fires from within
    /// <see cref="UpdateIterationHistoryAndCheckEarlyStopping"/>, which every gradient-based
    /// optimizer calls once per epoch.
    /// </para>
    /// <para><b>For Beginners:</b> You normally will not call this directly — the model builder
    /// wires it up for you when you register a training callback. It lets code outside the
    /// optimizer watch each epoch and stop training early if needed.
    /// </para>
    /// </remarks>
    internal void SetEpochProgressCallback(Func<int, T, bool>? callback)
    {
        _epochProgressCallback = callback;
        ForgetObservedEpoch();
    }

    /// <summary>
    /// What the epochs are compared by, for the epoch being reported: <c>validation_loss</c>, or <c>score</c> for a fitness
    /// calculator's result. Null when they are compared by the training loss itself.
    /// </summary>
    internal IReadOnlyDictionary<string, T>? ObservedMetrics { get; private set; }

    /// <summary>Why the epoch being reported has no loss, or null when it has one.</summary>
    internal string? ObservedNoLossReason { get; private set; }

    // The losses of the training batches since the last report, collected only while an observer is attached. A loss that
    // is still on the device stays there until the epoch is reported.
    private double _batchLossSum;
    private Tensor<T>? _deferredBatchLossSum;
    private int _batchLosses;
    private protected bool _triesStep;
    private ModelEvaluationData<T, TInput, TOutput>? _observedEvaluation;

    private void ForgetObservedEpoch()
    {
        _batchLossSum = 0;
        _batchLosses = 0;
        _deferredBatchLossSum?.Dispose();
        _deferredBatchLossSum = null;
        _observedEvaluation = null;
        ObservedMetrics = null;
        ObservedNoLossReason = null;
    }

    /// <summary>How many losses the model has recorded, or -1 when nobody observes them or it records none.</summary>
    private protected long RecordedLosses(IFullModel<T, TInput, TOutput>? model)
        => _epochProgressCallback is not null && !_triesStep && model is NeuralNetworks.NeuralNetworkBase<T> network
            ? network.RecordedLosses
            : -1;

    /// <summary>
    /// Adds the loss of the training batch that just ran to the epoch's, if the model recorded one since
    /// <paramref name="recordedBefore"/>.
    /// </summary>
    private protected void ObserveBatchLoss(IFullModel<T, TInput, TOutput>? model, long recordedBefore)
    {
        if (recordedBefore < 0 || model is not NeuralNetworks.NeuralNetworkBase<T> network
            || network.RecordedLosses == recordedBefore) return;

        network.CaptureLastLoss(out T loss, out var deferred);
        if (deferred is not null)
            _deferredBatchLossSum = AiModelBuilder<T, TInput, TOutput>.AddDeferredLoss(_deferredBatchLossSum, deferred);
        else
            _batchLossSum += NumOps.ToDouble(loss);
        _batchLosses++;
    }

    /// <summary>
    /// The loss of the epoch that just ended: the mean of its training batches, as in a loop that trains the model
    /// directly. An optimizer that takes no batch losses reports the error of the data it scored. Also fills
    /// <see cref="ObservedMetrics"/> and <see cref="ObservedNoLossReason"/>.
    /// </summary>
    private T ObservedLoss(T score)
    {
        bool scoreIsLoss = _scoresLoss || _scoreIsNegated;
        T scored = LossOrScore(score);
        double sum = _batchLossSum;
        int count = _batchLosses;
        var deferred = _deferredBatchLossSum;
        var evaluation = _observedEvaluation;
        _deferredBatchLossSum = null;
        ForgetObservedEpoch();

        if (!scoreIsLoss) ObservedMetrics = new Dictionary<string, T> { ["score"] = scored };
        else if (_scoredOnValidation) ObservedMetrics = new Dictionary<string, T> { ["validation_loss"] = scored };

        if (count > 0)
        {
            sum += NumOps.ToDouble(AiModelBuilder<T, TInput, TOutput>.SettleDeferredLoss(NumOps.Zero, ref deferred));
            return NumOps.FromDouble(sum / count);
        }

        if (scoreIsLoss || !FitnessCalculator.IsHigherScoreBetter) return scored;
        if (evaluation is not null && TryErrorOf(evaluation, out T error)) return error;

        ObservedNoLossReason = $"{GetType().Name.Split('`')[0]} compares its candidates by a score and measures no loss.";
        return scored;
    }

    // The mean squared error of the first evaluated set that has one, as a model that trains in one fit reports it.
    private bool TryErrorOf(ModelEvaluationData<T, TInput, TOutput> evaluation, out T error)
    {
        error = NumOps.Zero;
        foreach (var set in new[] { evaluation.TrainingSet, evaluation.ValidationSet, evaluation.TestSet })
        {
            if (TryErrorOf(set, out error)) return true;
        }

        return false;
    }

    internal static bool TryErrorOf(DataSetStats<T, TInput, TOutput>? set, out T error)
    {
        error = MathHelper.GetNumericOperations<T>().Zero;
        // How far a wrong class label is from the right one is no loss.
        if (set is not { IsDataProvided: true, NoScoreReason: null, HoldsClassLabels: false }) return false;
        if (set.SurvivalStats is { } survival)
        {
            error = MathHelper.GetNumericOperations<T>().FromDouble(survival.Loss);
            return true;
        }

        if (set.PredictionStats.HoldsOnlyR2 || set.ErrorStats.ErrorList.Count == 0) return false;
        error = set.ErrorStats.MSE;
        return true;
    }

    // For an optimizer whose loop runs elsewhere: tells the observer about an epoch while it can still stop the run, and
    // returns false when it asks to. RecordObservedEpoch adds that epoch to the history afterwards.
    private protected bool ObserveEpoch(int epoch, T fitness)
        => _epochProgressCallback is not { } callback || callback(epoch, ObservedLoss(fitness));

    private protected void RecordObservedEpoch(int epoch, OptimizationStepData<T, TInput, TOutput> stepData)
    {
        var callback = _epochProgressCallback;
        _epochProgressCallback = null;
        try
        {
            UpdateIterationHistoryAndCheckEarlyStopping(epoch, stepData);
        }
        finally
        {
            _epochProgressCallback = callback;
        }
    }

    /// <summary>
    /// Determines whether the optimization process should stop early based on the recent history of fitness scores.
    /// </summary>
    /// <returns>True if early stopping criteria are met, false otherwise.</returns>
    /// <remarks>
    /// <para>
    /// Stops once <c>EarlyStoppingPatience</c> iterations in a row have failed to beat the best fitness by more than
    /// <c>EarlyStoppingMinDelta</c>. Always false when <c>UseEarlyStopping</c> is off.
    /// </para>
    /// <para><b>For Beginners:</b> This method decides if it's time to stop trying to improve the solution.
    /// 
    /// Imagine you're trying to beat your personal best in a game:
    /// - You keep playing and tracking your scores
    /// - If your score hasn't improved much after several attempts, you might decide to stop
    /// - This method does that for the optimization process
    /// 
    /// It's useful because:
    /// - It prevents wasting time when the solution isn't getting much better
    /// - It helps avoid overfitting, where the model becomes too specific to the training data
    /// - It can save computational resources by stopping when further improvement is unlikely
    /// </para>
    /// </remarks>
    public virtual bool ShouldEarlyStop()
    {
        // Checked here rather than at each call site, so the streaming loop, TrainerBase and the distributed wrappers
        // cannot stop a run whose options turn early stopping off.
        if (!Options.UseEarlyStopping)
        {
            return false;
        }

        // Only the current window counts: the floor moves past a previous run's entries, and past a plateau
        // learning-rate reduction so the lowered rate is not judged against the best from before it.
        return HasStoppedImproving(_earlyStopHistoryFloor, Options.EarlyStoppingPatience, Options.EarlyStoppingMinDelta);
    }

    /// <summary>
    /// Whether the last <paramref name="patience"/> iterations all failed to beat the best fitness by more than
    /// <paramref name="minDelta"/>.
    /// </summary>
    /// <param name="floor">The first history index of the current window.</param>
    /// <param name="patience">How many iterations in a row may pass without an improvement.</param>
    /// <param name="minDelta">The gain an improvement must exceed.</param>
    /// <remarks>
    /// The rule of Keras' <c>EarlyStopping</c> and PyTorch Lightning's: the reference moves only on a qualifying
    /// improvement, which also resets the wait, so small gains below the threshold add up against a fixed reference
    /// instead of being forgotten. Patience 0 and 1 both stop at the first iteration without one.
    /// </remarks>
    private bool HasStoppedImproving(int floor, int patience, double minDelta)
    {
        int totalCount = IterationHistoryList.Count;
        if (floor >= totalCount)
        {
            return false;
        }

        T bestFitness = IterationHistoryList[floor].Fitness;
        int wait = 0;
        for (int i = floor + 1; i < totalCount; i++)
        {
            T candidate = IterationHistoryList[i].Fitness;
            if (ImprovesOn(candidate, bestFitness, minDelta))
            {
                bestFitness = candidate;
                wait = 0;
            }
            else
            {
                wait++;
            }
        }

        return wait >= Math.Max(1, patience);
    }

    /// <summary>Whether a fitness beats the reference by more than <paramref name="threshold"/>.</summary>
    private bool ImprovesOn(T candidate, T reference, double threshold)
    {
        // Nothing compares as better than NaN, so a NaN reference would never be replaced.
        if (double.IsNaN(Convert.ToDouble(reference)))
        {
            return !double.IsNaN(Convert.ToDouble(candidate));
        }

        T minDelta = NumOps.FromDouble(threshold);
        if (_historyHoldsLosses)
        {
            return NumOps.LessThan(NumOps.Add(candidate, minDelta), reference);
        }

        T discounted = FitnessCalculator.IsHigherScoreBetter
            ? NumOps.Subtract(candidate, minDelta)
            : NumOps.Add(candidate, minDelta);
        return FitnessCalculator.IsBetterFitness(discounted, reference);
    }

    /// <summary>
    /// Applies an optimizer's early-stopping options to a training loop that does not run inside
    /// <see cref="Optimize"/>, from the loss that loop has already computed.
    /// </summary>
    /// <param name="optimizer">The configured optimizer; a sharded one is unwrapped. Null never stops.</param>
    /// <param name="epoch">The epoch that has just finished. It must count up within a run.</param>
    /// <param name="loss">
    /// Reads the epoch's loss (lower is better). Called only when early stopping is on, so a run without it pays
    /// nothing.
    /// </param>
    /// <param name="settings">
    /// The loop's own early-stopping options, when it has them (knowledge distillation). Their patience and minimum
    /// delta replace the optimizer's. Both switches default to on, so turning either one off turns stopping off.
    /// </param>
    /// <returns>True if training should stop.</returns>
    /// <remarks>
    /// The decision is this process's own: a distributed loop must pass a loss every rank agrees on, or combine the
    /// ranks' answers.
    /// </remarks>
    internal static bool RecordLossAndCheckEarlyStopping(
        IOptimizer<T, TInput, TOutput>? optimizer,
        int epoch,
        Func<T> loss,
        (bool Enabled, int Patience, double MinDelta)? settings = null)
    {
        if (settings is { Enabled: false })
        {
            return false;
        }

        while (optimizer is AiDotNet.DistributedTraining.IShardedOptimizer<T, TInput, TOutput> sharded)
        {
            optimizer = sharded.WrappedOptimizer;
        }

        if (optimizer is not OptimizerBase<T, TInput, TOutput> stopping)
        {
            return optimizer is not null && optimizer.ShouldEarlyStop();
        }

        if (!stopping.Options.UseEarlyStopping)
        {
            return false;
        }

        // A fitness left over from an earlier Optimize call must not stand in for this epoch's loss.
        stopping._hasObservedFitness = false;
        return stopping.RecordIterationAndCheckEarlyStopping(
            epoch,
            new OptimizationStepData<T, TInput, TOutput> { FitnessScore = loss() },
            isLoss: true,
            settings is { } own ? (own.Patience, own.MinDelta) : null);
    }

    // The best fitness RecordEpochAndCheckEarlyStopping scored in the current run.
    private T? _directBest;
    private bool _hasDirectBest;

    /// <summary>
    /// Scores a model trained outside <see cref="Optimize"/> after one epoch, records the score and applies the same
    /// stopping rules as the optimizer's own loop.
    /// </summary>
    /// <param name="epoch">The zero-based epoch that has just finished.</param>
    /// <param name="model">The model being trained. It is evaluated in inference mode and not changed.</param>
    /// <param name="inputData">The data splits the fitness calculator scores.</param>
    /// <param name="onBest">Called when this epoch scores best so far, or null when nobody keeps the best epoch.</param>
    /// <returns>True if training should stop.</returns>
    /// <remarks>
    /// Does nothing when early stopping is off and <paramref name="onBest"/> is null, so such a run does not pay for the
    /// evaluation.
    /// </remarks>
    internal bool RecordEpochAndCheckEarlyStopping(
        int epoch,
        IFullModel<T, TInput, TOutput> model,
        OptimizationInputData<T, TInput, TOutput> inputData,
        Action? onBest = null)
    {
        if (!Options.UseEarlyStopping && onBest is null)
        {
            return false;
        }

        if (epoch == 0) _hasDirectBest = false;

        var network = model as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>;
        bool wasTraining = network?.IsTrainingMode ?? false;
        network?.SetTrainingMode(false);
        T fitness;
        FitDetectorResult<T> fitDetectionResult;
        try
        {
            (fitness, fitDetectionResult, _) = TrainAndEvaluateSolution(
                new ModelEvaluationInput<T, TInput, TOutput> { Model = model, InputData = inputData },
                skipTraining: true,
                scoreOnly: true);
        }
        finally
        {
            network?.SetTrainingMode(wasTraining);
        }

        if (IsFiniteFitness(fitness)
            && (!_hasDirectBest || _directBest is not { } best || FitnessCalculator.IsBetterFitness(fitness, best)))
        {
            _hasDirectBest = true;
            _directBest = fitness;
            onBest?.Invoke();
        }

        if (!Options.UseEarlyStopping) return false;

        // A fitness left over from an earlier Optimize call must not stand in for this epoch's.
        _hasObservedFitness = false;
        return UpdateIterationHistoryAndCheckEarlyStopping(epoch, new OptimizationStepData<T, TInput, TOutput>
        {
            Solution = model,
            FitnessScore = fitness,
            FitDetectionResult = fitDetectionResult
        });
    }

    /// <summary>
    /// Serializes the optimizer state to a byte array.
    /// </summary>
    /// <returns>A byte array containing the serialized optimizer state.</returns>
    /// <remarks>
    /// <para>
    /// This method saves the current state of the optimizer, including its options and any derived class-specific data.
    /// The serialized data can be used to reconstruct the optimizer's state later or to transfer it between processes.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves all the important information about the optimizer's current state.
    /// 
    /// Think of it like taking a snapshot of the optimizer:
    /// - It captures all the current settings and progress
    /// - This snapshot can be saved to a file or sent to another computer
    /// - Later, you can use this snapshot to continue from where you left off
    /// 
    /// This is useful for:
    /// - Saving your progress in case the program crashes
    /// - Sharing your optimizer's state with others
    /// - Continuing a long optimization process after a break
    /// </para>
    /// </remarks>
    public virtual byte[] Serialize()
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();
        using var memoryStream = new MemoryStream();
        using var writer = new BinaryWriter(memoryStream);

        // Write the type name
        writer.Write(GetType().AssemblyQualifiedName ?? string.Empty);

        // Serialize options
        var optionsJson = JsonConvert.SerializeObject(Options);
        writer.Write(optionsJson);

        // Allow derived classes to serialize additional data
        SerializeAdditionalData(writer);
        SerializeExtensionData(writer);

        return AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, memoryStream.ToArray());
    }

    /// <summary>
    /// Reconstructs the optimizer from a serialized byte array.
    /// </summary>
    /// <param name="data">The byte array containing the serialized optimizer.</param>
    /// <exception cref="InvalidOperationException">Thrown when the serialized type doesn't match the current type.</exception>
    /// <remarks>
    /// <para>
    /// This method rebuilds the optimizer's state from a serialized byte array. It verifies that the
    /// serialized type matches the current type, restores configuration options, and calls into derived
    /// classes to restore any additional data.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads a previously saved optimizer state.
    /// 
    /// It's like restoring a snapshot:
    /// - It takes a byte array that was previously created with Serialize()
    /// - It checks that the type matches (you can't load settings from a different type of optimizer)
    /// - It reconstructs all the settings and values
    /// 
    /// This allows you to:
    /// - Continue working with an optimizer that you previously saved
    /// - Use an optimizer that someone else created and shared
    /// - Recover from backups if needed
    /// </para>
    /// </remarks>
    public virtual void Deserialize(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        RunAtomicRestore(data, StageDeserialize);
    }

    /// <summary>
    /// A restore that has been fully read and validated but not yet installed: <see cref="Commit"/> installs it.
    /// </summary>
    private protected sealed class StagedRestore
    {
        public StagedRestore(OptimizationAlgorithmOptions<T, TInput, TOutput>? options, Action commit, bool hasFallibleCommit)
        {
            Options = options;
            Commit = commit;
            HasFallibleCommit = hasFallibleCommit;
        }

        /// <summary>The restored options, as they will be adopted at commit.</summary>
        public OptimizationAlgorithmOptions<T, TInput, TOutput>? Options { get; }

        /// <summary>Installs the staged state.</summary>
        public Action Commit { get; }

        /// <summary>
        /// Whether <see cref="Commit"/> can still throw: it restores through another object (a declared child or random
        /// generator, a same-typed custom scheduler) or runs a subclass hook that reads and applies in one step.
        /// </summary>
        public bool HasFallibleCommit { get; }
    }

    /// <summary>
    /// Restores <paramref name="data"/> atomically: either all of it is installed, or the optimizer is left exactly as it
    /// was and the failure is rethrown.
    /// </summary>
    /// <remarks>
    /// <para>Everything is read and validated first (<paramref name="stage"/>), so a damaged payload changes nothing.
    /// Only a commit that can still throw needs more: for those, the current state is serialized first and restored
    /// through the same path if the commit fails. The snapshot is taken only then, because it doubles the memory held
    /// by moment state, which for a large model is most of the optimizer.</para>
    /// <para>If the snapshot itself cannot be taken (an optimizer whose configuration cannot be serialized), the restore
    /// still runs; the staged part stays atomic and only the fallible commits are unprotected.</para>
    /// </remarks>
    private protected void RunAtomicRestore(byte[] data, Func<byte[], StagedRestore> stage)
    {
        var staged = stage(data);

        byte[]? snapshot = null;
        if (staged.HasFallibleCommit)
        {
            try { snapshot = Serialize(); }
            catch (Exception ex) when (ex is NotSupportedException or InvalidOperationException)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"{GetType().Name}: restoring without a rollback snapshot because the current state cannot be " +
                    $"serialized ({ex.GetType().Name}); a failure in a fallible commit would leave partial state.");
            }
        }

        try
        {
            staged.Commit();

            // The next run starts from the state just loaded.
            _hasRun = false;
            _restoreRunSettings = null;
        }
        catch (Exception failure) when (snapshot is not null)
        {
            try
            {
                stage(snapshot).Commit();
            }
            catch (Exception rollbackFailure)
            {
                throw new InvalidOperationException(
                    $"{GetType().Name}: restoring a checkpoint failed and restoring the previous state also failed; " +
                    "the optimizer state is undefined. Construct a fresh optimizer before continuing.",
                    new AggregateException(failure, rollbackFailure));
            }

            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failure).Throw();
            throw;
        }
    }

    /// <summary>
    /// Reads and validates a serialized optimizer without changing it: the declared-state envelope, the type, the
    /// options and the extension payload. The returned <see cref="StagedRestore.Commit"/> installs them in the order
    /// the restore has always used: declared state, options, subclass data, extension.
    /// </summary>
    private protected virtual StagedRestore StageDeserialize(byte[] data)
    {
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        var commitDeclared = AiDotNet.Models.ModelStateEnvelope.Stage(
            DeclaredState, data, out var inner, out bool declaredFallible, out bool declaredComplete);

        using MemoryStream ms = new(inner);
        using BinaryReader reader = new(ms);

        // Read and verify the type
        string typeName = reader.ReadString();
        if (typeName != this.GetType().AssemblyQualifiedName)
        {
            throw new InvalidOperationException("Mismatched optimizer type during deserialization.");
        }

        // Deserialize options
        string optionsJson = reader.ReadString();
        Type optionsType = Options?.GetType() ?? typeof(OptimizationAlgorithmOptions<T, TInput, TOutput>);
        object? deserializedOptions = JsonConvert.DeserializeObject(optionsJson, optionsType);
        var options = deserializedOptions as OptimizationAlgorithmOptions<T, TInput, TOutput>;
        if (options != null)
        {
            // The interface-typed collaborators do NOT survive the options JSON round-trip: with no
            // type information in the payload, Newtonsoft rebuilds each one as its property
            // initializer's default. Measured - an optimizer configured with
            // MeanSquaredErrorFitnessCalculator serializes and comes back holding
            // RSquaredFitnessCalculator, the default. Adopting them wholesale would therefore
            // replace a caller's configured evaluator, detector and cache with defaults on every
            // deserialize, which is a worse outcome than the stale-but-correct ones already held.
            // So the restored payload contributes its VALUES, and the live collaborators are
            // carried across - which also keeps Options and the cached fields in agreement rather
            // than adopting half an option set. The calculator comes from the live options: an optimizer may score with
            // another one than they name (the genetic one does), and AdoptRestoredOptions keeps that one in use.
            options.FitnessCalculator = Options?.FitnessCalculator ?? FitnessCalculator;
            options.FitDetector = FitDetector;
            // The live cache is kept, so its ownership is the live optimizer's, not the checkpoint's.
            bool suppliedByCaller = !OwnsModelCache;
            options.ModelCache = ModelCache;
            options.ModelCacheSuppliedByCaller = suppliedByCaller;
            ValidateRestoredOptions(options);
        }

        // A checkpoint written before some state was saved does not carry it. That state starts over instead of keeping
        // what this instance held, which would mix two trainings.
        Action commitState = declaredComplete ? commitDeclared : () =>
        {
            Reset();
            commitDeclared();
        };

        // A subclass that overrides DeserializeAdditionalData reads AND applies in one step, in stream order, after the
        // options. Its restore keeps that sequential order and is always protected by the rollback snapshot.
        if (OverridesDeserializeAdditionalData())
        {
            byte[] body = inner;
            long bodyStart = ms.Position;
            return new StagedRestore(options, () =>
            {
                commitState();
                AdoptRestoredOptions(options);
                using var replay = new MemoryStream(body);
                replay.Position = bodyStart;
                using var replayReader = new BinaryReader(replay);
                DeserializeAdditionalData(replayReader);
                StageExtensionData(replayReader, out _)();
            }, hasFallibleCommit: true);
        }

        var commitExtension = StageExtensionData(reader, out bool extensionFallible);
        return new StagedRestore(options, () =>
        {
            commitState();
            AdoptRestoredOptions(options);
            commitExtension();
        }, !declaredComplete || declaredFallible || extensionFallible); // The reset above steps a scheduler, which may throw.
    }

    private void AdoptRestoredOptions(OptimizationAlgorithmOptions<T, TInput, TOutput>? options)
    {
        // The base adopts them first so its own state - the shared generator above all - matches what was restored,
        // then the derived class reacts.
        if (options == null) return;
        int? restoredSeed = UsedSeed;
        var calculatorInUse = FitnessCalculator;
        ApplyOptions(options);
        FitnessCalculator = calculatorInUse;
        UpdateOptions(options);
        UsedSeed = restoredSeed;
        if (restoredSeed.HasValue) Random = RandomHelper.CreateSeededRandom(restoredSeed.Value);
    }

    private bool OverridesDeserializeAdditionalData()
    {
        var method = GetType().GetMethod(nameof(DeserializeAdditionalData),
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic,
            binder: null, types: new[] { typeof(BinaryReader) }, modifiers: null);
        return method is not null && method.DeclaringType != typeof(OptimizerBase<T, TInput, TOutput>);
    }

    /// <summary>
    /// Validates restored options before anything is installed. Override to run the checks <see cref="UpdateOptions"/>
    /// would make, so an invalid checkpoint is rejected while the optimizer is still untouched.
    /// </summary>
    /// <param name="options">The options read from the checkpoint.</param>
    protected virtual void ValidateRestoredOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
    }

    /// <summary>
    /// Serializes additional data specific to derived optimizer classes.
    /// </summary>
    /// <param name="writer">The binary writer to use for serialization.</param>
    /// <remarks>
    /// <para>
    /// This protected virtual method allows derived optimizer classes to serialize additional data
    /// beyond what is handled by the base implementation. The base implementation does nothing.
    /// </para>
    /// <para><b>For Beginners:</b> This method allows specialized optimizers to save their unique settings.
    /// 
    /// Think of it as adding extra details to the snapshot:
    /// - The base optimizer saves the common information
    /// - This method lets specialized optimizers save their specific settings
    /// - It's empty in the base class since it doesn't have any special data to save
    /// 
    /// This is part of the extensible design that allows different types of optimizers
    /// to all use the same saving and loading system.
    /// </para>
    /// </remarks>
    protected virtual void SerializeAdditionalData(BinaryWriter writer)
    {
        // Base implementation does nothing
    }

    /// <summary>
    /// Serializes optional extension data after the base and derived optimizer payloads.
    /// </summary>
    /// <param name="writer">The binary writer to use for serialization.</param>
    /// <remarks>
    /// This hook is intentionally separate from <see cref="SerializeAdditionalData"/>
    /// so framework-level optimizer infrastructure can append versioned data without
    /// changing every optimizer-specific serialization layout.
    /// </remarks>
    private protected virtual void SerializeExtensionData(BinaryWriter writer)
    {
        // Base implementation does nothing.
    }

    /// <summary>
    /// Deserializes additional data specific to derived optimizer classes.
    /// </summary>
    /// <param name="reader">The binary reader to use for deserialization.</param>
    /// <remarks>
    /// <para>
    /// This protected virtual method allows derived optimizer classes to deserialize additional data
    /// beyond what is handled by the base implementation. The base implementation does nothing.
    /// </para>
    /// <para><b>For Beginners:</b> This method allows specialized optimizers to load their unique settings.
    /// 
    /// Think of it as reading extra details from the snapshot:
    /// - The base optimizer loads the common information
    /// - This method lets specialized optimizers load their specific settings
    /// - It's empty in the base class since it doesn't have any special data to load
    /// 
    /// This complements the SerializeAdditionalData method to allow different optimizers
    /// to save and load their specialized settings.
    /// </para>
    /// </remarks>
    protected virtual void DeserializeAdditionalData(BinaryReader reader)
    {
        // Base implementation does nothing
    }

    /// <summary>
    /// Reads and validates optional extension data appended by <see cref="SerializeExtensionData"/> without applying it,
    /// and returns the action that applies it. <paramref name="hasFallibleCommit"/> reports whether that action can throw.
    /// </summary>
    /// <param name="reader">The binary reader to use for deserialization.</param>
    /// <remarks>
    /// Implementations must tolerate older payloads where no extension data was present.
    /// </remarks>
    private protected virtual Action StageExtensionData(BinaryReader reader, out bool hasFallibleCommit)
    {
        // Base implementation reads nothing.
        hasFallibleCommit = false;
        return () => { };
    }

    /// <summary>
    /// Updates the optimizer's options with the provided options.
    /// </summary>
    /// <param name="options">The options to apply to this optimizer.</param>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to update their specific options
    /// based on the provided generic optimization options.
    /// </para>
    /// <para><b>For Beginners:</b> This method configures the optimizer with specific settings.
    /// 
    /// Think of it like updating the settings on your device:
    /// - You provide a set of options (settings)
    /// - This method applies those options to the optimizer
    /// - Each type of optimizer will implement this differently based on what options it supports
    /// 
    /// This is important because different optimizers might interpret the same options differently,
    /// or might have additional specialized options.
    /// </para>
    /// <para>
    /// Overriding this is now the EXCEPTION rather than the rule. It used to be abstract, so all 42
    /// concrete optimizers implemented it, and 36 of those implementations were the same eight lines:
    /// downcast the options, assign them to a private typed field, throw otherwise. That field was a
    /// second copy of state the base already owns, and keeping two copies in step is the whole
    /// reason the method existed.
    /// </para>
    /// <para>
    /// Those optimizers now read their typed options through a computed property over
    /// <see cref="Options"/>, so there is no second copy and nothing to synchronise - which also
    /// closed a latent bug, since a constructor written as <c>base(model, options ?? new())</c>
    /// alongside <c>_options = options ?? new()</c> built TWO different default instances whenever
    /// the caller passed null.
    /// </para>
    /// <para>
    /// Override it only to REACT to a new option set - rebuilding a regularizer, updating a kernel,
    /// validating hyperparameters. Six optimizers do. Do not override it merely to hold a typed copy.
    /// </para>
    /// <para>
    /// The empty default is deliberate and is not a silent-skip hazard introduced here. Under the
    /// previous abstract contract every optimizer was forced to implement the method, and 33 of the
    /// 34 that own adaptive parameters still did not re-seed them from the new options - only
    /// LionOptimizer did. Compulsion produced boilerplate, not correctness. Nothing statically
    /// distinguishes an optimizer that must react from one that need not, so the obligation is
    /// documented here rather than pretended away by a signature.
    /// </para>
    /// </remarks>
    protected virtual void UpdateOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
    }

    /// <summary>
    /// Performs a single optimization step, updating the model parameters based on gradients.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method performs one iteration of parameter updates. The default implementation
    /// throws a NotImplementedException, and gradient-based optimizers should override this method
    /// to implement their specific parameter update logic.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is like taking one small step toward a better model.
    /// After calculating how wrong the model is (gradients), this method adjusts the
    /// model's parameters slightly to make it more accurate.
    ///
    /// Think of it like adjusting a recipe:
    /// 1. You taste the dish (check model performance)
    /// 2. You determine what needs changing (calculate gradients)
    /// 3. You adjust the ingredients (this Step method updates parameters)
    /// 4. Repeat until the dish tastes good (model is accurate)
    ///
    /// Most training loops call this method many times, each time making the model
    /// a little bit better.
    /// </para>
    /// </remarks>
    public virtual void Step()
    {
        throw new NotSupportedException(
            $"Step() is not supported by {GetType().Name}. " +
            "This optimizer is a non-gradient-based optimizer (e.g. evolutionary / black-box / Bayesian search) — " +
            "use the Optimize() method instead. Gradient-based optimizers (Adam, SGD, AdamW, etc.) override Step() in the derived class.");
    }

    /// <summary>
    /// Calculates the parameter update based on the provided gradients.
    /// </summary>
    /// <param name="gradients">The gradients used to compute the parameter updates.</param>
    /// <returns>The calculated parameter updates as a dictionary mapping parameter names to their update vectors.</returns>
    public virtual Dictionary<string, Vector<T>> CalculateUpdate(Dictionary<string, Vector<T>> gradients)
    {
        throw new NotSupportedException(
            $"CalculateUpdate() is not supported by {GetType().Name}. " +
            "This optimizer is a non-gradient-based optimizer (e.g. evolutionary / black-box / Bayesian search) — " +
            "use the Optimize() method instead. Gradient-based optimizers (Adam, SGD, AdamW, etc.) override CalculateUpdate() in the derived class.");
    }

    /// <summary>
    /// Gets the current options for this optimizer.
    /// </summary>
    /// <returns>The current optimization algorithm options.</returns>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to return their current
    /// configuration options.
    /// </para>
    /// <para><b>For Beginners:</b> This method retrieves the current settings of the optimizer.
    ///
    /// It's like checking the current configuration of your device:
    /// - It returns all the settings that control how the optimizer behaves
    /// - Each type of optimizer will implement this differently to return its specific settings
    ///
    /// This is useful for:
    /// - Seeing what settings are currently active
    /// - Making a copy of settings to modify and apply later
    /// - Comparing settings between different optimizers
    /// </para>
    /// </remarks>
    public abstract OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions();

    /// <summary>
    /// Calculates the parameter updates based on the gradients.
    /// </summary>
    /// <param name="gradients">The gradients of the loss function with respect to the parameters.</param>
    /// <param name="parameters">The current parameter values.</param>
    /// <returns>The updates to be applied to the parameters.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This base implementation returns the gradients as-is,
    /// which represents vanilla gradient descent. Derived classes should override this
    /// to implement specific optimization algorithms (like Adam, SGD with momentum, etc.).</para>
    /// </remarks>
    public virtual Vector<T> CalculateUpdate(Vector<T> gradients, Vector<T> parameters)
    {
        // Base implementation: return gradients as-is (vanilla gradient descent)
        // Derived classes should override this for specific optimization algorithms
        return gradients;
    }

    /// <summary>
    /// Initializes a random solution within the given bounds.
    /// </summary>
    /// <param name="lowerBounds">Lower bounds for each parameter.</param>
    /// <param name="upperBounds">Upper bounds for each parameter.</param>
    /// <returns>A vector representing a random solution.</returns>
    protected virtual Vector<T> InitializeRandomSolution(Vector<T> lowerBounds, Vector<T> upperBounds)
    {
        if (lowerBounds == null) throw new ArgumentNullException(nameof(lowerBounds));
        if (upperBounds == null) throw new ArgumentNullException(nameof(upperBounds));
        if (lowerBounds.Length != upperBounds.Length)
            throw new ArgumentException("Lower and upper bounds must have the same length");

        // Validate bounds: the first dimension whose range (upper - lower) is negative, if any.
        if (lowerBounds.Length > 0)
        {
            var ranges = Engine.Subtract(upperBounds, lowerBounds).AsTensor();
            if (NumOps.LessThan(Engine.TensorMinValue(ranges), NumOps.Zero))
            {
                // ArgMax over the 0/1 "negative range" mask is its first 1.
                int i = Engine.TensorArgMax(Engine.TensorLessThan(ranges, NumOps.Zero), 0).AsSpan()[0];
                throw new ArgumentException(
                    $"Lower bound ({lowerBounds[i]}) is greater than upper bound ({upperBounds[i]}) at dimension {i}.",
                    nameof(lowerBounds));
            }
        }

        var solution = new Vector<T>(lowerBounds.Length);
        for (int i = 0; i < lowerBounds.Length; i++)
        {
            // Generate random value between lower and upper bounds
            var range = NumOps.Subtract(upperBounds[i], lowerBounds[i]);
            var randomFraction = NumOps.FromDouble(Random.NextDouble());
            var randomValue = NumOps.Add(lowerBounds[i], NumOps.Multiply(range, randomFraction));
            solution[i] = randomValue;
        }
        return solution;
    }

    /// <summary>
    /// When true, <see cref="InitializeWorkingSolution"/> refines the bound model's current parameters instead of
    /// seeding parameter-vector models with data-derived random values. Set by internal callers that bind a model
    /// which already holds meaningful weights (federated local training starts from the global model).
    /// </summary>
    internal bool WarmStartFromBoundModel { get; set; }

    /// <summary>
    /// Called at the start of every optimization run, before <paramref name="model"/> becomes the working solution.
    /// </summary>
    private protected virtual void OnWorkingSolutionInitializing(IFullModel<T, TInput, TOutput> model)
    {
    }

    /// <summary>
    /// Initializes a random solution by computing lower and upper bounds from training data.
    /// </summary>
    /// <param name="trainingData">The training data used to compute bounds.</param>
    /// <returns>A model with randomly initialized parameters within the computed bounds.</returns>
    /// <remarks>
    /// <para>
    /// This method computes proper lower and upper bounds from the training data:
    /// - Lower bounds: minimum value for each feature across all training samples
    /// - Upper bounds: maximum value for each feature across all training samples
    /// </para>
    /// <para>
    /// This ensures valid random initialization where lower &lt; upper for proper random solution generation.
    /// </para>
    /// <para><b>For Beginners:</b> Instead of you having to manually specify lower and upper bounds,
    /// this method analyzes your training data to find the minimum and maximum values for each feature,
    /// then creates random parameters somewhere within those ranges.</para>
    /// </remarks>
    /// <summary>
    /// Returns the working solution that single-trajectory optimizers
    /// (Adam / SGD / RMSProp / LBFGS / etc.) train in place.
    /// </summary>
    /// <param name="trainingData">The training data — used to derive
    /// random parameter init for genuinely uninitialized models that need it.</param>
    /// <returns>The user's model reference (NOT a clone) — the optimizer's
    /// per-iteration <c>UpdateSolution</c> mutates this instance directly.</returns>
    /// <remarks>
    /// <para>
    /// Single-trajectory optimizers maintain one current solution that they
    /// refine over iterations. The PyTorch / TensorFlow / Keras semantic is
    /// that the model the user passed to <c>ConfigureModel</c> IS the model
    /// that gets trained — same reference, mutated in place. Without this,
    /// <c>AiModelResult.Model</c> is a different instance from the user's
    /// reference and direct vs facade prediction paths diverge (issue #1267).
    /// </para>
    /// <para>
    /// For models that don't support parameter init (decision trees, etc.):
    /// returns the user's model as-is. The structural-training subclass takes
    /// over and trains the model in place.
    /// </para>
    /// <para>
    /// For models with already-initialized parameters (NN with Xavier, fine-
    /// tuning a warm-started model): returns the user's model as-is. The
    /// user-chosen init is preserved — Adam refines from there.
    /// </para>
    /// <para>
    /// For genuinely-uninitialized parameter-vector models (e.g., a fresh
    /// linear regression with no coefficients yet): seeds the user's model
    /// in place with data-derived random parameters. No clone allocated.
    /// </para>
    /// <para>
    /// Population optimizers (PSO, Bayesian, CMAES, GA, DE, …) must NOT call
    /// this method — they need genuinely-distinct instances per swarm member.
    /// They call <see cref="SpawnIndividual"/> instead, which produces a Clone.
    /// </para>
    /// </remarks>
    protected virtual IFullModel<T, TInput, TOutput> InitializeWorkingSolution(TInput trainingData)
    {
        var solution = PrepareWorkingSolution(trainingData);
        // Processes share out whole samples, so one sample is one row for them.
        DataParallel?.Begin(solution, OneSampleOf(trainingData) is { } sample ? WithSampleAxis<TInput>(sample) : trainingData, ShuffleSeed);
        return solution;
    }

    /// <summary><paramref name="data"/> when it is one sample of the network this optimizer trains, such as one sequence;
    /// otherwise <c>null</c>.</summary>
    private protected Tensor<T>? OneSampleOf(TInput data)
    {
        var model = _model;
        while (model is DistributedTraining.IShardedModel<T, TInput, TOutput> sharded) model = sharded.WrappedModel;
        return data is Tensor<T> sample && model is NeuralNetworks.NeuralNetworkBase<T> network && network.IsOneSample(sample)
            ? sample : null;
    }

    /// <summary>One sample as a batch of one: the same values with a first axis of length 1.</summary>
    private protected static TData WithSampleAxis<TData>(Tensor<T> sample)
    {
        object batch = sample.Reshape(new[] { 1 }.Concat(sample.Shape.ToArray()).ToArray());
        return (TData)batch;
    }

    /// <summary>
    /// The other processes this optimizer trains with, or <c>null</c> when it trains alone. The builder sets it for the
    /// length of a build.
    /// </summary>
    internal DistributedTraining.DataParallelRun<T, TInput, TOutput>? DataParallel { get; set; }

    /// <summary>The configured seed of the batch order, or <c>null</c> without one.</summary>
    private protected virtual int? ShuffleSeed => null;

    private IFullModel<T, TInput, TOutput> PrepareWorkingSolution(TInput trainingData)
    {
        if (trainingData == null) throw new ArgumentNullException(nameof(trainingData));

        // A run without a configured seed gets one of its own, which all its batches are shuffled from. A configured
        // seed starts its stream again with every run, except in a warm start, which goes on where the last run ended.
        BeginRun();
        if (!Options.Seed.HasValue || !WarmStartFromBoundModel) Random = StartRunSeed();

        var model = RequireModel();
        OnWorkingSolutionInitializing(model);
        var parameterizable = InterfaceGuard.Parameterizable(model);

        // Decision trees, meta classifiers, untrained clustering models, etc.:
        // they learn their structure during training, not via parameter injection.
        // Return the user's model as-is — the structural-training path mutates it.
        if (!parameterizable.SupportsParameterInitialization)
        {
            return model;
        }

        // Warm start requested by an internal caller (e.g. federated local training, whose bound model
        // already holds the round's global weights): refine the bound parameters instead of reseeding them.
        if (WarmStartFromBoundModel)
        {
            return model;
        }

        // For neural networks, the constructor's Xavier/He/etc. initializer
        // has already populated weight magnitudes proportional to 1/√fanIn —
        // exactly the scale the layers expect. Re-randomizing those weights
        // from training-data feature ranges (e.g. [0, 255] for byte input,
        // or [0, 1] for normalized features) replaces well-chosen initial
        // weights with values orders of magnitude too large or too small,
        // and the optimizer cannot recover from that starting point in
        // any reasonable budget. Closes #1267.
        //
        // SCOPE: This skip is NN-specific. For non-NN parametric models
        // (linear regression, polynomial regression, classical optimizers
        // operating in feature space) the data-derived random init IS the
        // right behavior — gating on `model is INeuralNetwork<T>` preserves
        // that. Single-trajectory path returns the in-place user model;
        // population diversity is handled in SpawnIndividual via Gaussian
        // perturbation (review-comment #1265.hc85).
        if (model is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return model;
        }

        // Genuinely-uninitialized parameter-vector model: seed it in place with
        // data-derived random parameters drawn from feature ranges. This is
        // appropriate for shallow linear/ridge models where the parameter space
        // IS the feature space — uniform [feature_min, feature_max] is a
        // reasonable starting point.
        var randomParams = BuildDataDerivedRandomParameters(trainingData, parameterizable.ParameterCount);
        randomParams = parameterizable.SanitizeParameters(randomParams);
        parameterizable.SetParameters(randomParams);
        return model;
    }

    /// <summary>
    /// Spawns a fresh independent solution that population optimizers
    /// (PSO / Bayesian / CMAES / GA / DE / SA / AntColony / …) add to their
    /// swarm or population.
    /// </summary>
    /// <param name="trainingData">The training data — used to derive random
    /// parameter init for genuinely uninitialized models that need it.</param>
    /// <returns>A Clone of the user's model with random parameters applied
    /// when appropriate. Each call returns a NEW instance — population
    /// optimizers can store N of these in a list without aliasing.</returns>
    /// <remarks>
    /// <para>
    /// Population optimizers genuinely need distinct model instances — each
    /// swarm member / population individual is evaluated and updated
    /// independently, so they cannot share a reference. This method always
    /// returns a fresh Clone.
    /// </para>
    /// <para>
    /// Single-trajectory optimizers (Adam, SGD, etc.) must NOT call this — it
    /// allocates an unnecessary clone and breaks the user-model-is-trained-in-
    /// place contract. They call <see cref="InitializeWorkingSolution"/> instead.
    /// </para>
    /// </remarks>
    protected virtual IFullModel<T, TInput, TOutput> SpawnIndividual(TInput trainingData)
    {
        if (trainingData == null) throw new ArgumentNullException(nameof(trainingData));

        var model = RequireModel();
        var parameterizable = InterfaceGuard.Parameterizable(model);

        // Models that don't support parameter init: clone the user's model
        // and let the structural-training path build out the cloned individual.
        if (!parameterizable.SupportsParameterInitialization)
        {
            return model.Clone();
        }

        // For neural networks, the clone preserves the user's chosen init
        // (Xavier/He) at the right magnitude. But returning identical clones
        // would give the population zero diversity — every member of a
        // PSO swarm / DE generation / GA cohort starts from the SAME point
        // and the meta-search degenerates. Add small Gaussian perturbations
        // to each individual's parameter vector — scaled to ~10% of the
        // per-parameter magnitude — so the population explores the basin
        // around the user's well-initialized weights without escaping
        // into the wrong scale regime. Closes review-comment #1265.hc85.
        //
        // For non-NN parametric models, retain the legacy data-derived
        // randomization path so PSO / Differential Evolution / Bayesian
        // can spread their initial swarm/population across the feature
        // space as before.
        if (model is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            var nnClone = model.Clone();
            var nnCloneParameterizable = InterfaceGuard.Parameterizable(nnClone);
            // Skip perturbation when ParameterCount==0 (lazy NN that hasn't
            // materialized yet). Diversity will come from each candidate's
            // own first-forward materialization in that case.
            if (nnCloneParameterizable.ParameterCount > 0)
            {
                var current = nnCloneParameterizable.GetParameters();
                var perturbed = new Vector<T>(current.Length);
                // The shared generator, so a seeded run perturbs identically. A fresh secure
                // generator here would reintroduce the nondeterminism Options.Seed exists to
                // remove, and this perturbation seeds every candidate the search starts from.
                var rng = Random;
                for (int i = 0; i < current.Length; i++)
                {
                    // Gaussian noise ~ N(0, σ²) where σ = max(|current[i]|, ε) * 0.1.
                    // Box-Muller transform: two uniforms → one Gaussian. The
                    // ε=1e-3 floor keeps zero-init biases / fresh-allocated
                    // tensors from getting bit-identical zero perturbations
                    // (which would also produce zero diversity).
                    double u1 = rng.NextDouble();
                    double u2 = rng.NextDouble();
                    if (u1 < 1e-15) u1 = 1e-15; // log(0) guard
                    double gaussian = System.Math.Sqrt(-2.0 * System.Math.Log(u1)) * System.Math.Cos(2.0 * System.Math.PI * u2);
                    double currentDouble = Convert.ToDouble(current[i]);
                    double sigma = System.Math.Max(System.Math.Abs(currentDouble), 1e-3) * 0.1;
                    double noisy = currentDouble + gaussian * sigma;
                    perturbed[i] = NumOps.FromDouble(noisy);
                }
                nnCloneParameterizable.SetParameters(perturbed);
            }
            return nnClone;
        }

        // Genuinely-uninitialized parameter-vector model: clone and seed
        // with data-derived random parameters.
        var clone = model.Clone();
        var cloneParameterizable = InterfaceGuard.Parameterizable(clone);
        var randomParams = BuildDataDerivedRandomParameters(trainingData, cloneParameterizable.ParameterCount);
        randomParams = cloneParameterizable.SanitizeParameters(randomParams);
        cloneParameterizable.SetParameters(randomParams);
        return clone;
    }

    /// <summary>
    /// Computes data-derived random parameter bounds and samples a vector
    /// of length <paramref name="parameterCount"/> uniformly in those bounds.
    /// Used by both <see cref="InitializeWorkingSolution"/> and
    /// <see cref="SpawnIndividual"/> for the genuinely-uninitialized branch.
    /// </summary>
    private Vector<T> BuildDataDerivedRandomParameters(TInput trainingData, long parameterCount)
    {
        Vector<T> lowerBounds;
        Vector<T> upperBounds;

        if (trainingData is Matrix<T> matrix)
        {
            if (matrix.Rows == 0)
                throw new ArgumentException("Training data matrix cannot be empty", nameof(trainingData));
            if (matrix.Columns == 0)
                throw new ArgumentException("Training data matrix must have at least one column", nameof(trainingData));

            int features = matrix.Columns;
            int paramCount = (int)parameterCount;
            // If the model is untrained (ParameterCount is less than the number of features),
            // infer the correct parameter count from the input dimensions.
            // For regression models: paramCount = features + 1 (for intercept) is typical.
            if (paramCount < features)
            {
                paramCount = features + 1;
            }

            // Per-feature range (column min/max), and the range over every feature for the extra parameters.
            var engine = Engine;
            int[] rowAxis = { 0 };
            var data = engine.Reshape(matrix.ToRowVector().AsTensor(), new[] { matrix.Rows, features });
            var featureMaxs = engine.ReduceMax(data, rowAxis, keepDims: false);
            var featureMins = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(data), rowAxis, keepDims: false));

            lowerBounds = FilledVector(paramCount, engine.TensorMinValue(featureMins));
            upperBounds = FilledVector(paramCount, engine.TensorMaxValue(featureMaxs));
            featureMins.AsSpan().CopyTo(lowerBounds.AsWritableSpan());
            featureMaxs.AsSpan().CopyTo(upperBounds.AsWritableSpan());
        }
        else if (trainingData is Vector<T> vector)
        {
            if (vector.Length == 0)
                throw new ArgumentException("Training data vector cannot be empty", nameof(trainingData));

            int paramCount = (int)parameterCount;
            if (paramCount < 1) paramCount = 1;
            lowerBounds = FilledVector(paramCount, Engine.TensorMinValue(vector.AsTensor()));
            upperBounds = FilledVector(paramCount, Engine.TensorMaxValue(vector.AsTensor()));
        }
        else
        {
            int paramCount = (int)parameterCount;
            if (paramCount < 1) paramCount = 1;
            lowerBounds = FilledVector(paramCount, NumOps.FromDouble(-10.0));
            upperBounds = FilledVector(paramCount, NumOps.FromDouble(10.0));
        }

        return InitializeRandomSolution(lowerBounds, upperBounds);
    }

    /// <summary>
    /// Mean absolute deviation of a population from its per-coordinate mean, averaged over every member and every
    /// coordinate: (1 / (count * dimension)) * sum_k sum_i |x_k,i - mean_i|. The derivative-free searches stop when
    /// this falls below their tolerance.
    /// </summary>
    /// <remarks>
    /// The deviation is separable over coordinates, so it is computed over blocks of coordinates holding at most
    /// <see cref="MaxPopulationBlockElements"/> population values; the temporaries stay bounded however many
    /// coordinates the search has, instead of copying the whole population again.
    /// </remarks>
    private protected double PopulationMeanAbsoluteDeviation(IReadOnlyList<Vector<T>> points, int dimension)
    {
        int count = points.Count;
        if (count == 0 || dimension <= 0) return 0.0;

        var engine = Engine;
        T countValue = NumOps.FromDouble(count);
        int blockWidth = Math.Max(1, Math.Min(dimension, MaxPopulationBlockElements / count));
        var buffer = new Vector<T>(count * blockWidth);
        // The block sums stay on the engine and convert to double once, after the loop.
        Tensor<T>? total = null;
        for (int start = 0; start < dimension; start += blockWidth)
        {
            int width = Math.Min(blockWidth, dimension - start);
            var block = width == blockWidth ? buffer : new Vector<T>(count * width);
            var blockSpan = block.AsWritableSpan();
            for (int k = 0; k < count; k++)
            {
                points[k].AsSpan().Slice(start, width).CopyTo(blockSpan.Slice(k * width, width));
            }

            var members = engine.Reshape(block.AsTensor(), new[] { count, width });
            var mean = engine.TensorDivideScalar(engine.ReduceSum(members, new[] { 0 }, keepDims: true), countValue);
            var centered = engine.TensorSubtract(members, engine.TensorBroadcastTo(mean, new[] { count, width }));
            var blockTotal = engine.ReduceSum(engine.TensorAbs(centered), null);
            total = total is null ? blockTotal : engine.TensorAdd(total, blockTotal);
        }

        return total is null ? 0.0 : NumOps.ToDouble(total.GetFlat(0)) / ((double)count * dimension);
    }

    /// <summary>Upper bound on the population values one convergence-check block copies (4 MB of doubles).</summary>
    private const int MaxPopulationBlockElements = 1 << 19;

    /// <summary>A vector of <paramref name="length"/> copies of <paramref name="value"/>.</summary>
    private static Vector<T> FilledVector(int length, T value)
    {
        var vector = new Vector<T>(length);
        vector.Fill(value);
        return vector;
    }

    /// <summary>
    /// Legacy entry point. Existing optimizer implementations call this; new
    /// code should call <see cref="InitializeWorkingSolution"/> for single-
    /// trajectory optimizers or <see cref="SpawnIndividual"/> for population
    /// optimizers. This wrapper preserves backward compatibility for any
    /// out-of-tree optimizer subclass that overrode the original method —
    /// it now routes through <see cref="SpawnIndividual"/> (clone semantic),
    /// which is the safer of the two for unknown call-site intent.
    /// </summary>
    /// <remarks>
    /// All in-tree optimizers have been migrated. This method exists only to
    /// preserve the protected-virtual contract for external subclasses.
    /// </remarks>
    protected virtual IFullModel<T, TInput, TOutput> InitializeRandomSolution(TInput trainingData)
    {
        return SpawnIndividual(trainingData);
    }

    /// <summary>
    /// Saves the optimizer state to a file.
    /// </summary>
    /// <param name="filePath">The path where the optimizer should be saved.</param>
    /// <remarks>
    /// <para>
    /// This method saves the complete state of the optimizer, including all configuration options
    /// and any optimizer-specific data, to a file.
    /// </para>
    /// <para><b>For Beginners:</b> This saves your optimizer's current settings and state to a file.
    ///
    /// Think of it like saving your progress:
    /// - It captures all the optimizer's settings and current state
    /// - This can be loaded later to resume optimization or reuse the same settings
    /// - It's useful for checkpointing long-running optimizations
    /// </para>
    /// </remarks>
    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        var model = RequireModel();
        return new[] { (int)InterfaceGuard.Parameterizable(model).ParameterCount };
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        var model = RequireModel();
        return new[] { (int)InterfaceGuard.Parameterizable(model).ParameterCount };
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        return DynamicShapeInfo.None;
    }


    /// <inheritdoc />
    public virtual void SaveModel(string filePath)
    {
        byte[] serializedData = Serialize();
        byte[] envelopedData = ModelFileHeader.WrapWithHeader(
            serializedData, this, GetInputShape(), GetOutputShape(), SerializationFormat.Binary);
        File.WriteAllBytes(filePath, envelopedData);
    }

    /// <summary>
    /// Loads the optimizer state from a file.
    /// </summary>
    /// <param name="filePath">The path to the file containing the saved optimizer.</param>
    /// <remarks>
    /// <para>
    /// This method loads the complete state of the optimizer from a file, including all configuration
    /// options and any optimizer-specific data.
    /// </para>
    /// <para><b>For Beginners:</b> This loads a previously saved optimizer from a file.
    ///
    /// It's like loading a saved game:
    /// - It restores all the optimizer's settings and state
    /// - You can continue optimization from where you left off
    /// - You can reuse optimizer configurations that worked well previously
    /// </para>
    /// </remarks>
    public virtual void LoadModel(string filePath)
    {
        byte[] serializedData = File.ReadAllBytes(filePath);

        // Extract payload from AIMF envelope if present, otherwise assume legacy raw format
        if (ModelFileHeader.HasHeader(serializedData))
        {
            serializedData = ModelFileHeader.ExtractPayload(serializedData);
        }

        Deserialize(serializedData);
    }

    /// <summary>
    /// Bookkeeping shared by every derivative-free <c>Minimize</c>: it validates the arguments,
    /// counts evaluations, and remembers the best point seen.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The search methods differ enormously in how they propose points and not at all in what they
    /// do with the answers, so the second half lives here. Keeping the best point separately also
    /// matters for correctness: a population method's final population need not contain its best
    /// member, and an annealing schedule deliberately accepts worse points, so "where it ended" and
    /// "the best it found" are different questions.
    /// </para>
    /// </remarks>
    protected sealed class DerivativeFreeSearch
    {
        private readonly Func<Vector<T>, T> _objective;
        private readonly INumericOperations<T> _numOps;

        /// <summary>Wraps a caller's objective for a single minimization.</summary>
        /// <param name="objective">The function being minimized.</param>
        /// <param name="numOps">Arithmetic for the numeric type in play.</param>
        /// <param name="start">The starting point, which is evaluated immediately.</param>
        public DerivativeFreeSearch(
            Func<Vector<T>, T> objective, INumericOperations<T> numOps, Vector<T> start)
        {
            _objective = objective;
            _numOps = numOps;

            BestPoint = start.Clone();
            BestValue = Evaluate(start);
        }

        /// <summary>The lowest point found so far.</summary>
        public Vector<T> BestPoint { get; private set; }

        /// <summary>Its value.</summary>
        public T BestValue { get; private set; }

        /// <summary>How many times the objective has been called.</summary>
        public int Evaluations { get; private set; }

        /// <summary>Evaluates the objective and records the point if it is the best so far.</summary>
        /// <param name="point">Where to evaluate.</param>
        /// <returns>The objective there.</returns>
        public T Evaluate(Vector<T> point)
        {
            Evaluations++;
            T value = _objective(point);

            // A non-finite value is not an improvement however it compares: NaN loses every
            // comparison, which would silently make it the best point on some orderings.
            double asDouble = Convert.ToDouble(value);
            if (double.IsNaN(asDouble)) return value;

            if (Evaluations == 1 || _numOps.LessThan(value, BestValue))
            {
                BestValue = value;
                BestPoint = point.Clone();
            }

            return value;
        }
    }

    /// <summary>
    /// Validates the arguments every derivative-free <c>Minimize</c> takes.
    /// </summary>
    /// <param name="initialParameters">The starting point.</param>
    /// <param name="objective">The function to minimize.</param>
    /// <param name="maxIterations">The iteration budget.</param>
    /// <param name="tolerance">The convergence threshold each method stops on.</param>
    /// <exception cref="ArgumentNullException">When either reference argument is null.</exception>
    /// <exception cref="ArgumentException">
    /// When the starting point is empty, the budget is not positive, or the tolerance is negative or not finite.
    /// </exception>
    /// <remarks>
    /// A NaN tolerance compares false against everything, so it silently disables the stopping test (differential
    /// evolution never stops on spread) or the search itself (simulated annealing's temperature floor).
    /// </remarks>
    protected static void ValidateMinimizeArguments(
        Vector<T> initialParameters, Func<Vector<T>, T> objective, int maxIterations, T tolerance)
    {
        Guard.NotNull(initialParameters);
        Guard.NotNull(objective);

        if (initialParameters.Length == 0)
        {
            throw new ArgumentException(
                "Initial parameters must contain at least one element.",
                nameof(initialParameters));
        }

        if (maxIterations <= 0)
        {
            throw new ArgumentException(
                $"Maximum iterations must be positive, got {maxIterations}.",
                nameof(maxIterations));
        }

        double toleranceValue = Convert.ToDouble(tolerance);
        if (double.IsNaN(toleranceValue) || double.IsInfinity(toleranceValue) || toleranceValue < 0.0)
        {
            throw new ArgumentException(
                $"Tolerance must be a finite, non-negative number, got {toleranceValue}.",
                nameof(tolerance));
        }
    }

    /// <summary>
    /// A random source for a search, seeded from the options when a seed was given.
    /// </summary>
    /// <returns>A generator, reproducible exactly when <c>Options.Seed</c> is set.</returns>
    /// <remarks>
    /// Every method here is stochastic, so a run is a random variable. One that cannot be repeated
    /// cannot be debugged, and a benchmark from a single unrepeatable run says more about its seed
    /// than about the method.
    /// </remarks>
    protected Random CreateSearchRandom() => Random = StartRunSeed();

    /// <summary>Starts a run of a search: what an earlier run left behind is cleared, and the run gets its seed.</summary>
    /// <returns>The random stream of the run.</returns>
    private protected Random StartRun()
    {
        BeginRun();
        return StartRunSeed();
    }

    /// <summary>
    /// Clears what an earlier <see cref="Optimize"/> of this instance left behind, so that a second run gives what a new
    /// instance would: adapted rates, moments, schedules and histories start over.
    /// </summary>
    /// <remarks>
    /// The first run keeps the state it finds, because it may come from a file. A warm start continues the last run.
    /// </remarks>
    private void BeginRun()
    {
        RestoreRunSettings();
        if (_hasRun && !WarmStartFromBoundModel) Reset();
        _hasRun = true;

        // Some methods adapt a setting itself while they run (ADMM's penalty, for example).
        var options = Options;
        var settings = options.GetType()
            .GetProperties(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance)
            .Where(p => p.CanRead && p.CanWrite && p.GetIndexParameters().Length == 0
                && (p.PropertyType == typeof(double) || p.PropertyType == typeof(int)))
            .Select(p => (Property: p, Value: p.GetValue(options)))
            .ToArray();
        _restoreRunSettings = () =>
        {
            foreach (var (property, value) in settings)
            {
                if (!Equals(property.GetValue(options), value)) property.SetValue(options, value);
            }
        };
    }

    /// <summary>Puts back the settings that a run changed, once.</summary>
    private void RestoreRunSettings()
    {
        var restore = _restoreRunSettings;
        _restoreRunSettings = null;
        restore?.Invoke();
    }

    /// <summary>
    /// Chooses the seed of a new run, the configured one or else a random one, records it in <see cref="UsedSeed"/> and
    /// returns a stream started from it.
    /// </summary>
    private protected Random StartRunSeed()
    {
        int? configured = Options.Seed ?? (AiDotNet.Tensors.Engines.AiDotNetEngine.DeterministicMode ? 0 : (int?)null);
        var random = AiDotNet.Helpers.FitSeed.Start(configured, out int usedSeed);
        UsedSeed = usedSeed;
        return random;
    }

    /// <summary>
    /// A standard normal sample, by the Box-Muller transform.
    /// </summary>
    /// <param name="random">The generator to draw from.</param>
    /// <returns>One draw from a Gaussian of mean zero and variance one.</returns>
    /// <remarks>
    /// <see cref="Random.NextDouble"/> gives a uniform draw, and every method in this family wants
    /// Gaussian ones. Box and Muller (1958) is the standard conversion; the small offset keeps the
    /// logarithm away from zero, which the uniform draw can legitimately return.
    /// </remarks>
    protected static double NextGaussian(Random random)
    {
        double first = random.NextDouble();
        double second = random.NextDouble();

        return Math.Sqrt(-2.0 * Math.Log(first + 1e-12)) * Math.Cos(2.0 * Math.PI * second);
    }

}

/// <summary>Tells whether an optimizer was given its model when it was constructed.</summary>
/// <remarks>
/// A model's constructor that builds its own default optimizer passes itself; an optimizer a caller made and handed to
/// that constructor could not, because the model did not exist yet. Copying a model relies on telling the two apart.
/// </remarks>
internal interface IModelBoundAtConstruction
{
    /// <summary>Whether the optimizer's constructor received a model.</summary>
    bool ModelBoundAtConstruction { get; }
}
