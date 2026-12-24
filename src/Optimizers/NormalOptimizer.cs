using Newtonsoft.Json;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements a normal optimization algorithm with adaptive parameters.
/// </summary>
/// <remarks>
/// <para>
/// The NormalOptimizer uses a combination of random search and adaptive parameter tuning to find optimal solutions.
/// It incorporates elements from genetic algorithms but operates on a single solution at a time.
/// </para>
/// <para><b>For Beginners:</b>
/// Imagine you're trying to find the highest peak in a mountain range, but you can't see very far.
/// This optimizer is like a hiker who starts at random spots, climbs to the nearest peak, and then jumps to another random spot.
/// The hiker learns from each climb and adjusts their strategy (like how far to jump or how carefully to look around) based on whether they're finding higher peaks or not.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class NormalOptimizer<T, TInput, TOutput> : OptimizerBase<T, TInput, TOutput>
{
    /// <summary>
    /// Options specific to the normal optimizer, including parameters inherited from genetic algorithms.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private GeneticAlgorithmOptimizerOptions<T, TInput, TOutput> _normalOptions => (GeneticAlgorithmOptimizerOptions<T, TInput, TOutput>)Options;
    private int _configuredMinFeatures;
    // Effective upper bound for the adaptive feature-selection range. Equals the
    // user-configured MaximumFeatures when explicitly set; otherwise totalFeatures
    // (set inside Optimize once XTrain is known). The adaptive update at
    // UpdateFeatureSelectionParameters previously used `_normalOptions.MaximumFeatures`
    // directly, which is 0 by default and made the "else" branch produce
    // MinimumFeatures = -1 via `_normalOptions.MaximumFeatures - 1 = -1`. That negative
    // bound then propagated through RandomlySelectFeatures, letting the optimizer pick
    // 1- or 2-feature subsets of a 4-feature dataset and silently breaking Lasso/ENet
    // builder roundtrips (Integration R).
    private int _configuredMaxFeatures;

    // What the last run made of these settings; null before the first run. The options keep the configured values,
    // because another optimizer may use the same options object.
    [AiDotNet.Attributes.Buffer]
    private int? _minimumFeatures;
    [AiDotNet.Attributes.Buffer]
    private int? _maximumFeatures;
    [AiDotNet.Attributes.Buffer]
    private double? _explorationRate;

    private protected override int MinimumFeaturesInUse => _minimumFeatures ?? Options.MinimumFeatures;
    private protected override int MaximumFeaturesInUse => _maximumFeatures ?? Options.MaximumFeatures;
    private protected override double ExplorationRateInUse => _explorationRate ?? Options.ExplorationRate;

    /// <summary>
    /// Initializes a new instance of the NormalOptimizer class.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This constructor sets up the NormalOptimizer with the provided options and dependencies.
    /// If no options are provided, it uses default settings.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like preparing for your hike. You're deciding what equipment to bring, how long you'll hike for,
    /// and setting up rules for how you'll explore the mountain range.
    /// </para>
    /// </remarks>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The optimization options.</param>
    /// <param name="engine">The computation engine (CPU or GPU) for vectorized operations.</param>
    public NormalOptimizer(IFullModel<T, TInput, TOutput>? model, GeneticAlgorithmOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Whether the feature bounds make this optimizer train on subsets of the features. Unset bounds mean every
    /// feature, and an earlier <see cref="Optimize"/> call may have filled them in with the feature count.
    /// </summary>
    internal bool SearchesFeatures(int totalFeatures)
        => (Options.MinimumFeatures > 0 && Options.MinimumFeatures < totalFeatures)
            || (Options.MaximumFeatures > 0 && Options.MaximumFeatures < totalFeatures);

    /// <summary>
    /// Performs the optimization process.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method implements the main optimization loop. It generates random solutions,
    /// evaluates them, and keeps track of the best solution found. It also adapts its parameters
    /// based on the performance of each solution.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is your actual hike through the mountain range. You're repeatedly:
    /// 1. Picking a random spot to start from.
    /// 2. Climbing to the nearest peak and measuring its height.
    /// 3. Remembering the highest peak you've found so far.
    /// 4. Adjusting your strategy based on whether you're finding higher peaks or not.
    /// 5. Deciding whether to keep going or stop if you think you've found the highest peak.
    /// </para>
    /// </remarks>
    /// <param name="inputData">The input data for the optimization process.</param>
    /// <returns>The result of the optimization process.</returns>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        Random = StartRun();
        ValidationHelper<T>.ValidateInputData(inputData);

        // Initialize feature bounds if not explicitly configured
        int totalFeatures = InputHelper<T, TInput>.GetInputSize(inputData.XTrain);
        // These bounds also cap the adaptive updates, which move this run's own copies and leave the options alone.
        _configuredMaxFeatures = Options.MaximumFeatures > 0 ? Options.MaximumFeatures : totalFeatures;
        _configuredMinFeatures = Options.MinimumFeatures > 0 ? Options.MinimumFeatures : Math.Max(1, totalFeatures);
        _maximumFeatures = _configuredMaxFeatures;
        _minimumFeatures = _configuredMinFeatures;
        _explorationRate = null;

        var bestStepData = new OptimizationStepData<T, TInput, TOutput>
        {
            Solution = ModelHelper<T, TInput, TOutput>.CreateDefaultModel(),
            FitnessScore = FitnessCalculator.IsHigherScoreBetter ? NumOps.MinValue : NumOps.MaxValue
        };
        var previousStepData = new OptimizationStepData<T, TInput, TOutput>();

        // When the feature bounds collapse to "always use every feature"
        // (MinimumFeatures == MaximumFeatures == totalFeatures — the default for
        // a plain regression with no feature-selection search configured), every
        // SpawnIndividual produces the SAME full-feature configuration. For a
        // deterministic model (closed-form regressions, etc.) each iteration then
        // fits an identical solution with bit-identical fitness, so iterating to
        // the early-stopping patience (10) just refits the same normal equations
        // 10× on the full training set — the dominant cost in
        // AiModelBuilder<MultipleRegression> at scale (issue #1447 P2). Detect a
        // bit-identical fitness plateau and stop: two identical *current-iteration*
        // scores in a row prove the search has converged on a deterministic optimum.
        // Comparing the current iteration's fitness (not the running best) is what
        // makes this safe for stochastic models: their per-iteration fitness varies
        // run-to-run so they never see two identical scores in a row, whereas the
        // running best stalls whenever an iteration merely fails to improve — which
        // would otherwise trip the plateau break prematurely.
        bool degenerateFeatureSearch =
            _configuredMaxFeatures >= totalFeatures && _configuredMinFeatures >= totalFeatures;
        T lastIterationFitness = bestStepData.FitnessScore;
        bool haveLastIterationFitness = false;

        for (int iteration = 0; iteration < Options.MaxIterations; iteration++)
        {
            var currentSolution = SpawnIndividual(inputData.XTrain);
            var currentStepData = EvaluateSolution(currentSolution, inputData);

            UpdateBestSolution(currentStepData, ref bestStepData);

            // Converged-plateau short-circuit for the degenerate (no-search) case.
            // Compare consecutive current-iteration fitnesses, not the running best.
            T currentFitness = currentStepData.FitnessScore;
            bool identicalToLast = haveLastIterationFitness
                && IsSameFitness(currentFitness, lastIterationFitness);
            if (degenerateFeatureSearch && identicalToLast)
            {
                break;
            }
            lastIterationFitness = currentFitness;
            haveLastIterationFitness = true;

            // Update adaptive parameters
            UpdateAdaptiveParameters(currentStepData, previousStepData);

            if (UpdateIterationHistoryAndCheckEarlyStopping(iteration, bestStepData))
            {
                break;
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>True when two fitness scores are exactly equal (the converged-plateau test).</summary>
    private bool IsSameFitness(T current, T previous) => NumOps.Equals(current, previous);

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method adjusts various parameters of the optimization process based on the performance
    /// of the current solution compared to the previous one. It updates feature selection and the
    /// exploration/exploitation balance.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like adjusting your hiking strategy based on your recent experiences. If you're finding higher peaks,
    /// you might decide to look more closely in the areas you're in. If not, you might decide to take bigger jumps
    /// to new areas or look at different aspects of the landscape.
    /// </para>
    /// </remarks>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        // Adaptive feature selection
        UpdateFeatureSelectionParameters(currentStepData, previousStepData);

        // Adaptive exploration vs exploitation balance
        UpdateExplorationExploitationBalance(currentStepData, previousStepData);
    }

    /// <summary>
    /// Updates the feature selection parameters based on the current and previous optimization steps.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method adjusts the minimum and maximum number of features to consider in the model.
    /// If the current solution is better, it expands the range of features. Otherwise, it narrows the range.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like deciding whether to pay attention to more or fewer landmarks during your hike.
    /// If you're finding better views, you might start looking at more things. If not, you might focus on fewer key features.
    /// </para>
    /// </remarks>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    private void UpdateFeatureSelectionParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        if (FitnessCalculator.IsBetterFitness(currentStepData.FitnessScore, previousStepData.FitnessScore))
        {
            _minimumFeatures = Math.Max(_configuredMinFeatures, MinimumFeaturesInUse - 1);
            _maximumFeatures = Math.Min(MaximumFeaturesInUse + 1, _configuredMaxFeatures);
        }
        else
        {
            // Cap by _configuredMaxFeatures (not the option): the
            // latter is the raw user-configured value which is 0 when no feature search
            // was requested, and `0 - 1 = -1` then makes the next-iteration RandomlySelectFeatures
            // pick 1..(N-1)-feature subsets that destroy closed-form regression fits.
            // _configuredMaxFeatures captured the effective bound (totalFeatures by default)
            // after the Optimize-entry defaulting, so the adaptive range never escapes it.
            _minimumFeatures = Math.Min(MinimumFeaturesInUse + 1, _configuredMaxFeatures);
            _maximumFeatures = Math.Max(MaximumFeaturesInUse - 1, MinimumFeaturesInUse);
        }
    }

    /// <summary>
    /// Updates the exploration vs exploitation balance based on the current and previous optimization steps.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method adjusts the exploration rate. If the current solution is better, it decreases exploration
    /// (favoring exploitation). Otherwise, it increases exploration.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like deciding whether to explore new areas or focus more on the areas you've already found to be good.
    /// If you're finding better peaks, you might explore less and focus more on the current area. If not, you might decide to look in new places.
    /// </para>
    /// </remarks>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    private void UpdateExplorationExploitationBalance(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        if (FitnessCalculator.IsBetterFitness(currentStepData.FitnessScore, previousStepData.FitnessScore))
        {
            _explorationRate = ExplorationRateInUse * 0.98; // Decrease exploration if improving
        }
        else
        {
            _explorationRate = ExplorationRateInUse * 1.02; // Increase exploration if not improving
        }
        _explorationRate = MathHelper.Clamp(ExplorationRateInUse, Options.MinExplorationRate, Options.MaxExplorationRate);
    }

    /// <summary>
    /// Gets the current optimization algorithm options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method returns the current set of options used by the NormalOptimizer.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like checking your current hiking plan and equipment list.
    /// </para>
    /// </remarks>
    /// <returns>The current optimization algorithm options.</returns>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _normalOptions;
    }

}
