using System.Linq;
using System.Collections.Generic;
using System.Collections.Concurrent;
using System.Reflection;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models;
using AiDotNet.Models.Options;

namespace AiDotNet.Optimizers;

/// <summary>
/// Builds the optimizer a model's research paper specifies, from its
/// <see cref="PaperOptimizerAttribute"/> declaration.
/// </summary>
/// <remarks>
/// <para>
/// Issue #1928: 685 construction sites across 592 files are
/// <c>optimizer ?? new AdamWOptimizer&lt;...&gt;(this)</c> or the Adam equivalent, so every model
/// trains with one of two optimizers regardless of what its paper used, at that optimizer's own
/// default rate and with no schedule.
/// </para>
/// <para>
/// <b>Why the recipe is built as a unit.</b> An earlier revision recorded the paper's scalars and
/// applied them to whatever optimizer the model had already constructed, skipping when the kinds
/// disagreed. That cannot work: ResNet's paper specifies SGD at 0.1, and pushing 0.1 into Adam
/// diverges immediately, so the safe behaviour was to ignore the declaration — leaving the model
/// with the wrong optimizer, the wrong rate and no schedule while looking paper-faithful. The
/// optimizer, its hyperparameters and its schedule are one recipe and are reproduced together.
/// </para>
/// <para>
/// <b>Behaviour is unchanged until a recipe is declared.</b> <see cref="CreateFor"/> returns
/// <c>null</c> when a model declares nothing, so the call site falls through to the default it
/// already had:
/// </para>
/// <code>
/// _optimizer = optimizer
///     ?? PaperOptimizerFactory.CreateFor&lt;T, Tensor&lt;T&gt;, Tensor&lt;T&gt;&gt;(this)
///     ?? new AdamWOptimizer&lt;T, Tensor&lt;T&gt;, Tensor&lt;T&gt;&gt;(this);
/// </code>
/// </remarks>
/// <remarks>
/// Internal by design: applications configure optimizers through the model and facade API, and
/// models reach this only to choose their paper-faithful default when the caller supplied none.
/// InternalsVisibleTo already exposes it to the test assembly.
/// </remarks>
internal static class PaperOptimizerFactory
{
    /// <summary>
    /// Cached per model type: the reflection cost would otherwise be paid on every construction,
    /// and models are built in loops during hyperparameter search.
    /// </summary>
    private static readonly ConcurrentDictionary<Type, PaperOptimizerAttribute[]> _byModelType = new();

    /// <summary>The rate <see cref="UseLearningRateInCurrentFlow"/> set, or null for the paper's own.</summary>
    private static readonly System.Threading.AsyncLocal<double?> _flowLearningRate = new();

    /// <summary>
    /// Replaces every paper recipe's peak learning rate with <paramref name="rate"/> for models built later in the current
    /// async flow (the rest of a test), keeping the recipe's optimizer kind, schedule and other settings.
    /// </summary>
    /// <remarks>
    /// For the generated invariant tests, which train tiny fixtures at batch 1 for a few steps. A paper's rate is tuned
    /// for its full-size run (batches of 4 to 4096), so no batch-scaling rule makes it suitable there: unscaled,
    /// UniTS's 6.4e-3 (stated for a 4096 batch) diverges, and InfographicVQA's 2e-5 barely moves in two steps;
    /// scaled down, TimeMoE and TortoiseTTS stall. A rate the model's own options set explicitly still wins. Shipped
    /// models never call this, so applications always get the paper's rate.
    /// </remarks>
    internal static void UseLearningRateInCurrentFlow(double rate)
    {
        if (double.IsNaN(rate) || double.IsInfinity(rate) || rate <= 0)
            throw new ArgumentOutOfRangeException(nameof(rate), rate, "The learning rate must be finite and positive.");
        _flowLearningRate.Value = rate;
    }

    /// <summary>
    /// Builds the optimizer this model's paper specifies, or <c>null</c> when it declares none.
    /// </summary>
    /// <returns>
    /// <c>null</c> when there is no applicable declaration, so callers keep their existing default.
    /// </returns>
    /// <param name="model">The model whose declarations are read.</param>
    /// <param name="component">The declared component, for models that train parts separately.</param>
    /// <param name="warmupStepsOverride">A warmup the model's own options configure, applied to the recipe.</param>
    /// <param name="learningRateOverride">A peak learning rate explicitly configured by the model options.</param>
    /// <param name="weightDecayOverride">Weight decay explicitly configured by the model options.</param>
    /// <param name="modelDimensionOverride">The native Transformer width needed by dimension-scaled schedules.</param>
    /// <param name="trainingStepsOverride">The model's actual step budget, instead of the generic optimizer loop default.</param>
    /// <param name="learningRateSchedulerOverride">An exact native schedule, independent of the generic optimizer loop budget.</param>
    /// <param name="batchSizeOverride">The batch the model actually trains at, when its options configure one. Only then is
    /// the paper's rate rescaled to it; 0 keeps the paper's rate.</param>
    /// <param name="layerwiseLearningRateDecayOverride">The paper's layer-wise decay for this model's size, when the paper
    /// states one per size (SAM: 0.8 for ViT-H and ViT-L, 0.6 for ViT-B).</param>
    /// <param name="paperPeakRate">The peak rate of a paper that states it as a formula of the model's size, which an attribute
    /// cannot hold. A rate the user sets comes first.</param>
    /// <param name="phase">The training phase whose declaration applies (a paper can state one optimizer for
    /// pre-training and another for fine-tuning, as AlignTTS and AdaSpeech do).</param>
    internal static IGradientBasedOptimizer<T, TInput, TOutput>? CreateFor<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model, string component = "", int warmupStepsOverride = 0,
        TrainingPhase phase = TrainingPhase.PreTraining, double? learningRateOverride = null,
        double? weightDecayOverride = null, int modelDimensionOverride = 0, int trainingStepsOverride = 0,
        ILearningRateScheduler? learningRateSchedulerOverride = null, int batchSizeOverride = 0,
        double? layerwiseLearningRateDecayOverride = null, double? paperPeakRate = null)
    {
        if (model is null) return null;
        var defaults = TrainingDefaultsOf(model);
        // A component's recipe (a GAN's discriminator) is not the one the model's single rate describes.
        var (changedRate, changedDecay) = defaults is null && component.Length == 0 ? ChangedTrainingOptions(model) : (null, null);
        learningRateOverride ??= ConfiguredLearningRate(defaults) ?? changedRate ?? _flowLearningRate.Value ?? paperPeakRate;
        weightDecayOverride = Valid(weightDecayOverride, nameof(weightDecayOverride), positive: false)
            ?? ConfiguredWeightDecay(defaults) ?? changedDecay;
        if (learningRateOverride is { } rate && (double.IsNaN(rate) || double.IsInfinity(rate) || rate <= 0))
            throw new ArgumentOutOfRangeException(
                nameof(learningRateOverride), rate, "A learning-rate override must be finite and positive.");

        var recipe = Find(model, component, phase);
        // A recipe without a rate trains at the one the model's options document. Noam computes its own.
        if (recipe is not null && defaults is not null && !learningRateOverride.HasValue
            && double.IsNaN(recipe.LearningRate) && recipe.Schedule != LearningRateSchedulerType.Noam)
            learningRateOverride = defaults.DefaultLearningRate;
        // AdamW already applies decoupled decay. For other optimizers a positive recipe value
        // would introduce an L2 term the paper never specified.
        if (recipe is { Optimizer: OptimizerKind.AdamW } && double.IsNaN(recipe.WeightDecay))
            weightDecayOverride ??= defaults?.DefaultWeightDecay;
        // A model whose own options configure a warmup (S4Options.WarmupSteps) applies it to its paper
        // recipe here, so the declared optimizer and the model's configuration agree rather than the
        // configured warmup reaching only the fallback optimizer.
        if (recipe is not null && (warmupStepsOverride > 0 || learningRateOverride.HasValue || weightDecayOverride.HasValue
            || layerwiseLearningRateDecayOverride.HasValue))
            recipe = Merge(new PaperOptimizerAttribute(OptimizerKind.Unspecified)
            {
                Phase = recipe.Phase,
                Variant = recipe.Variant,
                Component = recipe.Component,
                Provenance = recipe.Provenance,
                Source = recipe.Source,
                WarmupSteps = warmupStepsOverride,
                // A configured warmup length replaces a warmup the paper states as a share of the run.
                WarmupFraction = warmupStepsOverride > 0 ? 0 : double.NaN,
                LearningRate = learningRateOverride ?? double.NaN,
                WeightDecay = weightDecayOverride ?? double.NaN,
                LayerwiseLearningRateDecay = layerwiseLearningRateDecayOverride ?? double.NaN,
            }, recipe);
        if (recipe is null)
        {
            // Record the absence too. "This model declares nothing" is a different statement from
            // "we never looked", and only one of them is actionable.
            Record(model, TrainingRecipeReport.NotDeclaredFor(component));
            return null;
        }

        var adaptations = new List<RecipeAdaptation>();
        var unhonoured = new List<string>();
        var cautions = new List<string>();

        var optimizer = Build<T, TInput, TOutput>(model, recipe, adaptations, unhonoured, cautions,
            modelDimensionOverride, trainingStepsOverride, scaleLearningRateToBatch: !learningRateOverride.HasValue,
            learningRateSchedulerOverride: learningRateSchedulerOverride, batchSizeOverride: batchSizeOverride);

        if (optimizer is not null)
        {
            LeaveStatedClippingToOptimizer(model, recipe);
        }
        else
        {
            unhonoured.Add(
                $"the paper specifies {recipe.Optimizer}, which has no gradient-based implementation "
                + "reachable here, so the model keeps its own default optimizer");
        }

        Record(model, new TrainingRecipeReport
        {
            Component = component,
            PaperOptimizer = recipe.Optimizer,
            AppliedOptimizer = optimizer?.GetType().Name ?? "(model default)",
            Source = recipe.Source,
            Adaptations = adaptations,
            Unhonoured = unhonoured,
            Cautions = cautions,
        });

        return optimizer;
    }

    /// <summary>
    /// The options of an Adam or AdamW optimizer <paramref name="model"/> was given none for: the learning rate and weight
    /// decay of the model's own options when it documents any or the caller changed one, instead of the optimizer's.
    /// </summary>
    internal static TOptions DefaultOptionsFor<T, TInput, TOutput, TOptions>(
        IFullModel<T, TInput, TOutput>? model, TOptions options)
        where TOptions : GradientBasedOptimizerOptions<T, TInput, TOutput>
    {
        if (model is null) return options;
        if (TrainingDefaultsOf(model) is not { } defaults)
        {
            var (rate, decay) = ChangedTrainingOptions(model);
            if (rate is { } changedRate) options.InitialLearningRate = changedRate;
            if (decay is { } changedDecay && options is AdamWOptimizerOptions<T, TInput, TOutput> decoupled)
                decoupled.WeightDecay = changedDecay;
            return options;
        }

        options.InitialLearningRate = LearningRateFor(model, defaults);
        if (options is AdamWOptimizerOptions<T, TInput, TOutput> adamW) adamW.WeightDecay = WeightDecayFor(model, defaults);
        return options;
    }

    /// <summary>
    /// Resolves the model's configured rate, then its paper's rate for the selected optimizer,
    /// then the documented default. The default selection accepts Adam-family recipes.
    /// </summary>
    internal static double LearningRateFor(object model, IModelTrainingDefaults defaults, OptimizerKind? optimizer = null)
        => ConfiguredLearningRate(defaults)
            ?? _flowLearningRate.Value
            ?? PaperValue(model, static recipe => recipe.LearningRate, optimizer)
            ?? defaults.DefaultLearningRate;

    /// <summary>The weight decay of that optimizer, chosen the same way.</summary>
    internal static double WeightDecayFor(object model, IModelTrainingDefaults defaults)
        => ConfiguredWeightDecay(defaults)
            ?? PaperValue(model, static recipe => recipe.WeightDecay)
            ?? defaults.DefaultWeightDecay;

    private static IModelTrainingDefaults? TrainingDefaultsOf<T, TInput, TOutput>(IFullModel<T, TInput, TOutput> model)
        => (model as NeuralNetworks.NeuralNetworkBase<T>)?.GetOptions() as IModelTrainingDefaults;

    // The learning rate and weight decay each options type starts with; null where it has none or cannot be built bare.
    private static readonly ConcurrentDictionary<Type, (double? LearningRate, double? WeightDecay)> _initialTrainingOptions = new();

    /// <summary>
    /// The learning rate and weight decay the caller changed on a model's own options, or null for each left as it was.
    /// </summary>
    /// <remarks>
    /// Most options hold a plain number, so a value the user set can only be told from the type's default by comparing the
    /// two. An unchanged value leaves the paper's in force. Without this the recipe silently won over both settings: the
    /// models pass them only to the optimizer they build when their paper declares none (#3176).
    /// </remarks>
    private static (double? LearningRate, double? WeightDecay) ChangedTrainingOptions<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model)
    {
        if ((model as NeuralNetworks.NeuralNetworkBase<T>)?.GetOptions() is not { } options) return (null, null);
        var type = options.GetType();
        var initial = _initialTrainingOptions.GetOrAdd(type, static optionsType =>
        {
            if (optionsType.GetConstructor(Type.EmptyTypes) is null) return (null, null);
            object bare = Activator.CreateInstance(optionsType)!;
            return TrainingNumbers(bare);
        });
        var configured = TrainingNumbers(options);

        static double? Changed(string name, double? start, double? now, bool positive)
            => start is { } value && now is { } current && !current.Equals(value) ? Valid(current, name, positive) : null;

        return (Changed(nameof(IModelTrainingDefaults.LearningRate), initial.LearningRate, configured.LearningRate, positive: true),
            Changed(nameof(IModelTrainingDefaults.WeightDecay), initial.WeightDecay, configured.WeightDecay, positive: false));
    }

    private static (double? LearningRate, double? WeightDecay) TrainingNumbers(object options)
        => options is IConfiguredTrainingOptions typed
            ? (typed.LearningRate, typed.WeightDecay)
            : (ReadNumber(options, nameof(IModelTrainingDefaults.LearningRate)), ReadNumber(options, nameof(IModelTrainingDefaults.WeightDecay)));

    internal static double? ReadNumber(object options, string name)
        => options.GetType().GetProperties().FirstOrDefault(property => property.Name == name
            && property.PropertyType == typeof(double) && property.CanRead && property.GetIndexParameters().Length == 0)
            ?.GetValue(options) as double?;

    /// <summary>Checks a supplied learning rate while leaving a model-specific fallback to the caller.</summary>
    internal static double? ConfiguredLearningRate(IModelTrainingDefaults? defaults)
        => Valid(defaults?.LearningRate, nameof(IModelTrainingDefaults.LearningRate), positive: true);

    /// <summary>Checks supplied weight decay while leaving a model-specific fallback to the caller.</summary>
    internal static double? ConfiguredWeightDecay(IModelTrainingDefaults? defaults)
        => Valid(defaults?.WeightDecay, nameof(IModelTrainingDefaults.WeightDecay), positive: false);

    // Find skips a declaration that names no optimizer, but its rate still counts for Adam.
    private static double? PaperValue(object model, Func<PaperOptimizerAttribute, double> value, OptimizerKind? optimizer = null)
    {
        var recipe = Find(model) ?? model.GetType()
            .GetCustomAttributes(typeof(PaperOptimizerAttribute), inherit: true)
            .Cast<PaperOptimizerAttribute>()
            .FirstOrDefault(static declared => declared.Optimizer == OptimizerKind.Unspecified
                && declared.Phase == TrainingPhase.PreTraining
                && declared.Component.Length == 0 && declared.Variant.Length == 0);
        if (recipe is null || (optimizer is { } required
            ? recipe.Optimizer != required
            : recipe.Optimizer is not (OptimizerKind.Unspecified or OptimizerKind.Adam or OptimizerKind.AdamW or OptimizerKind.Adam8Bit)))
            return null;
        double stated = value(recipe);
        return double.IsNaN(stated) ? null : stated;
    }

    private static double? Valid(double? value, string name, bool positive)
    {
        if (value is { } set && (double.IsNaN(set) || double.IsInfinity(set) || set < 0.0 || (positive && set == 0.0)))
            throw new ArgumentOutOfRangeException(
                name, set, $"The model's {name} must be finite and {(positive ? "positive" : "non-negative")}.");
        return value;
    }

    /// <summary>
    /// Builds one complete, already-configured recipe without going through attribute lookup.
    /// </summary>
    /// <remarks>
    /// Kept separate from reflection-based selection so every optimizer kind and every scheduler
    /// contract can be exercised directly against a synthetic recipe, rather than only through
    /// whichever models happen to declare one.
    /// </remarks>
    internal static IGradientBasedOptimizer<T, TInput, TOutput> CreateFromRecipe<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        PaperOptimizerAttribute recipe,
        int batchSizeOverride = 0)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        if (recipe is null) throw new ArgumentNullException(nameof(recipe));

        var built = Build<T, TInput, TOutput>(
            model, recipe, new List<RecipeAdaptation>(), new List<string>(), new List<string>(),
            batchSizeOverride: batchSizeOverride);

        return built ?? throw new NotSupportedException(
            "The declared paper optimizer " + recipe.Optimizer
                + " has no gradient-based implementation here.");
    }

    /// <summary>Builds the scheduler a recipe declares, for a run whose length is not known.</summary>
    /// <remarks>
    /// The two-argument form, for callers and tests that hold only the recipe. Schedules needing
    /// a horizon degrade exactly as they would in a real short run.
    /// </remarks>
    internal static ILearningRateScheduler? BuildScheduler(PaperOptimizerAttribute recipe, double baseRate)
    {
        if (recipe is null) throw new ArgumentNullException(nameof(recipe));

        ValidateSchedule(recipe);

        int warmupSteps = recipe.WarmupSteps > 0 ? recipe.WarmupSteps : 0;
        var scheduler = BuildScheduler(recipe, baseRate, warmupSteps, totalSteps: 0, modelDimension: 0);
        return ComposeWarmup(scheduler, recipe, baseRate, warmupSteps, totalSteps: 0);
    }

    /// <summary>
    /// Builds a paper-faithful multi-step schedule that prepends a brief linear cold-start warmup
    /// from the Goyal batch-scaled rate up to <paramref name="baseRate"/> whenever the active
    /// <paramref name="batchSize"/> is smaller than <paramref name="referenceBatchSize"/>, leaving
    /// full-batch runs identical to <see cref="MultiStepLRScheduler"/>.
    /// </summary>
    internal static ILearningRateScheduler BuildMultiStepWithSmallBatchWarmup(
        double baseRate,
        IReadOnlyList<int> milestones,
        double decayRate,
        int batchSize,
        int referenceBatchSize,
        int coldStartWarmupSteps = 10)
    {
        var milestoneArray = milestones.ToArray();
        int effectiveBatch = Math.Min(Math.Max(1, batchSize), Math.Max(1, referenceBatchSize));
        int firstMilestone = milestoneArray.Length > 0 ? milestoneArray.Min() : int.MaxValue;
        if (effectiveBatch >= referenceBatchSize || coldStartWarmupSteps <= 0 || firstMilestone <= coldStartWarmupSteps)
        {
            return new MultiStepLRScheduler(baseRate, milestoneArray, decayRate);
        }

        double initLr = baseRate * effectiveBatch / Math.Max(1, referenceBatchSize);
        var warmup = new LinearWarmupScheduler(
            baseRate,
            coldStartWarmupSteps,
            totalSteps: 0,
            warmupInitLr: initLr,
            decayMode: LinearWarmupScheduler.DecayMode.Constant);
        var postWarmup = new MultiStepLRScheduler(
            baseRate,
            milestoneArray.Select(m => m - coldStartWarmupSteps).ToArray(),
            decayRate);
        return new SequentialLRScheduler(new ILearningRateScheduler[] { warmup, postWarmup }, new[] { coldStartWarmupSteps });
    }

    /// <summary>Constructs the declared optimizer, or <c>null</c> when this library has none for it.</summary>
    private static IGradientBasedOptimizer<T, TInput, TOutput>? Build<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        PaperOptimizerAttribute recipe,
        List<RecipeAdaptation> adaptations,
        List<string> unhonoured,
        List<string> cautions, int modelDimensionOverride = 0, int trainingStepsOverride = 0,
        bool scaleLearningRateToBatch = true, ILearningRateScheduler? learningRateSchedulerOverride = null,
        int batchSizeOverride = 0)
    {
        if (batchSizeOverride < 0)
            throw new ArgumentOutOfRangeException(nameof(batchSizeOverride), batchSizeOverride,
                "A batch-size override must be positive, or 0 for none.");
        _pendingAdaptations.Value = adaptations;
        _pendingUnhonoured.Value = unhonoured;
        _pendingCautions.Value = cautions;

        Func<int, ILearningRateScheduler?>? scheduleForRun = null;
        Func<int, (double, Func<int, ILearningRateScheduler?>?, ILearningRateScheduler?)>? recipeForBatch = null;

        // Typed rather than reflective. Setting a value by name cannot see the flag that governs
        // it, and several optimizers here pair a hyperparameter with an adapt-during-training
        // switch that is ON by default: Adam and AdamW clamp their running betas into
        // [MinBeta1, MaxBeta1] every step under UseAdaptiveBetas, which silently rewrote the
        // beta1 of 0.5 that MelGAN declares to 0.8, while the report still read Exact. A typed
        // switch makes each pairing explicit, and makes a renamed property a compile error
        // rather than a silent no-op.
        TOptions Configured<TOptions>(TOptions options)
            where TOptions : GradientBasedOptimizerOptions<T, TInput, TOutput>
        {
            if (trainingStepsOverride > 0) options.MaxIterations = trainingStepsOverride;
            else if (recipe.Epochs > 0) options.MaxIterations = recipe.Epochs;
            if (!double.IsNaN(recipe.LearningRate)) options.InitialLearningRate = recipe.LearningRate;
            ApplyParameterGroups(options, recipe);

            // Adafactor normally derives its own step size. A paper that states a rate -- AudioPaLM
            // fine-tunes at a constant 5e-5 -- means that rule must stand down, or the stated rate
            // is accepted and then ignored.
            if (options is AdafactorOptimizerOptions<T, TInput, TOutput> adafactor
                && !double.IsNaN(recipe.LearningRate))
            {
                adafactor.UseRelativeStepSize = false;
            }

            if (!double.IsNaN(recipe.Momentum))
            {
                // RMSProp applies the recipe's momentum to the normalized step below.
                // InitialMomentum would also smooth the raw gradient in the training loop.
                if (options is not RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput>)
                    options.InitialMomentum = recipe.Momentum;
                options.UseAdaptiveMomentum = false;
            }

            switch (options)
            {
                // Adam8Bit derives from the Adam options, so it must precede the Adam case.
                case Adam8BitOptimizerOptions<T, TInput, TOutput> adam8Bit:
                    ApplyAdamFamily(adam8Bit, recipe);
                    break;
                case AdamOptimizerOptions<T, TInput, TOutput> adam:
                    ApplyAdamFamily(adam, recipe);
                    break;
                // AdamW options do not derive from Adam options, so this cannot share the helper.
                case AdamWOptimizerOptions<T, TInput, TOutput> adamW:
                    if (!double.IsNaN(recipe.Beta1)) adamW.Beta1 = recipe.Beta1;
                    if (!double.IsNaN(recipe.Beta2)) adamW.Beta2 = recipe.Beta2;
                    if (!double.IsNaN(recipe.Epsilon)) adamW.Epsilon = recipe.Epsilon;
                    if (!double.IsNaN(recipe.WeightDecay)) adamW.WeightDecay = recipe.WeightDecay;
                    if (!double.IsNaN(recipe.Beta1) || !double.IsNaN(recipe.Beta2))
                        adamW.UseAdaptiveBetas = false;
                    break;
                case RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput> rmsProp:
                    if (!double.IsNaN(recipe.Rho)) rmsProp.Decay = recipe.Rho;
                    if (!double.IsNaN(recipe.Epsilon)) rmsProp.Epsilon = recipe.Epsilon;
                    if (!double.IsNaN(recipe.Momentum)) rmsProp.Momentum = recipe.Momentum;
                    rmsProp.VelocityIncludesLearningRate = recipe.VelocityIncludesLearningRate;
                    break;
                case MomentumOptimizerOptions<T, TInput, TOutput> momentum:
                    momentum.VelocityIncludesLearningRate = recipe.VelocityIncludesLearningRate;
                    break;
                case AdagradOptimizerOptions<T, TInput, TOutput> adagrad:
                    if (!double.IsNaN(recipe.Epsilon)) adagrad.Epsilon = recipe.Epsilon;
                    break;
                case AdaDeltaOptimizerOptions<T, TInput, TOutput> adadelta:
                    if (!double.IsNaN(recipe.Rho))
                    {
                        adadelta.Rho = recipe.Rho;
                        adadelta.UseAdaptiveRho = false;
                    }
                    if (!double.IsNaN(recipe.Epsilon)) adadelta.Epsilon = recipe.Epsilon;
                    break;
                case AdaMaxOptimizerOptions<T, TInput, TOutput> adamax:
                    if (!double.IsNaN(recipe.Beta1)) adamax.Beta1 = recipe.Beta1;
                    if (!double.IsNaN(recipe.Beta2)) adamax.Beta2 = recipe.Beta2;
                    if (!double.IsNaN(recipe.Epsilon)) adamax.Epsilon = recipe.Epsilon;
                    break;
                case RAdamOptimizerOptions<T, TInput, TOutput> radam:
                    if (!double.IsNaN(recipe.Beta1)) radam.Beta1 = recipe.Beta1;
                    if (!double.IsNaN(recipe.Beta2)) radam.Beta2 = recipe.Beta2;
                    if (!double.IsNaN(recipe.Epsilon)) radam.Epsilon = recipe.Epsilon;
                    break;
                case NadamOptimizerOptions<T, TInput, TOutput> nadam:
                    if (!double.IsNaN(recipe.Beta1)) nadam.Beta1 = recipe.Beta1;
                    if (!double.IsNaN(recipe.Beta2)) nadam.Beta2 = recipe.Beta2;
                    if (!double.IsNaN(recipe.Epsilon)) nadam.Epsilon = recipe.Epsilon;
                    break;
                case LAMBOptimizerOptions<T, TInput, TOutput> lamb:
                    if (!double.IsNaN(recipe.Beta1)) lamb.Beta1 = recipe.Beta1;
                    if (!double.IsNaN(recipe.Beta2)) lamb.Beta2 = recipe.Beta2;
                    if (!double.IsNaN(recipe.Epsilon)) lamb.Epsilon = recipe.Epsilon;
                    if (!double.IsNaN(recipe.WeightDecay)) lamb.WeightDecay = recipe.WeightDecay;
                    break;
                case ScaledAdamOptimizerOptions<T, TInput, TOutput> scaledAdam:
                    if (!double.IsNaN(recipe.Beta1)) scaledAdam.Beta1 = recipe.Beta1;
                    if (!double.IsNaN(recipe.Beta2)) scaledAdam.Beta2 = recipe.Beta2;
                    if (!double.IsNaN(recipe.Epsilon)) scaledAdam.Epsilon = recipe.Epsilon;
                    break;
                case LionOptimizerOptions<T, TInput, TOutput> lion:
                    if (!double.IsNaN(recipe.Beta1))
                    {
                        lion.Beta1 = recipe.Beta1;
                        lion.UseAdaptiveBeta1 = false;
                    }
                    if (!double.IsNaN(recipe.Beta2))
                    {
                        lion.Beta2 = recipe.Beta2;
                        lion.UseAdaptiveBeta2 = false;
                    }
                    if (!double.IsNaN(recipe.WeightDecay)) lion.WeightDecay = recipe.WeightDecay;
                    break;
            }

            // An optimizer with no weight-decay setting of its own (Adam, SGD with momentum, RMSProp, ...) takes the
            // paper's decay the way PyTorch's weight_decay applies it: g + λθ before the update, which is explicit L2
            // regularization of strength λ. These declarations used to be dropped without a report: 43 recipes,
            // ResNet's 1e-4 among them.
            // Set by property, not per optimizer: Adafactor has the setting but no case above, so its decay reached
            // neither the setting nor the L2 term.
            if (!double.IsNaN(recipe.WeightDecay) && NativeWeightDecay(options) is { } nativeDecay)
                nativeDecay.SetValue(options, recipe.WeightDecay);
            else
                ApplyCoupledWeightDecay<T, TInput, TOutput, TOptions>(options, recipe.WeightDecay);

            ReportUnsupportedElements(recipe, (model as NeuralNetworks.NeuralNetworkBase<T>)?.GetOptions());
            ScaleToConfiguredRun(options, recipe, scaleLearningRateToBatch, batchSizeOverride);
            double scheduleBaseRate = double.IsNaN(recipe.LearningRate) ? 0.001 : options.InitialLearningRate;
            scheduleForRun = ConfigureScheduleAndClipping(
                options, recipe, scheduleBaseRate, modelDimensionOverride, trainingStepsOverride, learningRateSchedulerOverride);
            if (scaleLearningRateToBatch && batchSizeOverride <= 0 && learningRateSchedulerOverride is null
                && recipe.ReferenceBatchSize > 0 && !double.IsNaN(recipe.LearningRate))
            {
                int modelDimension = modelDimensionOverride > 0 ? modelDimensionOverride : ModelDimension(options);
                int statedLength = trainingStepsOverride > 0 ? trainingStepsOverride : StatedRunLength(recipe);
                bool followsRun = scheduleForRun is not null;
                recipeForBatch = batch =>
                {
                    // The paper's rate is the ceiling: a batch larger than the paper's needs the warmup of Goyal et al.
                    double rate = recipe.LearningRate * Math.Min(1.0, (double)batch / EffectiveReferenceBatch(recipe));
                    if (recipe.Schedule == LearningRateSchedulerType.Constant && recipe.WarmupSteps <= 0) return (rate, null, null);
                    ILearningRateScheduler? Schedule(int length) => ScheduleForRun(recipe, rate, modelDimension, length);
                    return (rate, followsRun ? Schedule : null, Schedule(statedLength));
                };
            }
            return options;
        }

        try
        {
            IGradientBasedOptimizer<T, TInput, TOutput>? built = recipe.Optimizer switch
        {
            OptimizerKind.Adam => new AdamOptimizer<T, TInput, TOutput>(
                model, Configured(new AdamOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.AdamW => new AdamWOptimizer<T, TInput, TOutput>(
                model, Configured(new AdamWOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.Sgd => new StochasticGradientDescentOptimizer<T, TInput, TOutput>(
                model, Configured(new StochasticGradientDescentOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.SgdMomentum when recipe.UseNesterov
                => new NesterovAcceleratedGradientOptimizer<T, TInput, TOutput>(
                    model, Configured(new NesterovAcceleratedGradientOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.SgdMomentum => new MomentumOptimizer<T, TInput, TOutput>(
                model, Configured(new MomentumOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.RmsProp => new RootMeanSquarePropagationOptimizer<T, TInput, TOutput>(
                model, Configured(new RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.Adagrad => new AdagradOptimizer<T, TInput, TOutput>(
                model, Configured(new AdagradOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.Adadelta => new AdaDeltaOptimizer<T, TInput, TOutput>(
                model, Configured(new AdaDeltaOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.Adamax => new AdaMaxOptimizer<T, TInput, TOutput>(
                model, Configured(new AdaMaxOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.Nadam => new NadamOptimizer<T, TInput, TOutput>(
                model, Configured(new NadamOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.RAdam => new RAdamOptimizer<T, TInput, TOutput>(
                model, Configured(new RAdamOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.Adam8Bit => new Adam8BitOptimizer<T, TInput, TOutput>(
                model, Configured(new Adam8BitOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.ScheduleFreeAdamW => new ScheduleFreeAdamWOptimizer<T, TInput, TOutput>(
                model, Configured(new ScheduleFreeAdamWOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.DAdaptAdam => new DAdaptAdamOptimizer<T, TInput, TOutput>(
                model, Configured(new DAdaptAdamOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.Adafactor => new AdafactorOptimizer<T, TInput, TOutput>(
                model, Configured(new AdafactorOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.LBfgs => new LBFGSOptimizer<T, TInput, TOutput>(
                model, Configured(new LBFGSOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.Lamb => new LAMBOptimizer<T, TInput, TOutput>(
                model, Configured(new LAMBOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.Lion => new LionOptimizer<T, TInput, TOutput>(
                model, Configured(new LionOptimizerOptions<T, TInput, TOutput>())),

            OptimizerKind.ScaledAdam => new ScaledAdamOptimizer<T, TInput, TOutput>(
                model, Configured(new ScaledAdamOptimizerOptions<T, TInput, TOutput>())),

                // Unspecified, and optimizers with no gradient-based implementation here, fall
                // through to the caller's own default rather than being approximated by a
                // different algorithm. Substituting one optimizer for another is not a smaller
                // deviation than using the default; it is an undeclared one.
                _ => null,
            };
            if (built is GradientBasedOptimizerBase<T, TInput, TOutput> scheduled)
            {
                scheduled.ScheduleForRun = scheduleForRun;
                scheduled.RecipeForBatch = recipeForBatch;
                if (recipeForBatch is not null)
                    scheduled.RecipeReferenceBatch = EffectiveReferenceBatch(recipe);
            }
            return built;
        }
        finally
        {
            _pendingAdaptations.Value = null;
            _pendingUnhonoured.Value = null;
            _pendingCautions.Value = null;
        }
    }

    /// <summary>
    /// Adaptations and unhonoured settings for the recipe currently being built on this thread.
    /// </summary>
    /// <remarks>
    /// Thread-local rather than passed through every helper: Configure and its callees are reached
    /// from a switch arm per optimizer kind, and threading two lists through all of them would
    /// obscure the mapping they exist to express. Cleared in a finally so a throwing constructor
    /// cannot leak state into the next build on the same thread.
    /// </remarks>
    private static readonly ThreadLocal<List<RecipeAdaptation>?> _pendingAdaptations = new();
    private static readonly ThreadLocal<List<string>?> _pendingUnhonoured = new();
    private static readonly ThreadLocal<List<string>?> _pendingCautions = new();

    private static void NoteAdaptation(string setting, string paper, string applied, string rule)
        => _pendingAdaptations.Value?.Add(new RecipeAdaptation(setting, paper, applied, rule));

    private static void NoteCaution(string caution) => _pendingCautions.Value?.Add(caution);

    /// <summary>Reports for models built on this process, keyed weakly so they do not retain models.</summary>
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<object, List<TrainingRecipeReport>> _reports = new();

    private static void Record(object model, TrainingRecipeReport report)
    {
        var list = _reports.GetOrCreateValue(model);
        lock (list)
        {
            list.RemoveAll(r => string.Equals(r.Component, report.Component, StringComparison.OrdinalIgnoreCase));
            list.Add(report);
        }
    }

    /// <summary>
    /// What this model's paper specifies for training, what was applied, and every difference.
    /// </summary>
    /// <remarks>
    /// Returns one report per component built. Empty when no optimizer has been constructed for the
    /// model yet, which for most models happens in their constructor.
    /// </remarks>
    /// <summary>
    /// Checks an optimizer the model built itself against its declared paper recipe, records the
    /// result, and returns that same optimizer unchanged.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For models that already implement their paper by hand. Some of them are MORE faithful than
    /// the factory could be: Transformer builds a Noam schedule from the architecture's own model
    /// dimension, which a recipe cannot see, and PANNs deliberately turns off the gradient clipping
    /// the options default to because the paper does not clip. Replacing either would lose the
    /// thing that made it correct, so nothing here is replaced.
    /// </para>
    /// <para>
    /// The declaration becomes an assertion instead. Every value the paper states is compared with
    /// what the model actually built, and a difference is reported as a deviation naming both. That
    /// is strictly stronger than the factory path: there the recipe IS the configuration and cannot
    /// disagree with itself, whereas here a later edit that quietly moves a rate away from its
    /// published value is caught and named.
    /// </para>
    /// </remarks>
    internal static IGradientBasedOptimizer<T, TInput, TOutput> VerifyHandBuilt<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        IGradientBasedOptimizer<T, TInput, TOutput> optimizer,
        string component = "")
    {
        if (optimizer is null)
        {
            // Nothing to verify and nothing to hand back; a caller reaching here with no
            // optimizer has a bug worth surfacing rather than a state worth tolerating.
            throw new ArgumentNullException(
                nameof(optimizer), "VerifyHandBuilt checks an optimizer the model already built.");
        }

        if (model is null) return optimizer;

        var recipe = Find(model, component);
        if (recipe is null)
        {
            Record(model, TrainingRecipeReport.NotDeclaredFor(component));
            return optimizer;
        }

        var mismatches = new List<string>();
        var cautions = new List<string>();
        object? options = null;
        try { options = optimizer.GetOptions(); }
        catch (Exception)
        {
            // An options accessor that throws must not take the model down; it only means this
            // recipe cannot be checked, which is itself worth reporting.
            mismatches.Add("the built optimizer did not expose its options, so the recipe could not be verified");
        }

        if (options is not null)
        {
            Compare(options, "InitialLearningRate", recipe.LearningRate, "LearningRate", mismatches);
            Compare(options, "Beta1", recipe.Beta1, "Beta1", mismatches);
            Compare(options, "Beta2", recipe.Beta2, "Beta2", mismatches);
            Compare(options, "Epsilon", recipe.Epsilon, "Epsilon", mismatches);
            Compare(options, "WeightDecay", recipe.WeightDecay, "WeightDecay", mismatches);
            CompareCoupledWeightDecay<T, TInput, TOutput>(options, recipe.WeightDecay, mismatches);
            bool clippingOff = options.GetType().GetProperty("EnableGradientClipping")?.GetValue(options) is false;
            if (double.IsNaN(recipe.MaxGradientNorm))
            {
                if (UnstatedClipping(options) is { } caution) cautions.Add(caution);
            }
            else if (!clippingOff)
            {
                Compare(options, "MaxGradientNorm", recipe.MaxGradientNorm, "MaxGradientNorm", mismatches);
            }
            else if (recipe.MaxGradientNorm > 0.0)
            {
                mismatches.Add($"the paper clips gradients at norm {recipe.MaxGradientNorm:G6}; clipping is switched off here");
            }
        }

        LeaveStatedClippingToOptimizer(model, recipe);

        // The decay and the exemption are the paper's defaults for the optimizer the model built; a user's options win.
        if (options is GradientBasedOptimizerOptions<T, TInput, TOutput> grouped) ApplyParameterGroups(grouped, recipe);

        Record(model, new TrainingRecipeReport
        {
            Component = component,
            PaperOptimizer = recipe.Optimizer,
            AppliedOptimizer = optimizer.GetType().Name,
            Source = recipe.Source,
            Unhonoured = mismatches,
            Cautions = cautions,
        });

        return optimizer;
    }

    /// <summary>How a paper-scale learning rate is carried to a different batch size.</summary>
    /// <remarks>
    /// <para>
    /// Linear, for every family, and the reasoning is worth stating because two earlier readings
    /// of the same two papers were wrong in opposite directions.
    /// </para>
    /// <para>
    /// Goyal et al. 2017 state and evidence the linear rule for SGD with momentum. Krizhevsky 2014
    /// Sec. 5 is the source of the sqrt(k) alternative, but he reports measuring both: "Theory
    /// aside, for the batch sizes considered in this note, the heuristic that I found to work the
    /// best was to multiply the learning rate by k when multiplying the batch size by k. I cannot
    /// explain this discrepancy between theory and practice." Both papers therefore land on linear
    /// empirically; sqrt is a suggestion its own author declined to adopt.
    /// </para>
    /// <para>
    /// Refusing to scale non-SGD families at all was tried first and is worse than either rule:
    /// MobileNetV3 states 0.1 at batch 4096, and applying that unscaled drives the loss to
    /// infinity within a few steps. Scaling by sqrt was tried second and still diverges at 8.8e-3.
    /// Linear gives 7.8e-4 and trains. Neither paper tested an adaptive optimizer, so that limit is
    /// recorded as a caution rather than hidden.
    /// </para>
    /// </remarks>
    private static (double Factor, string Rule) BatchScaling(
        OptimizerKind kind, int runBatch, int referenceBatch)
    {
        double ratio = (double)runBatch / referenceBatch;

        if (kind is not (OptimizerKind.Sgd or OptimizerKind.SgdMomentum))
        {
            NoteCaution(
                $"the learning rate was scaled for batch {runBatch} by the linear rule, whose"
                + " evidence in Goyal et al. 2017 and Krizhevsky 2014 comes from SGD experiments;"
                + $" neither tested {kind}");
        }

        return (ratio, "linear scaling rule, Goyal et al. 2017; Krizhevsky 2014 Sec. 5 measured "
            + "both this and sqrt(k) and reports this one worked best");
    }

    /// <summary>Records the recipe's layer-wise decay and weight-decay exemption as the paper's defaults.</summary>
    private static void ApplyParameterGroups<T, TInput, TOutput>(
        GradientBasedOptimizerOptions<T, TInput, TOutput> options, PaperOptimizerAttribute recipe)
    {
        if (!double.IsNaN(recipe.LayerwiseLearningRateDecay))
        {
            if (!(recipe.LayerwiseLearningRateDecay > 0.0 && recipe.LayerwiseLearningRateDecay <= 1.0))
                throw new ArgumentOutOfRangeException(nameof(recipe), recipe.LayerwiseLearningRateDecay,
                    "A declared layer-wise learning-rate decay must be greater than 0 and at most 1.");
            options.PaperLayerwiseLearningRateDecay = recipe.LayerwiseLearningRateDecay;
        }

        if (recipe.ExcludeBiasAndNormFromWeightDecay) options.PaperExcludesBiasAndNormFromWeightDecay = true;
    }

    /// <summary>Applies the Adam-family moments, and stops them being adapted away.</summary>
    /// <remarks>
    /// UseAdaptiveBetas defaults to true and clamps the running betas into [MinBeta1, MaxBeta1]
    /// on every step, so a paper value outside that band is silently replaced. Declaring a beta
    /// therefore also means declaring that it does not move.
    /// </remarks>
    private static void ApplyAdamFamily<T, TInput, TOutput>(
        AdamOptimizerOptions<T, TInput, TOutput> options, PaperOptimizerAttribute recipe)
    {
        if (!double.IsNaN(recipe.Beta1)) options.Beta1 = recipe.Beta1;
        if (!double.IsNaN(recipe.Beta2)) options.Beta2 = recipe.Beta2;
        if (!double.IsNaN(recipe.Epsilon)) options.Epsilon = recipe.Epsilon;
        if (!double.IsNaN(recipe.Beta1) || !double.IsNaN(recipe.Beta2))
            options.UseAdaptiveBetas = false;
    }

    /// <summary>Fills a phase's unstated values from the phase it declares it inherits.</summary>
    /// <remarks>
    /// SPEAR-TTS states its second stage as using the same optimizer and schedule as its first.
    /// Copying those values into the declaration by hand would be a transcription the paper never
    /// made, and two copies of a number drift the first time one is corrected.
    /// </remarks>
    /// <returns>
    /// A merged view. Neither input is modified: a declaration records what a paper says, and that
    /// cannot depend on which other declaration happened to be read alongside it.
    /// </returns>
    private static PaperOptimizerAttribute Merge(
        PaperOptimizerAttribute child, PaperOptimizerAttribute parent)
    {
        var merged = new PaperOptimizerAttribute(
            child.Optimizer == OptimizerKind.Unspecified ? parent.Optimizer : child.Optimizer)
        {
            Phase = child.Phase,
            Variant = child.Variant,
            Component = child.Component,
            Provenance = child.Provenance,
            Source = child.Source,

            LearningRate = Pick(child.LearningRate, parent.LearningRate),
            MinLearningRate = Pick(child.MinLearningRate, parent.MinLearningRate),
            WeightDecay = Pick(child.WeightDecay, parent.WeightDecay),
            Beta1 = Pick(child.Beta1, parent.Beta1),
            Beta2 = Pick(child.Beta2, parent.Beta2),
            Epsilon = Pick(child.Epsilon, parent.Epsilon),
            Momentum = Pick(child.Momentum, parent.Momentum),
            Rho = Pick(child.Rho, parent.Rho),
            DecayRate = Pick(child.DecayRate, parent.DecayRate),
            MaxGradientNorm = Pick(child.MaxGradientNorm, parent.MaxGradientNorm),
            WarmupFraction = Pick(child.WarmupFraction, parent.WarmupFraction),
            HoldFraction = Pick(child.HoldFraction, parent.HoldFraction),
            EmaDecay = Pick(child.EmaDecay, parent.EmaDecay),
            LayerwiseLearningRateDecay = Pick(
                child.LayerwiseLearningRateDecay, parent.LayerwiseLearningRateDecay),

            UseNesterov = child.UseNesterov || parent.UseNesterov,
            ExcludeBiasAndNormFromWeightDecay =
                child.ExcludeBiasAndNormFromWeightDecay || parent.ExcludeBiasAndNormFromWeightDecay,
            VelocityIncludesLearningRate = child.VelocityIncludesLearningRate || parent.VelocityIncludesLearningRate,
            WarmupSteps = child.WarmupSteps > 0 ? child.WarmupSteps : parent.WarmupSteps,
            StepSize = child.StepSize > 0 ? child.StepSize : parent.StepSize,
            ReferenceBatchSize = child.ReferenceBatchSize > 0
                ? child.ReferenceBatchSize : parent.ReferenceBatchSize,
            // A stage that states its own length in one unit does not inherit the other.
            Epochs = child.Epochs > 0 || child.TrainingSteps > 0 ? child.Epochs : parent.Epochs,
            TrainingSteps = child.Epochs > 0 || child.TrainingSteps > 0 ? child.TrainingSteps : parent.TrainingSteps,
            EarlyStoppingPatience = child.EarlyStoppingPatience > 0
                ? child.EarlyStoppingPatience : parent.EarlyStoppingPatience,
            GradientAccumulationSteps = child.GradientAccumulationSteps > 0
                ? child.GradientAccumulationSteps : parent.GradientAccumulationSteps,

            Schedule = child.Schedule != LearningRateSchedulerType.Constant
                ? child.Schedule : parent.Schedule,
            PostWarmupDecay = child.PostWarmupDecay != LinearWarmupScheduler.DecayMode.Constant
                ? child.PostWarmupDecay : parent.PostWarmupDecay,
            ScheduleStepMode = child.ScheduleStepMode != SchedulerStepMode.StepPerBatch
                ? child.ScheduleStepMode : parent.ScheduleStepMode,
            CyclicPolicy = child.CyclicPolicy != CyclicLRScheduler.CyclicMode.Triangular
                ? child.CyclicPolicy : parent.CyclicPolicy,

            Milestones = child.Milestones.Length > 0 ? child.Milestones : parent.Milestones,
            MilestoneFractions = child.MilestoneFractions.Length > 0
                ? child.MilestoneFractions : parent.MilestoneFractions,
            SearchedValues = child.SearchedValues.Length > 0
                ? child.SearchedValues : parent.SearchedValues,
        };

        return merged;
    }

    /// <summary>The child's value when it states one, otherwise the inherited value.</summary>
    private static double Pick(double child, double parent)
        => double.IsNaN(child) ? parent : child;

    /// <summary>Applies the recipe elements that live outside the optimizer options.</summary>
    /// <remarks>
    /// <para>
    /// A declaration can now state more than the optimizer can carry. Anything this library has no
    /// machinery for is reported rather than dropped, because a recipe that is recorded and not
    /// applied, with nothing saying so, is worse than one that was never recorded: it reads as
    /// evidence the model trains the way its paper says.
    /// </para>
    /// <para>
    /// These are reported once, at construction, rather than per step. The report is a statement
    /// about how this model was configured, not a running log.
    /// </para>
    /// </remarks>
    private static void ReportUnsupportedElements(PaperOptimizerAttribute recipe, AiDotNet.Models.Options.ModelOptions? options)
    {
        // A model whose options keep the paper's average and evaluate it (ModelOptions.EmaDecay, EvalWithEmaWeights)
        // trains and reports the model the paper does.
        if (!double.IsNaN(recipe.EmaDecay)
            && !(options is { EvalWithEmaWeights: true } && options.EmaDecay == recipe.EmaDecay))
        {
            _pendingUnhonoured.Value?.Add(
                $"the paper keeps an exponential moving average of the weights at decay "
                + $"{recipe.EmaDecay:G6} and evaluates the averaged weights; this model's options do not "
                + "(set EmaDecay to that value and EvalWithEmaWeights), so the model produced here is not "
                + "the one the paper reports");
        }

        if (recipe.EarlyStoppingPatience > 0)
        {
            _pendingUnhonoured.Value?.Add(
                $"the paper stops early after {recipe.EarlyStoppingPatience} epochs without "
                + "improvement; training here runs to its configured length instead");
        }

        if (recipe.Provenance == RecipeProvenance.Searched && recipe.SearchedValues.Length > 0)
        {
            _pendingCautions.Value?.Add(
                "the declared learning rate is one of "
                + $"{string.Join(", ", recipe.SearchedValues.Select(v => v.ToString("G6")))} that the "
                + "paper searched over, not a value it prescribes");
        }

        if (recipe.Provenance == RecipeProvenance.PerDataset)
        {
            _pendingCautions.Value?.Add(
                "the paper sets this value per dataset; the declared one is an example rather than "
                + "the value it prescribes");
        }
    }

    /// <summary>The batch a rate was actually tuned for, accumulation included.</summary>
    /// <remarks>
    /// A paper reporting "batch size 32, accumulate 2" tuned its rate for an effective 64. Reading
    /// the per-step figure instead scales by half the right factor while citing a rule that assumes
    /// otherwise -- a wrong number wearing a real citation, which is the failure mode this feature
    /// exists to prevent.
    /// </remarks>
    private static int EffectiveReferenceBatch(PaperOptimizerAttribute recipe)
        => recipe.GradientAccumulationSteps > 1
            ? recipe.ReferenceBatchSize * recipe.GradientAccumulationSteps
            : recipe.ReferenceBatchSize;

    /// <summary>Reports a hand-built value that disagrees with the paper.</summary>
    /// <remarks>
    /// An unstated value is skipped rather than compared against zero: a paper that says nothing
    /// about weight decay is not a paper that says zero, and treating the two alike would report a
    /// deviation on every model that simply declares less than the whole recipe.
    /// </remarks>
    private static void Compare(
        object options, string propertyName, double declared, string label, List<string> mismatches)
    {
        if (double.IsNaN(declared)) return;

        PropertyInfo? property = options.GetType().GetProperty(
            propertyName, BindingFlags.Public | BindingFlags.Instance);
        if (property is null || property.PropertyType != typeof(double)) return;

        double actual = (double)(property.GetValue(options) ?? 0.0);
        if (Math.Abs(actual - declared) <= Math.Abs(declared) * 1e-9) return;

        mismatches.Add($"the paper states {label} {declared:G6} but this model builds {actual:G6}");
    }

    /// <summary>An options object's own weight-decay property, or null when it has none.</summary>
    private static PropertyInfo? NativeWeightDecay(object options)
    {
        var property = options.GetType().GetProperty("WeightDecay", BindingFlags.Public | BindingFlags.Instance);
        return property is not null && property.PropertyType == typeof(double) ? property : null;
    }

    /// <summary>Reports a declared weight decay that an optimizer without a decay setting does not apply as explicit L2
    /// of the same strength.</summary>
    private static void CompareCoupledWeightDecay<T, TInput, TOutput>(object options, double declared, List<string> mismatches)
    {
        if (double.IsNaN(declared) || declared <= 0 || NativeWeightDecay(options) is not null) return;
        double applied = options is GradientBasedOptimizerOptions<T, TInput, TOutput> { RegularizationExplicitlySet: true } gradientBased
            && gradientBased.Regularization.GetOptions() is { Type: RegularizationType.L2 } l2 ? l2.Strength : 0.0;
        if (Math.Abs(applied - declared) <= declared * 1e-9) return;
        mismatches.Add($"the paper states WeightDecay {declared:G6} but this model applies {applied:G6}");
    }

    /// <summary>
    /// Gives an optimizer without a weight-decay setting of its own (Adam, SGD) the decay a model's options configure, as
    /// L2 regularization of the same strength. 0 or an unset (NaN) value adds nothing.
    /// </summary>
    internal static TOptions ApplyCoupledWeightDecay<T, TInput, TOutput, TOptions>(TOptions options, double weightDecay)
        where TOptions : GradientBasedOptimizerOptions<T, TInput, TOutput>
    {
        if (double.IsNaN(weightDecay) || weightDecay == 0) return options;
        if (double.IsInfinity(weightDecay) || weightDecay < 0)
            throw new ArgumentOutOfRangeException(nameof(weightDecay), weightDecay, "Weight decay must be finite and not negative.");
        options.Regularization = new AiDotNet.Regularization.L2Regularization<T, TInput, TOutput>(new RegularizationOptions
        {
            Type = RegularizationType.L2, Strength = weightDecay, L1Ratio = 0.0,
        });
        return options;
    }

    internal static IReadOnlyList<TrainingRecipeReport> ReportsFor(object? model)
    {
        if (model is null) return [];
        if (!_reports.TryGetValue(model, out var list)) return [];
        lock (list) return list.ToArray();
    }


    /// <summary>
    /// Adapts paper-scale values to the run this options object actually describes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A paper's hyperparameters are chosen for a paper's training run. Transplanted unchanged into
    /// a much shorter run or a much smaller batch they do not merely underperform, they stop
    /// training altogether -- which is not a faithful reproduction of the paper either. Two
    /// adjustments, both with established justification rather than invented ratios:
    /// </para>
    /// <para>
    /// <b>Warmup.</b> A 4000-step warmup inside a 100-step run leaves the learning rate at
    /// essentially zero for the whole run, so parameters never move. Warmup is rescaled to the same
    /// proportion of the run it occupies in the paper, floored at one step. This mirrors what #1835
    /// already does for GaussianSplatting's densification window, which would otherwise never fire
    /// because its start iteration exceeded the configured run.
    /// </para>
    /// <para>
    /// <b>Learning rate versus batch.</b> A rate is only meaningful for the batch it was tuned at.
    /// Where the recipe declares <c>ReferenceBatchSize</c> and the caller states the batch the model
    /// trains at, the rate is scaled linearly by their ratio, following the linear scaling rule of
    /// Goyal et al. 2017: MobileNetV3's 0.1 at batch 4096 becomes 7.8e-4 at batch 32. Without a stated
    /// batch the paper's rate stands. The optimizer options' own <c>BatchSize</c> is a generic default
    /// (32) that a model's <c>Train(sample)</c> path never uses, and scaling to it cut every recipe's
    /// rate by reference/32: TorToise trained at 3.1e-6 instead of 1e-4 and Time-MoE at 3.1e-5
    /// instead of 1e-3, too slow for either to memorize a single sample in 100 steps.
    /// </para>
    /// <para>
    /// Both are no-ops when the run already matches the paper's scale, so a full-scale training run
    /// gets the paper's numbers unmodified.
    /// </para>
    /// </remarks>
    private static void ScaleToConfiguredRun(
        object options, PaperOptimizerAttribute recipe, bool scaleLearningRateToBatch, int batchSizeOverride)
    {
        // A rate supplied by the caller is already the configured rate. And only a batch the caller states is a
        // batch the model trains at: the optimizer's generic default BatchSize is not the batch of a model's own
        // Train(sample) path, so without one the paper's rate is kept rather than scaled to a fiction.
        if (scaleLearningRateToBatch && recipe.ReferenceBatchSize > 0 && !double.IsNaN(recipe.LearningRate)
            && batchSizeOverride <= 0)
        {
            NoteCaution(
                $"the paper's learning rate {recipe.LearningRate:G6} was tuned at batch {EffectiveReferenceBatch(recipe)}; "
                + "no training batch was configured, so it is applied unscaled");
        }

        // The caller's batch is the batch the model trains at, whether or not the rate is scaled to it.
        if (batchSizeOverride > 0)
        {
            SetInt(options, "BatchSize", batchSizeOverride);
        }

        if (scaleLearningRateToBatch && recipe.ReferenceBatchSize > 0 && !double.IsNaN(recipe.LearningRate)
            && batchSizeOverride > 0)
        {
            int batch = batchSizeOverride;
            int reference = EffectiveReferenceBatch(recipe);
            if (batch > 0 && batch != reference)
            {
                (double factor, string rule) = BatchScaling(recipe.Optimizer, batch, reference);
                double scaled = recipe.LearningRate * factor;
                SetDouble(options, "InitialLearningRate", scaled);
                NoteAdaptation(
                    "LearningRate",
                    $"{recipe.LearningRate:G6} at batch {reference}",
                    $"{scaled:G6} at batch {batch}",
                    rule);
            }
        }

    }

    // A longer declared warmup is not applied in full to a run of unknown length: 4000 steps at a rate near zero would
    // leave a short run untrained.
    private const int LongestWarmupWithoutRunLength = 100;
    private const int WarmupWithoutRunLength = 10;

    /// <summary>
    /// The paper's warmup length, rescaled when the run is shorter than the warmup or its length is not known.
    /// </summary>
    /// <remarks>
    /// A 4000-step warmup inside a 100-step run holds the learning rate at essentially zero for the
    /// entire run, so parameters never move -- which reproduces the paper no better than ignoring
    /// the warmup would. Warmup keeps its share of the run instead of its absolute length, floored
    /// at one step. Ten percent is what the paper's own 4000 steps works out to against its
    /// 100k-step schedule, so the shape is preserved rather than invented, and a full-length run
    /// gets the paper's 4000 unchanged.
    /// </remarks>
    /// <param name="recipe">The declared recipe.</param>
    /// <param name="runLength">The run's length in the unit the schedule steps in, or 0 when it is not known.</param>
    private static int EffectiveWarmupSteps(PaperOptimizerAttribute recipe, int runLength)
    {
        bool isShare = !double.IsNaN(recipe.WarmupFraction) && recipe.WarmupFraction > 0;

        // A fraction is exact at any run length, so it is computed rather than adapted.
        if (isShare && runLength > 0) return Math.Max(1, (int)Math.Round(runLength * recipe.WarmupFraction));
        if (recipe.WarmupSteps <= 0) return isShare ? WarmupWithoutRunLength : 0;
        if (recipe.WarmupSteps < (runLength > 0 ? runLength : LongestWarmupWithoutRunLength)) return recipe.WarmupSteps;

        int scaled = runLength > 0 ? Math.Max(1, runLength / 10) : WarmupWithoutRunLength;
        NoteAdaptation(
            "WarmupSteps",
            $"{recipe.WarmupSteps} steps",
            runLength > 0 ? $"{scaled} steps over a {runLength}-step run" : $"{scaled} steps until the run's length is known",
            "warmup held at its share of the run; same treatment as the #1835 densification window");
        return scaled;
    }

    /// <summary>
    /// The schedule <paramref name="recipe"/> declares for a run of <paramref name="runLength"/> steps, or epochs when it
    /// steps per epoch.
    /// </summary>
    /// <param name="recipe">The declared recipe.</param>
    /// <param name="baseRate">The recipe's rate for the batch in use.</param>
    /// <param name="modelDimension">The model dimension, which a Noam schedule needs, or 0.</param>
    /// <param name="runLength">The run's length, or 0 when it is not known.</param>
    /// <remarks>
    /// Without a known length, as when a caller steps the model itself, a schedule that depends on it warms up and then
    /// holds its peak rate. Guessing a length would end the decay there and leave the rest of the run at the final rate,
    /// often zero. A training loop that knows its length passes it before the first step
    /// (<see cref="GradientBasedOptimizerBase{T, TInput, TOutput}.BeginTrainingRun"/>).
    /// </remarks>
    private static ILearningRateScheduler? ScheduleForRun(
        PaperOptimizerAttribute recipe, double baseRate, int modelDimension, int runLength)
    {
        int warmupSteps = EffectiveWarmupSteps(recipe, runLength);
        if (runLength <= 0 && DependsOnRunLength(recipe, warmupSteps))
        {
            // Without the model's width a Noam schedule peaks at the rate the recipe states.
            bool noam = recipe.Schedule == LearningRateSchedulerType.Noam && modelDimension > 0;
            double peak = noam ? 1.0 / Math.Sqrt((double)modelDimension * recipe.WarmupSteps) : baseRate;

            // These two ramp up by themselves, so they declare no separate warmup.
            if (warmupSteps == 0 && recipe.Schedule is LearningRateSchedulerType.OneCycle or LearningRateSchedulerType.Cyclic)
                warmupSteps = WarmupWithoutRunLength;
            return warmupSteps > 0
                ? new LinearWarmupScheduler(
                    peak, warmupSteps, warmupInitLr: FirstWarmupRate(peak, warmupSteps),
                    decayMode: LinearWarmupScheduler.DecayMode.Constant)
                : new ConstantLRScheduler(peak);
        }

        var scheduler = BuildScheduler(recipe, baseRate, warmupSteps, runLength, modelDimension);
        return ComposeWarmup(scheduler, recipe, baseRate, warmupSteps, runLength);
    }

    /// <summary>
    /// The schedule <paramref name="recipe"/> declares for a run whose length is not known yet, for a model that builds its
    /// own optimizer: the warmup keeps its share and a schedule that needs the run's length holds its peak.
    /// </summary>
    internal static ILearningRateScheduler? ScheduleForUnknownRun(PaperOptimizerAttribute recipe, double baseRate)
    {
        if (recipe is null) throw new ArgumentNullException(nameof(recipe));
        ValidateSchedule(recipe);
        return ScheduleForRun(recipe, baseRate, modelDimension: 0, runLength: 0);
    }

    /// <summary>Whether the schedule's course after its warmup depends on how long the run is.</summary>
    /// <param name="recipe">The declared recipe.</param>
    /// <param name="warmupSteps">The warmup in use, which a run of unknown length can shorten.</param>
    private static bool DependsOnRunLength(PaperOptimizerAttribute recipe, int warmupSteps)
        => recipe.Schedule switch
        {
            LearningRateSchedulerType.CosineAnnealing or LearningRateSchedulerType.Polynomial
                or LearningRateSchedulerType.OneCycle or LearningRateSchedulerType.TriStage => true,
            LearningRateSchedulerType.LinearWarmup => recipe.PostWarmupDecay != LinearWarmupScheduler.DecayMode.Constant,
            LearningRateSchedulerType.MultiStep => recipe.MilestoneFractions.Length > 0,

            // A published half-cycle that long would ramp up over the whole of a short run.
            LearningRateSchedulerType.Cyclic => recipe.StepSize > LongestWarmupWithoutRunLength,

            // Their decay is counted in warmup lengths, so after a shortened warmup it would fall far too early.
            LearningRateSchedulerType.Noam => warmupSteps < recipe.WarmupSteps,
            LearningRateSchedulerType.NoamHoldAnnealing
                => warmupSteps < recipe.WarmupSteps || !double.IsNaN(recipe.HoldFraction),
            _ => false,
        };

    /// <summary>
    /// Writes the cadence a recipe's schedule is stepped at onto the optimizer options.
    /// </summary>
    /// <param name="options">The optimizer options a schedule was just attached to.</param>
    /// <param name="cadence">The cadence the recipe declares.</param>
    /// <remarks>
    /// <para>
    /// Always written, never conditionally. <c>GradientBasedOptimizerOptions.SchedulerStepMode</c>
    /// defaults to <c>StepPerEpoch</c>, and <c>GradientBasedOptimizerBase.OnBatchEnd</c> advances
    /// the schedule only under <c>StepPerBatch</c> (or during warmup under <c>WarmupThenEpoch</c>).
    /// Tape training signals batch ends and nothing on the <c>Train</c> path raises an epoch, so a
    /// schedule attached from a recipe was installed and then never advanced: the optimizer kept
    /// whatever rate the schedule reports at step 0, for the whole run.
    /// </para>
    /// <para>
    /// That is silent for a decaying schedule, which merely trains at its peak rate throughout, and
    /// destructive for one that ramps up. ECAPA-TDNN declares Cyclic Triangular2 between
    /// MinLearningRate 1e-8 and 1e-3; a cyclic schedule starts at its base, so the model trained at
    /// 1e-8 forever and its memorization probe moved loss from 0.438444 to 0.438423 across 100
    /// steps. Noam and LinearWarmup have the same shape and the same exposure.
    /// </para>
    /// <para>
    /// Skipping the write when the recipe asks for <c>StepPerBatch</c> looks safe and is not: it
    /// assumes the options already say <c>StepPerBatch</c>, and they say <c>StepPerEpoch</c>. That
    /// assumption left every recipe that did not explicitly ask for an epoch cadence -- which is
    /// almost all of them, since <c>StepPerBatch</c> is the attribute's own default -- with a
    /// schedule that never ticked.
    /// </para>
    /// </remarks>
    private static void ApplyScheduleCadence(object options, SchedulerStepMode cadence)
    {
        PropertyInfo? mode = options.GetType().GetProperty(
            "SchedulerStepMode", BindingFlags.Public | BindingFlags.Instance);

        if (mode is not null && mode.CanWrite && mode.PropertyType == typeof(SchedulerStepMode))
        {
            mode.SetValue(options, cadence);
        }
    }

    /// <summary>
    /// The half-cycle a cyclic schedule should actually use: the published one, or a proportional
    /// share of the run when the published one is longer than the run itself.
    /// </summary>
    /// <param name="declaredStepSize">The half-cycle the paper states, in steps.</param>
    /// <param name="totalSteps">The run length, or 0 when it is not known.</param>
    /// <remarks>
    /// <para>
    /// A published StepSize is stated in the units of that paper's own training run. ECAPA-TDNN
    /// declares a Triangular2 cycle with StepSize 65000 ramping 1e-8 to 1e-3, which is right for the
    /// run it was measured on and useless for a shorter one: 100 steps into a 65000-step ramp the
    /// rate is about 1.5e-6, roughly 650 times below the declared rate, so the model does not
    /// visibly train. That is what the generated memorization probe caught -- loss moved from
    /// 0.438444 to 0.438423 across 100 steps.
    /// </para>
    /// <para>
    /// Copying 65000 into a 100-step run misapplies the recipe rather than honouring it, so the
    /// half-cycle is scaled to fit: half the run, leaving room for one full up-and-down cycle. The
    /// shape of the schedule, which is the part the paper is actually asserting, is preserved. This
    /// mirrors <see cref="ResolveMilestones"/> and the TriStage hold fraction, both of which already
    /// resolve published positions against the real run length.
    /// </para>
    /// <para>
    /// With no horizon the declared value is kept unchanged: guessing a cycle for an unknown run
    /// length would be inventing a schedule rather than adapting one.
    /// </para>
    /// </remarks>
    private static int FittedHalfCycle(int declaredStepSize, int totalSteps)
    {
        if (totalSteps <= 0 || declaredStepSize <= totalSteps)
        {
            return declaredStepSize;
        }

        return Math.Max(1, totalSteps / 2);
    }

    /// <summary>Turns fractional decay points into the step numbers this run will actually reach.</summary>
    /// <remarks>
    /// Distinct and strictly increasing, because MultiStepLRScheduler requires increasing
    /// milestones and two fractions of a short run can round to the same step -- 0.9 and 0.95 of a
    /// 10-step run are both 9. Rounding them together would throw where the paper simply means
    /// "decay twice, near the end".
    /// </remarks>
    private static int[] ResolveMilestones(double[] fractions, int totalSteps)
    {
        var resolved = new List<int>();
        foreach (double fraction in fractions)
        {
            int step = Math.Max(1, (int)Math.Round(totalSteps * fraction));
            if (resolved.Count > 0 && step <= resolved[resolved.Count - 1]) step = resolved[resolved.Count - 1] + 1;
            if (step < totalSteps) resolved.Add(step);
        }

        return resolved.ToArray();
    }

    /// <summary>Where a warmup ramp starts, so its first step is not a no-op.</summary>
    /// <remarks>
    /// <para>
    /// A ramp computed as <c>step / warmup</c> returns exactly zero on step 0, so the first
    /// optimizer step moves nothing. Over a paper-length run that is one wasted step; over a short
    /// one it can be the whole warmup, and the model then appears not to train at all.
    /// </para>
    /// <para>
    /// The reference implementations avoid this by indexing the ramp from one -- Vaswani's Eq. 3
    /// is 1-indexed, and the fairseq and NeMo warmups both start at one step's worth of the peak.
    /// Starting the ramp there reproduces that shape without changing LinearWarmupScheduler, whose
    /// existing behaviour six test files already pin.
    /// </para>
    /// </remarks>
    private static double FirstWarmupRate(double baseRate, int warmupSteps)
        => warmupSteps > 0 ? baseRate / warmupSteps : baseRate;

    /// <summary>A warmup ramp that holds its peak, for runs too short to decay across.</summary>
    /// <remarks>
    /// Reported rather than silent. Holding the peak is the safe half of the paper's schedule --
    /// the model still trains -- but it is not the whole schedule, and a reproduction that never
    /// anneals is a different result from one that does.
    /// </remarks>
    private static ILearningRateScheduler WarmupWithoutDecay(
        PaperOptimizerAttribute recipe, double baseRate, int warmupSteps, int totalSteps)
    {
        if (recipe.PostWarmupDecay != LinearWarmupScheduler.DecayMode.Constant)
        {
            _pendingUnhonoured.Value?.Add(
                $"the paper decays the rate after warmup, but this run is {totalSteps} steps against "
                + $"{warmupSteps} of warmup, leaving nothing to decay across; the rate holds at its "
                + "peak instead");
        }

        return new LinearWarmupScheduler(
            baseRate, warmupSteps, warmupInitLr: FirstWarmupRate(baseRate, warmupSteps));
    }

    /// <summary>Puts a warmup ramp in front of a schedule that does not have one of its own.</summary>
    /// <remarks>
    /// "Warm up, then decay" is how most papers state a schedule, but only three of the shapes here
    /// contain their own warmup. Without composition a recipe declaring warmup alongside step,
    /// cosine or multi-step decay would build the decay and silently drop the ramp -- and dropping
    /// warmup is not a small loss: for a post-norm transformer it is the difference between
    /// training and diverging at the same rate.
    /// </remarks>
    private static ILearningRateScheduler? ComposeWarmup(
        ILearningRateScheduler? scheduler, PaperOptimizerAttribute recipe,
        double baseRate, int warmupSteps, int totalSteps)
    {
        if (warmupSteps <= 0) return scheduler;
        // A warmup over a constant rate: the constant schedule builds no scheduler of its own, and returning
        // that null here dropped the declared warmup entirely - S4's configured 32-step ramp never ran and its
        // first LAMB steps overshot at the full rate. Ramp in, then hold the base rate (DecayMode.Constant, so an
        // unknown run length cannot decay it to zero after the ramp).
        if (scheduler is null)
            return new LinearWarmupScheduler(
                baseRate, warmupSteps,
                warmupInitLr: FirstWarmupRate(baseRate, warmupSteps),
                decayMode: LinearWarmupScheduler.DecayMode.Constant);

        // These already ramp; wrapping them would warm up twice.
        if (recipe.Schedule is LearningRateSchedulerType.LinearWarmup
                            or LearningRateSchedulerType.TriStage
                            or LearningRateSchedulerType.Noam
                            or LearningRateSchedulerType.NoamHoldAnnealing
                            or LearningRateSchedulerType.OneCycle)
        {
            return scheduler;
        }

        try
        {
            // Prefer one scheduler over two whenever LinearWarmupScheduler can express the whole
            // curve, for two reasons.
            //
            // Faithfulness: SequentialLRScheduler restarts its child's step count at the milestone
            // (localStep = step - schedulerStartStep), so a cosine built for TMax = totalSteps runs
            // from the milestone out to totalSteps + warmupSteps and never reaches its declared
            // floor inside the run. The collapsed form decays across exactly the post-warmup span,
            // which is what "warm up over N steps, then cosine to zero" states.
            //
            // Cost: TryGetFusedLrSchedule has no case for SequentialLRScheduler, so composing one
            // drops the optimizer off the fused path onto the eager tape. That roughly doubled
            // allocation for every model declaring warmup alongside cosine decay -- ThreeDLLM's
            // census went 35.8 MB to 95.9 MB, past the 2.5x regression gate.
            if (CollapsibleDecayMode(recipe) is LinearWarmupScheduler.DecayMode decayMode
                && totalSteps > warmupSteps)
            {
                return new LinearWarmupScheduler(
                    baseRate, warmupSteps, totalSteps,
                    warmupInitLr: FirstWarmupRate(baseRate, warmupSteps),
                    decayMode: decayMode,
                    endLr: double.IsNaN(recipe.MinLearningRate) ? 0.0 : recipe.MinLearningRate);
            }

            // warmupInitLr defaults to 0, which makes the very first step a no-op: the update is
            // multiplied by a rate of exactly zero and the parameters come back bit-identical.
            // The two other places that build a warmup already start it one increment in, and
            // this one has to as well -- a model that only gets a few steps otherwise never moves.
            var ramp = new LinearWarmupScheduler(
                baseRate, warmupSteps, warmupInitLr: FirstWarmupRate(baseRate, warmupSteps));
            return new SequentialLRScheduler([ramp, scheduler], [warmupSteps]);
        }
        catch (Exception)
        {
            _pendingUnhonoured.Value?.Add(
                $"the paper warms up over {warmupSteps} steps before its {recipe.Schedule} schedule, "
                + "which could not be composed here; the schedule runs without the warmup");
            return scheduler;
        }
    }

    /// <summary>The decay mode expressing a recipe's post-warmup schedule, when one does.</summary>
    /// <remarks>
    /// Only the two shapes LinearWarmupScheduler decays in itself. Everything else -- step,
    /// multi-step, exponential, cyclic, plateau, one-cycle, and any polynomial that is not of
    /// degree one -- still needs the SequentialLRScheduler composition.
    /// </remarks>
    private static LinearWarmupScheduler.DecayMode? CollapsibleDecayMode(
        PaperOptimizerAttribute recipe)
        => recipe.Schedule switch
        {
            LearningRateSchedulerType.CosineAnnealing => LinearWarmupScheduler.DecayMode.Cosine,

            // Degree one is a straight line from the peak to the floor, which is exactly what the
            // Linear decay mode computes. A higher power curves, and has no mode here.
            LearningRateSchedulerType.Polynomial
                when double.IsNaN(recipe.DecayRate) || Math.Abs(recipe.DecayRate - 1.0) < 1e-12
                => LinearWarmupScheduler.DecayMode.Linear,

            _ => null,
        };

    /// <summary>The model dimension, when the options expose one under a name we recognise.</summary>
    /// <remarks>
    /// Only the Noam schedule needs this, and only because its peak rate is derived from the
    /// dimension rather than stated. Returns 0 when nothing matches, which leaves the schedule
    /// reported as unhonoured -- deliberately, since guessing a dimension would silently produce a
    /// peak rate that appears in no paper.
    /// </remarks>
    private static int ModelDimension(object options)
    {
        foreach (string name in new[] { "ModelDimension", "ModelDim", "HiddenDim", "HiddenSize",
                                        "EmbeddingSize", "EmbeddingDimension", "DModel" })
        {
            int value = GetInt(options, name);
            if (value > 0) return value;
        }

        return 0;
    }

    // The length the paper states in the unit its schedule steps in, or 0: what a schedule runs over until a training
    // loop says how long it is.
    private static int StatedRunLength(PaperOptimizerAttribute recipe)
        => recipe.ScheduleStepMode == SchedulerStepMode.StepPerBatch
            ? recipe.Epochs <= 0 ? recipe.TrainingSteps : 0
            : recipe.Epochs;

    private static int GetInt(object options, string propertyName)
    {
        PropertyInfo? property = options.GetType().GetProperty(
            propertyName, BindingFlags.Public | BindingFlags.Instance);
        if (property is null || property.PropertyType != typeof(int)) return 0;
        return (int)(property.GetValue(options) ?? 0);
    }

    /// <summary>The note for an optimizer that clips although its recipe states no clipping, else null.</summary>
    /// <remarks>
    /// The options clip at norm 1 unless told otherwise. A paper's silence does not show that its authors trained
    /// without clipping, so the setting stays and the report names it.
    /// </remarks>
    private static string? UnstatedClipping(object options)
    {
        var type = options.GetType();
        if (type.GetProperty("EnableGradientClipping")?.GetValue(options) is not true) return null;
        return $"gradients are clipped at norm {type.GetProperty("MaxGradientNorm")?.GetValue(options):G6}, which the declared "
            + "recipe does not state. Setting EnableGradientClipping = false disables the optimizer's clip only. "
            + "The model can still apply its own gradient limit.";
    }

    /// <summary>
    /// Stops the network's own default clip of 1 from overriding a paper that clips at a larger norm or not at all.
    /// </summary>
    /// <remarks>A network and its optimizer both clip, and the smaller norm wins.</remarks>
    private static void LeaveStatedClippingToOptimizer<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model, PaperOptimizerAttribute recipe)
    {
        if (model is NeuralNetworks.NeuralNetworkBase<T> network
            && (recipe.MaxGradientNorm > NeuralNetworks.NeuralNetworkBase<T>.DefaultMaxGradNorm || recipe.MaxGradientNorm <= 0.0))
            network.LeavesDefaultClippingToOptimizer = true;
    }

    /// <summary>Applies schedule and gradient-clipping settings, which live on the gradient-based base.</summary>
    /// <returns>The recipe's schedule for a run of a given length, or null when it has none to fit.</returns>
    private static Func<int, ILearningRateScheduler?>? ConfigureScheduleAndClipping(object options, PaperOptimizerAttribute recipe,
        double baseRate, int modelDimensionOverride, int trainingStepsOverride, ILearningRateScheduler? schedulerOverride)
    {
        Func<int, ILearningRateScheduler?>? scheduleForRun = null;
        if (!double.IsNaN(recipe.MaxGradientNorm))
        {
            SetBool(options, "EnableGradientClipping", recipe.MaxGradientNorm > 0.0);
            SetDouble(options, "MaxGradientNorm", recipe.MaxGradientNorm);
        }
        else if (UnstatedClipping(options) is { } caution)
        {
            NoteCaution(caution);
        }

        if (schedulerOverride is null && recipe.Schedule == LearningRateSchedulerType.Constant && recipe.WarmupSteps <= 0) return null;

        PropertyInfo? schedulerProperty = options.GetType().GetProperty(
            "LearningRateScheduler", BindingFlags.Public | BindingFlags.Instance);
        if (schedulerProperty is null || !schedulerProperty.CanWrite) return null;

        ILearningRateScheduler? scheduler = schedulerOverride;
        if (scheduler is null)
        {
            ValidateSchedule(recipe);
            int modelDimension = modelDimensionOverride > 0 ? modelDimensionOverride : ModelDimension(options);
            scheduler = ScheduleForRun(recipe, baseRate, modelDimension,
                trainingStepsOverride > 0 ? trainingStepsOverride : StatedRunLength(recipe));

            // A length the model's settings state is kept. A plateau follows the monitored error, whatever the run's
            // length, and keeps what it has seen of it.
            if (scheduler is not null && trainingStepsOverride <= 0 && recipe.Schedule != LearningRateSchedulerType.ReduceOnPlateau)
                scheduleForRun = runLength => ScheduleForRun(recipe, baseRate, modelDimension, runLength);
        }
        if (scheduler is not null)
        {
            schedulerProperty.SetValue(options, scheduler);

            // A schedule stated in epochs must be stepped in epochs, so the recipe chooses; and the
            // chosen cadence is always written, because the options do not already agree with it.
            // A plateau is one of the monitored error, which exists once per epoch. Stepped per batch it saw no
            // metric at all, counted every batch as "no improvement", and cut the rate until training stood still.
            ApplyScheduleCadence(options, scheduler is ReduceOnPlateauScheduler ? SchedulerStepMode.StepPerEpoch : recipe.ScheduleStepMode);
        }

        return scheduleForRun;
    }

    /// <summary>
    /// Builds the declared schedule, or <c>null</c> when it cannot be expressed.
    /// </summary>
    /// <remarks>
    /// Deliberately conservative: an unrecognised or under-specified schedule yields <c>null</c> and
    /// the optimizer keeps its constant rate, rather than substituting a different curve. A wrong
    /// schedule is harder to notice than a missing one.
    /// </remarks>
    private static ILearningRateScheduler? BuildScheduler(
        PaperOptimizerAttribute recipe, double baseRate, int warmupSteps, int totalSteps,
        int modelDimension)
    {
        // A floor of zero is the usual published one, and it is also the correct fallback for the
        // schedulers below, all of which decay towards zero when no floor is named.
        double floor = double.IsNaN(recipe.MinLearningRate) ? 0.0 : recipe.MinLearningRate;
        // A smaller batch can scale the cyclic peak below the published floor. In that case
        // keep the published floor-to-peak ratio so the cycle still has a positive amplitude.
        if (recipe.Schedule == LearningRateSchedulerType.Cyclic && floor >= baseRate && recipe.LearningRate > floor)
            floor = baseRate * (floor / recipe.LearningRate);

        try
        {
            return recipe.Schedule switch
            {
                // The decay needs a horizon. Without one, decaySteps goes negative and every step
                // after warmup returns the floor -- a silent learning rate of zero, so the model
                // trains not at all while every declaration still reads as faithful. Caught by
                // Wav2Vec2's generated Training_ShouldChangeParameters, which failed with exactly
                // "learning rate is 0" the first time a decaying warmup was declared.
                LearningRateSchedulerType.LinearWarmup
                    when warmupSteps > 0 && recipe.PostWarmupDecay != LinearWarmupScheduler.DecayMode.Constant
                         && totalSteps > warmupSteps
                    => new LinearWarmupScheduler(baseRate, warmupSteps, totalSteps,
                                                 warmupInitLr: FirstWarmupRate(baseRate, warmupSteps),
                                                 decayMode: recipe.PostWarmupDecay, endLr: floor),

                // Warmup with no room to decay: keep the ramp, hold the peak, and say so.
                LearningRateSchedulerType.LinearWarmup when warmupSteps > 0
                    => WarmupWithoutDecay(recipe, baseRate, warmupSteps, totalSteps),

                // Needs the run length because every phase is stated as a share of it.
                LearningRateSchedulerType.TriStage when totalSteps > 0 && warmupSteps > 0
                    => new TriStageScheduler(
                           baseRate, warmupSteps,
                           holdSteps: double.IsNaN(recipe.HoldFraction)
                               ? 0 : (int)Math.Round(totalSteps * recipe.HoldFraction),
                           totalSteps: totalSteps, minLearningRate: floor,
                           decayPower: double.IsNaN(recipe.DecayRate) ? 1.0 : recipe.DecayRate),

                // Alone among the schedules here, Noam has no stated peak rate: it is
                // factor * d^-0.5 * min(t^-0.5, t * warmup^-1.5), a function of the model
                // dimension.
                LearningRateSchedulerType.Noam when modelDimension > 0 && warmupSteps > 0
                    // A shortened warmup keeps the paper's peak rate, which the formula alone would raise: 20-fold when
                    // 4000 steps become 10.
                    => new NoamSchedule(modelDimension, warmupSteps,
                        factor: warmupSteps < recipe.WarmupSteps ? Math.Sqrt((double)warmupSteps / recipe.WarmupSteps) : 1.0),

                // Without that dimension the peak is the rate the recipe states, and the factor that gives it leaves the
                // same curve: linear up to the peak, then the inverse square root of the step.
                LearningRateSchedulerType.Noam when warmupSteps > 0 && !double.IsNaN(recipe.LearningRate)
                    => new NoamSchedule(modelDimension: 1, warmupSteps, factor: baseRate * Math.Sqrt(warmupSteps)),

                // The bounds are the declared rate and floor; StepSize is the half-cycle, scaled to
                // the run when the published one would not fit inside it.
                LearningRateSchedulerType.Cyclic
                    when recipe.StepSize > 0 && !double.IsNaN(recipe.LearningRate)
                    => new CyclicLRScheduler(
                           baseLearningRate: floor, maxLearningRate: baseRate,
                           stepSizeUp: FittedHalfCycle(recipe.StepSize, totalSteps),
                           mode: recipe.CyclicPolicy,
                           gamma: double.IsNaN(recipe.DecayRate) ? 1.0 : recipe.DecayRate),

                LearningRateSchedulerType.MultiStep
                    when recipe.MilestoneFractions.Length > 0 && totalSteps > 0
                    => new MultiStepLRScheduler(
                           baseRate, ResolveMilestones(recipe.MilestoneFractions, totalSteps),
                           gamma: double.IsNaN(recipe.DecayRate) ? 0.1 : recipe.DecayRate,
                           minLearningRate: floor),

                LearningRateSchedulerType.MultiStep when recipe.Milestones.Length > 0
                    => new MultiStepLRScheduler(
                           baseRate, recipe.Milestones,
                           gamma: double.IsNaN(recipe.DecayRate) ? 0.1 : recipe.DecayRate,
                           minLearningRate: floor),

                // Hold length comes from HoldFraction, the same field TriStage uses, because both
                // schedules are warmup-hold-decay and only their decay shape differs.
                LearningRateSchedulerType.NoamHoldAnnealing
                    when warmupSteps > 0 && !double.IsNaN(recipe.LearningRate)
                    => new NoamHoldAnnealingScheduler(
                           baseRate, warmupSteps,
                           holdSteps: double.IsNaN(recipe.HoldFraction) || totalSteps <= 0
                               ? 0 : (int)Math.Round(totalSteps * recipe.HoldFraction),
                           decayRate: double.IsNaN(recipe.DecayRate) ? 0.5 : recipe.DecayRate),

                // With a StepSize the factor is reached over that many steps, along a smooth curve: rate^(step / StepSize),
                // as tf.train.exponential_decay does. A paper that decays in jumps declares Step instead.
                LearningRateSchedulerType.Exponential when !double.IsNaN(recipe.DecayRate)
                    => new ExponentialLRScheduler(
                           baseRate,
                           recipe.StepSize > 1 ? Math.Pow(recipe.DecayRate, 1.0 / recipe.StepSize) : recipe.DecayRate,
                           floor),

                LearningRateSchedulerType.Step when recipe.StepSize > 0 && !double.IsNaN(recipe.DecayRate)
                    => new StepLRScheduler(baseRate, recipe.StepSize, recipe.DecayRate, floor),

                // "Divide the rate by 10 when the error plateaus" is how a whole generation of
                // vision papers state their schedule, so leaving it unmapped would report the most
                // common published schedule in the catalogue as a deviation.
                LearningRateSchedulerType.ReduceOnPlateau
                    => new ReduceOnPlateauScheduler(
                           baseRate,
                           factor: double.IsNaN(recipe.DecayRate) ? 0.1 : recipe.DecayRate,
                           patience: recipe.StepSize > 0 ? recipe.StepSize : 10,
                           minLearningRate: floor),

                LearningRateSchedulerType.CosineAnnealing when totalSteps > 0
                    => new CosineAnnealingLRScheduler(baseRate, totalSteps, floor),

                LearningRateSchedulerType.Polynomial when totalSteps > 0
                    => new PolynomialLRScheduler(
                           baseRate, totalSteps,
                           power: double.IsNaN(recipe.DecayRate) ? 1.0 : recipe.DecayRate,
                           endLearningRate: floor),

                LearningRateSchedulerType.OneCycle when totalSteps > 0
                    => warmupSteps > 0
                        ? new OneCycleLRScheduler(baseRate, totalSteps, pctStart: (double)warmupSteps / totalSteps)
                        : new OneCycleLRScheduler(baseRate, totalSteps),

                // Reached only when an arm could not match because RUNTIME data is missing --
                // no known run length, no discoverable model dimension. A malformed or
                // unmapped declaration was already rejected by ValidateSchedule.
                _ => Unexpressible(recipe),
            };
        }
        catch (Exception)
        {
            // A scheduler whose constructor rejects these arguments must not take the model's
            // construction down with it; falling back to a constant rate is recoverable. But it is
            // reported rather than swallowed -- a silently missing schedule is the failure this
            // whole report exists to make impossible.
            _pendingUnhonoured.Value?.Add(
                $"the paper's {recipe.Schedule} schedule could not be constructed from the declared "
                + "parameters; a constant learning rate is in use");
            return null;
        }
    }


    /// <summary>Rejects a declaration this library can never honour, before anything is built.</summary>
    /// <remarks>
    /// Runs outside the construction try/catch on purpose. That catch exists so a scheduler
    /// constructor rejecting its arguments cannot take the model down, but it would equally
    /// swallow these, turning a malformed declaration back into the silent constant rate this is
    /// meant to prevent. Everything checked here depends only on the recipe, never on the run.
    /// </remarks>
    private static void ValidateSchedule(PaperOptimizerAttribute recipe)
    {
        switch (recipe.Schedule)
        {
            case LearningRateSchedulerType.Exponential when double.IsNaN(recipe.DecayRate):
                throw new ArgumentException(
                    "Exponential scheduling requires DecayRate.", nameof(recipe));

            case LearningRateSchedulerType.Step when recipe.StepSize <= 0 || double.IsNaN(recipe.DecayRate):
                throw new ArgumentException(
                    "Step scheduling requires a positive StepSize and a DecayRate.", nameof(recipe));

            case LearningRateSchedulerType.Constant:
            case LearningRateSchedulerType.LinearWarmup:
            case LearningRateSchedulerType.TriStage:
            case LearningRateSchedulerType.Noam:
            case LearningRateSchedulerType.NoamHoldAnnealing:
            case LearningRateSchedulerType.Exponential:
            case LearningRateSchedulerType.Step:
            case LearningRateSchedulerType.MultiStep:
            case LearningRateSchedulerType.CosineAnnealing:
            case LearningRateSchedulerType.Polynomial:
            case LearningRateSchedulerType.OneCycle:
            case LearningRateSchedulerType.Cyclic:
            case LearningRateSchedulerType.ReduceOnPlateau:
                return;

            default:
                throw new NotSupportedException(
                    "Paper optimizer recipes do not express " + recipe.Schedule
                        + "; choose a supported schedule or extend the recipe contract.");
        }
    }
    /// <summary>Reports a declared schedule this library cannot express, and returns no scheduler.</summary>
    private static ILearningRateScheduler? Unexpressible(PaperOptimizerAttribute recipe)
    {
        if (recipe.Schedule != LearningRateSchedulerType.Constant)
        {
            string cause = recipe.Schedule == LearningRateSchedulerType.Noam
                ? "neither the model's width nor a peak rate is known"
                : "the run's length or a setting it needs is not known";
            _pendingUnhonoured.Value?.Add(
                $"the paper's {recipe.Schedule} schedule could not be built because {cause}; a constant learning rate is in use");
        }

        return null;
    }
    /// <summary>The declaration matching this model: variant-specific when one exists, else unkeyed.</summary>
    internal static PaperOptimizerAttribute? Find(
        object? model,
        string component = "",
        TrainingPhase phase = TrainingPhase.PreTraining)
    {
        if (model is null) return null;

        var declarations = _byModelType.GetOrAdd(
            model.GetType(),
            static type => (PaperOptimizerAttribute[])type
                .GetCustomAttributes(typeof(PaperOptimizerAttribute), inherit: true));

        if (declarations.Length == 0) return null;

        string? variant = (model as IPaperOptimizerVariant)?.PaperOptimizerVariant;

        // Two independent keys, each with the same precedence rule: an exact match beats the
        // unnamed fallback. Ranking them rather than returning the first match matters because the
        // shared model-wide declaration is usually written FIRST, so a first-wins scan would hand
        // back the default and silently ignore the component's own row.
        PaperOptimizerAttribute? best = null;
        int bestRank = -1;

        foreach (var declaration in declarations)
        {
            // An unspecified optimizer normally means an empty declaration worth skipping, but a
            // phase that INHERITS its optimizer states exactly that and is not empty at all. The
            // guard predates inheritance and silently discarded every inheriting phase.
            if (declaration.Optimizer == OptimizerKind.Unspecified
                && declaration.InheritsFrom == TrainingPhase.Unspecified)
            {
                continue;
            }

            bool componentExact = declaration.Component.Length > 0
                && string.Equals(declaration.Component, component, StringComparison.OrdinalIgnoreCase);
            bool componentFallback = declaration.Component.Length == 0;
            if (!componentExact && !componentFallback) continue;

            bool variantExact = declaration.Variant.Length > 0
                && !string.IsNullOrEmpty(variant)
                && string.Equals(declaration.Variant, variant, StringComparison.OrdinalIgnoreCase);
            bool variantFallback = declaration.Variant.Length == 0;
            if (!variantExact && !variantFallback) continue;

            // Component is the stronger key: it selects which PART of the model is being built,
            // whereas variant only picks a size for that part.
            // Phase outranks both: it selects WHICH recipe is being asked for, where variant
            // and component only narrow one. A fine-tuning caller must not be handed the
            // pre-training rate because the pre-training row also matched its component.
            if (declaration.Phase != phase) continue;

            int rank = (componentExact ? 2 : 0) + (variantExact ? 1 : 0);
            if (rank > bestRank)
            {
                bestRank = rank;
                best = declaration;
            }
        }

        if (best is null || best.InheritsFrom == TrainingPhase.Unspecified) return best;

        // A phase that inherits is resolved against its parent, which is itself resolved
        // first so a chain of stages works. Self-reference would recurse forever and means a
        // mistaken declaration rather than a real inheritance.
        if (best.InheritsFrom == best.Phase) return best;

        var parent = Find(model, component, best.InheritsFrom);
        return parent is null ? best : Merge(best, parent);
    }

    private static void SetDouble(object options, string propertyName, double value)
    {
        if (double.IsNaN(value)) return;

        PropertyInfo? property = options.GetType().GetProperty(
            propertyName, BindingFlags.Public | BindingFlags.Instance);
        if (property is null || !property.CanWrite || property.PropertyType != typeof(double)) return;

        property.SetValue(options, value);
    }

    private static void SetInt(object options, string propertyName, int value)
    {
        PropertyInfo? property = options.GetType().GetProperty(
            propertyName, BindingFlags.Public | BindingFlags.Instance);
        if (property is null || !property.CanWrite || property.PropertyType != typeof(int)) return;

        property.SetValue(options, value);
    }

    private static void SetBool(object options, string propertyName, bool value)
    {
        PropertyInfo? property = options.GetType().GetProperty(
            propertyName, BindingFlags.Public | BindingFlags.Instance);
        if (property is null || !property.CanWrite || property.PropertyType != typeof(bool)) return;

        property.SetValue(options, value);
    }
}
