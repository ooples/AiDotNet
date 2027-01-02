using AiDotNet.Data.Structures;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Data;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Validation;

namespace AiDotNet.MetaLearning;

/// <summary>
/// Unified base class for all meta-learning algorithms, providing both training infrastructure
/// and shared algorithm utilities.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// This base class follows the TimeSeriesModelBase pattern where the base class does heavy lifting
/// and concrete algorithm implementations override with their custom logic. It provides:
/// </para>
/// <list type="bullet">
/// <item>Configuration management and validation</item>
/// <item>Loss and accuracy computation</item>
/// <item>Model saving/loading with serialization</item>
/// <item>Training loop orchestration</item>
/// <item>Evaluation on multiple tasks</item>
/// <item>Gradient computation, clipping, and application utilities</item>
/// <item>Built-in inner/outer optimizer support with Adam defaults</item>
/// </list>
/// <para><b>For Algorithm Implementers:</b>
/// To create a new meta-learning algorithm:
/// 1. Extend this base class
/// 2. Set AlgorithmType in constructor
/// 3. Override MetaTrainCore() with your algorithm's meta-update logic
/// 4. Override AdaptCore() with your task adaptation strategy
/// 5. All shared functionality (metrics, saving, evaluation) is handled automatically
/// </para>
/// </remarks>
public abstract partial class MetaLearnerBase<T, TInput, TOutput> : ModelBase<T, TInput, TOutput>, IMetaLearner<T, TInput, TOutput>, IConfigurableModel<T>,
    ITrainingEpochReporter<T>
{

    /// <inheritdoc />
    /// <remarks>The inner model the meta-learner adapts. Both hand-written surfaces already delegated straight to it, so registering it is the same enumeration with the forwarding removed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent("meta-model", MetaModel);
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>The meta-model is saved whole, as declared child state, not only as the flat parameter vector. Its own
    /// serializer carries what the vector cannot: its architecture, input width and any fitted non-parameter state.
    /// Restoring only the vector into a learner built around a fresh inner model of another width left the
    /// constructed model in place, so the loaded learner predicted with the wrong shape.</para>
    /// <para>These are layout entries: they restore before the generated state and the parameter vector. When the
    /// restored meta-model's parameter layout differs from the one this learner was built around,
    /// <see cref="RebuildForMetaModel"/> resizes the learner's own members first, so the saved values that follow
    /// land in members of the saved size. A file written before these entries existed restores exactly as before,
    /// from the parameter vector alone.</para>
    /// <para><b>For Beginners:</b> Saving a meta-learner now saves the whole inner model it trains, so loading it
    /// gives you the same model even if the new learner was created around a blank or differently sized one.</para>
    /// </remarks>
    protected override void RegisterLayoutState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterLayoutState(state);
        state.DeclareChild<IFullModel<T, TInput, TOutput>>(
            "MetaLearnerBase.MetaModel",
            () => MetaModel,
            model =>
            {
                if (model is not null) MetaModel = model;
            });
        // A lazily sized head (see EnsureHeadLayout) is re-allocated at its saved widths before its saved values arrive.
        state.Declare(
            "MetaLearnerBase.HeadLayout",
            () => _headLayout.Length == 0 ? null : (int[])_headLayout.Clone(),
            value =>
            {
                if (value is not { Length: > 0 }) return;
                AllocateHead(value);
                _headLayout = (int[])value.Clone();
                InvalidateParameterComponents();
            });
        state.DeclareAfterRestore("MetaLearnerBase.$metaModelLayout", () =>
        {
            _cachedParamModel = null;
            InvalidateParameterComponents();
            long restoredCount = ParamModel.ParameterCount;
            if (restoredCount != _builtForMetaParameterCount)
            {
                _builtForMetaParameterCount = restoredCount;
                RebuildForMetaModel();
                InvalidateParameterComponents();
            }
        });
    }

    /// <inheritdoc />
    /// <remarks>
    /// The saved meta-model is restored as a child of this payload, so a neural meta-model adopts the architecture
    /// recorded with it - not the one this learner happened to be constructed around. Without the scope a direct
    /// <c>Deserialize</c> or <c>LoadModel</c> restored the saved layers but kept the constructed descriptor, so the
    /// next metadata call and the next save reported the wrong sizes.
    /// </remarks>
    public override void Deserialize(byte[] data)
    {
        using (AiDotNet.NeuralNetworks.SerializedArchitectureAdoption.Begin())
        {
            base.Deserialize(data);
        }
    }

    /// <summary>The meta-model parameter count this learner's own members are sized for.</summary>
    [AiDotNet.Attributes.Scratch]
    private long _builtForMetaParameterCount;

    /// <summary>
    /// Resizes the learner's own members after a restore installed a meta-model with a different parameter layout.
    /// </summary>
    /// <remarks>
    /// <para>Learners that size their own components from the meta-model at construction - a basis over its
    /// parameters, a per-parameter learning rate, a network over its feature width - override this and rebuild
    /// those components exactly as their constructor does, from <see cref="MetaModel"/> as it is now. The saved
    /// values are restored into the rebuilt members afterwards, so the rebuild only needs the right shapes.</para>
    /// <para><b>For Beginners:</b> If a learner keeps extra weights whose size depends on the inner model, this is
    /// where it re-creates them at the loaded model's size.</para>
    /// </remarks>
    protected virtual void RebuildForMetaModel()
    {
    }

    /// <summary>A cached parameter view of <see cref="MetaModel"/>: the same storage, never a second copy.</summary>
    [AiDotNet.Attributes.ParameterAlias(nameof(MetaModel))]
    private IParameterizable<T, TInput, TOutput>? _cachedParamModel;

    /// <summary>The meta-model's parameter surface, for every algorithm.</summary>
    /// <remarks>
    /// Each algorithm used to declare its own copy of this cache, and the parameter generator registered every copy
    /// - with the base's, and <see cref="BaseModel"/> - as a component. The learner's parameter vector repeated the
    /// meta-model's weights once per populated view, so it changed length as caches filled and a copy of a learner
    /// serialized a different vector from the original. One cache, declared an alias, now serves them all.
    /// </remarks>
    [AiDotNet.Attributes.ParameterAlias("meta-model")]
    protected IParameterizable<T, TInput, TOutput> ParamModel => _cachedParamModel ??= InterfaceGuard.Parameterizable(MetaModel);

    #region Fields

    /// <summary>
    /// The model being meta-trained.
    /// </summary>
    protected IFullModel<T, TInput, TOutput> MetaModel;

    /// <summary>
    /// The loss function used to evaluate task performance.
    /// </summary>
    /// <remarks>
    /// A loss the learner chose from its meta-model (<see cref="ClassificationLossFor"/>) is chosen again when
    /// <see cref="SetMetaModel"/> replaces the meta-model; a loss the caller supplied is kept.
    /// </remarks>
    protected ILossFunction<T> LossFunction;

    // Whether LossFunction was chosen from the meta-model's output contract rather than supplied by the caller.
    private readonly bool _lossChosenFromMetaModel;

    // The losses ClassificationLossFor returned, so the base constructor can tell them from a caller's loss.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<ILossFunction<T>, object> s_modelChosenLosses = new();
    private static readonly object ModelChosenMarker = new();

    /// <summary>
    /// Configuration options for meta-learning.
    /// </summary>
    protected readonly IMetaLearnerOptions<T> _options;

    /// <summary>
    /// Episodic data loader for sampling meta-learning tasks.
    /// </summary>
    protected readonly IEpisodicDataLoader<T, TInput, TOutput>? DataLoader;

    // NumOps inherited from ModelBase

    /// <summary>
    /// Random number generator for stochastic operations.
    /// </summary>
    protected Random RandomGenerator;

    /// <summary>
    /// Optimizer for meta-parameter updates (outer loop).
    /// </summary>
    /// <remarks>
    /// It takes the steps that go through <see cref="ApplyOuterGradients(Vector{T}, Vector{T}, double)"/> and
    /// <see cref="ApplyOuterUpdate"/>. Auxiliary parameters an algorithm updates by SPSA
    /// (<c>UpdateAuxiliaryParamsSPSA</c>) stay on plain SGD at the outer learning rate, as do the hand-coded updates
    /// of an algorithm's own meta-parameters (WarpGrad's warp layers, Meta-SGD's per-parameter rates, SImPa's psi).
    /// </remarks>
    protected readonly IGradientBasedOptimizer<T, TInput, TOutput>? MetaOptimizer;

    /// <summary>
    /// Optimizer for task adaptation (inner loop).
    /// </summary>
    protected readonly IGradientBasedOptimizer<T, TInput, TOutput>? InnerOptimizer;

    /// <summary>
    /// Current meta-training iteration count.
    /// </summary>
    protected int _currentIteration;

    // The vectors the last inner step returned; a step on anything else starts a new adaptation.
    private Vector<T>[]? _lastInnerStep;

    /// <summary>
    /// Tracks whether the expensive gradient fallback warning has been emitted.
    /// </summary>
    private bool _gradientFallbackWarningEmitted;

    #endregion

    #region Properties

    // Engine inherited from ModelBase

    /// <inheritdoc/>
    [AiDotNet.Attributes.ParameterAlias(nameof(MetaModel))]
    public IFullModel<T, TInput, TOutput> BaseModel => MetaModel;

    /// <inheritdoc/>
    public IMetaLearnerOptions<T> Options => _options;

    /// <inheritdoc/>
    public virtual ModelOptions GetOptions() => (ModelOptions)_options;

    /// <inheritdoc/>
    public int CurrentIteration => _currentIteration;

    /// <inheritdoc/>
    public abstract MetaLearningAlgorithmType AlgorithmType { get; }

    /// <inheritdoc/>
    public int AdaptationSteps => _options.AdaptationSteps;

    /// <inheritdoc/>
    public double InnerLearningRate => _options.InnerLearningRate;

    /// <inheritdoc/>
    public double OuterLearningRate => _options.OuterLearningRate;

    #endregion

    #region Constructors

    /// <summary>
    /// The default loss of a classification meta-learner that takes gradient steps on the meta-model's outputs, chosen
    /// from what those outputs are: categorical cross-entropy for class probabilities, binary cross-entropy for one
    /// probability, binary cross-entropy with logits for one raw score, and otherwise softmax cross-entropy on raw
    /// scores (PyTorch's <c>F.cross_entropy</c>, which MAML's reference code uses).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The output format is read, in order, from the network's output layer (a softmax or sigmoid activation, and its
    /// width), then from a probability or binary loss the model declares as its default, then from the output type (a
    /// <see cref="Vector{T}"/> holds one score per example). A training loss alone does not decide it: a softmax network
    /// trained with mean squared error still outputs probabilities.
    /// </para>
    /// <para>
    /// Categorical cross-entropy reads its inputs as probabilities and clamps them at a small epsilon. On a network
    /// that outputs raw scores, every score at or below zero then gets no gradient, so the inner loop cannot move a
    /// query to the class its support labels give it (issue #2979: relabeling the support set left the predictions
    /// unchanged). Softmax over a single score is always 1, so a one-score classifier gets a binary loss instead.
    /// </para>
    /// </remarks>
    /// <param name="metaModel">The meta-model, or null.</param>
    private protected static ILossFunction<T> ClassificationLossFor(IFullModel<T, TInput, TOutput>? metaModel)
    {
        var loss = ClassificationLossForOutputs(metaModel);
        s_modelChosenLosses.Remove(loss);
        s_modelChosenLosses.Add(loss, ModelChosenMarker);
        return loss;
    }

    /// <summary>
    /// The default loss of a classification meta-learner whose loss scores class scores it computes itself (distances
    /// to prototypes, or a head's class probabilities) rather than the meta-model's outputs: softmax cross-entropy,
    /// whatever the meta-model outputs.
    /// </summary>
    private protected static ILossFunction<T> ClassScoreLoss() => new CrossEntropyWithLogitsLoss<T>();

    private static ILossFunction<T> ClassificationLossForOutputs(IFullModel<T, TInput, TOutput>? metaModel)
    {
        int outputWidth = 0;
        if (metaModel is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network && network.Layers.Count > 0)
        {
            var head = network.Layers[network.Layers.Count - 1];
            if (ClassificationHeadContract.AppliesSoftmax(head))
                return new CategoricalCrossEntropyLoss<T>();
            if (head is AiDotNet.NeuralNetworks.Layers.LayerBase<T> withActivation
                && ((object?)withActivation.VectorActivation ?? withActivation.ScalarActivation)
                    is AiDotNet.ActivationFunctions.SigmoidActivation<T>)
                return new BinaryCrossEntropyLoss<T>();
            var shape = head.GetOutputShape();
            outputWidth = shape.Length > 0 ? shape[shape.Length - 1] : 0;
        }

        switch (metaModel?.DefaultLossFunction)
        {
            case CategoricalCrossEntropyLoss<T> probabilities:
                return probabilities;
            case BinaryCrossEntropyLoss<T> probability:
                return probability;
            case BinaryCrossEntropyWithLogitsLoss<T> score:
                return score;
        }

        return outputWidth == 1 || typeof(TOutput) == typeof(Vector<T>)
            ? new BinaryCrossEntropyWithLogitsLoss<T>()
            : new CrossEntropyWithLogitsLoss<T>();
    }

    /// <summary>
    /// Initializes a new instance of the MetaLearnerBase class.
    /// </summary>
    /// <param name="metaModel">The model to meta-train.</param>
    /// <param name="lossFunction">Loss function for evaluation.</param>
    /// <param name="options">Configuration options with all hyperparameters.</param>
    /// <param name="dataLoader">Optional episodic data loader for sampling tasks.</param>
    /// <param name="metaOptimizer">Optional optimizer for meta-updates, stepping at its own learning rate. If null,
    /// meta-updates use plain SGD at OuterLearningRate.</param>
    /// <param name="innerOptimizer">Optional optimizer for task adaptation, stepping at its own learning rate and reset
    /// for each adaptation. If null, adaptation uses plain SGD at InnerLearningRate.</param>
    /// <param name="optimizerUse">Which loops of the derived algorithm take their steps through these optimizers.</param>
    /// <exception cref="ArgumentNullException">Thrown when metaModel, lossFunction, or options is null.</exception>
    /// <exception cref="ArgumentException">Thrown when configuration validation fails, or when an optimizer is
    /// supplied for a loop the algorithm does not take gradient steps in.</exception>
    protected MetaLearnerBase(
        IFullModel<T, TInput, TOutput> metaModel,
        ILossFunction<T> lossFunction,
        IMetaLearnerOptions<T> options,
        IEpisodicDataLoader<T, TInput, TOutput>? dataLoader = null,
        IGradientBasedOptimizer<T, TInput, TOutput>? metaOptimizer = null,
        IGradientBasedOptimizer<T, TInput, TOutput>? innerOptimizer = null,
        MetaLearnerOptimizerUse optimizerUse = MetaLearnerOptimizerUse.InnerAndOuter)
    {
        Guard.NotNull(metaModel);
        MetaModel = metaModel;
        _builtForMetaParameterCount = InterfaceGuard.Parameterizable(metaModel).ParameterCount;
        Guard.NotNull(lossFunction);
        LossFunction = lossFunction;
        _lossChosenFromMetaModel = s_modelChosenLosses.TryGetValue(lossFunction, out _);
        Guard.NotNull(options);
        _options = options;

        if (!options.IsValid())
        {
            throw new ArgumentException("Invalid meta-learner options configuration.", nameof(options));
        }

        DataLoader = dataLoader;
        if (metaOptimizer is not null && (optimizerUse & MetaLearnerOptimizerUse.Outer) == 0)
            throw new ArgumentException(
                $"{GetType().Name} has no outer-loop gradient step for a meta-optimizer to take; leave MetaOptimizer null.",
                nameof(metaOptimizer));
        if (innerOptimizer is not null && (optimizerUse & MetaLearnerOptimizerUse.Inner) == 0)
            throw new ArgumentException(
                $"{GetType().Name} has no inner-loop gradient step for an inner optimizer to take; leave InnerOptimizer null.",
                nameof(innerOptimizer));
        if (metaOptimizer is not null && (object)metaOptimizer == (object?)innerOptimizer)
            throw new ArgumentException(
                "MetaOptimizer and InnerOptimizer must be separate instances: every adaptation resets the inner " +
                "optimizer's state, which would erase the outer optimizer's moments.",
                nameof(innerOptimizer));
        MetaOptimizer = metaOptimizer;
        InnerOptimizer = innerOptimizer;

        // Initialize random generator
        RandomGenerator = AiDotNet.Helpers.FitSeed.Start(options.RandomSeed, out int usedSeed);
        UsedSeed = usedSeed;
    }


    #endregion

    #region IMetaLearner Implementation

    /// <inheritdoc/>
    public abstract T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch);

    /// <inheritdoc/>
    public abstract IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task);

    /// <inheritdoc/>
    public virtual T Evaluate(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null)
        {
            throw new ArgumentNullException(nameof(taskBatch));
        }

        if (taskBatch.BatchSize == 0)
        {
            throw new ArgumentException("Task batch cannot be empty.", nameof(taskBatch));
        }

        var queryLosses = new List<T>();

        foreach (var task in taskBatch.Tasks)
        {
            BuildCancellation.ThrowIfRequested();

            // Adapt to the task using support set
            var adaptedModel = Adapt(task);

            // Evaluate on query set
            queryLosses.Add(ScoreClasses(adaptedModel, task.QueryInput, task.QueryOutput) is { } score
                ? score.Loss
                : ComputeLossFromOutput(adaptedModel.Predict(task.QueryInput), task.QueryOutput));
        }

        // Return average loss
        return ComputeMean(queryLosses);
    }

    /// <inheritdoc/>
    public virtual MetaTrainingStepResult<T> MetaTrainStep(int batchSize)
    {
        if (batchSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be a positive integer.");
        }

        if (DataLoader == null)
        {
            throw new InvalidOperationException("Cannot perform MetaTrainStep without an episodic data loader.");
        }

        BuildCancellation.ThrowIfRequested();

        var stopwatch = System.Diagnostics.Stopwatch.StartNew();

        // Sample task batch
        var tasks = DataLoader.GetTaskBatch(batchSize);
        var taskBatch = CreateTaskBatch(tasks);

        // Perform meta-training
        // An algorithm whose MetaTrain advances the iteration itself (for its own schedule) is not counted twice.
        int previousIteration = _currentIteration;
        var metaLoss = MetaTrain(taskBatch);
        if (_currentIteration == previousIteration) _currentIteration++;

        stopwatch.Stop();

        // MetaTrainingStepResult constructor: metaLoss, taskLoss, accuracy, numTasks, iteration, timeMs
        return new MetaTrainingStepResult<T>(
            metaLoss: metaLoss,
            taskLoss: metaLoss, // Use meta-loss as task loss for simplicity
            accuracy: NumOps.Zero, // Accuracy computed separately if needed
            numTasks: batchSize,
            iteration: _currentIteration,
            timeMs: stopwatch.Elapsed.TotalMilliseconds
        );
    }

    /// <summary>
    /// Performs a single meta-training step using a task sampler.
    /// This overload allows the new <see cref="ITaskSampler{T, TInput, TOutput}"/>
    /// infrastructure to be used alongside the existing data-loader-based workflow.
    /// </summary>
    /// <param name="sampler">The task sampler to draw a batch from.</param>
    /// <param name="batchSize">Number of tasks to sample.</param>
    /// <returns>A result containing the meta-loss and step metadata.</returns>
    public virtual MetaTrainingStepResult<T> MetaTrainStep(
        ITaskSampler<T, TInput, TOutput> sampler,
        int batchSize)
    {
        Guard.NotNull(sampler);
        if (batchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must be a positive integer.");

        BuildCancellation.ThrowIfRequested();

        var stopwatch = System.Diagnostics.Stopwatch.StartNew();

        var taskBatch = sampler.SampleBatch(batchSize);
        if (taskBatch.Tasks.Length == 0)
            throw new InvalidOperationException("Sampler returned an empty task batch.");
        // An algorithm whose MetaTrain advances the iteration itself (for its own schedule) is not counted twice.
        int previousIteration = _currentIteration;
        var metaLoss = MetaTrain(taskBatch);
        if (_currentIteration == previousIteration) _currentIteration++;

        stopwatch.Stop();

        return new MetaTrainingStepResult<T>(
            metaLoss: metaLoss,
            taskLoss: metaLoss,
            accuracy: NumOps.Zero,
            numTasks: taskBatch.Tasks.Length,
            iteration: _currentIteration,
            timeMs: stopwatch.Elapsed.TotalMilliseconds
        );
    }

    [Newtonsoft.Json.JsonIgnore]
    private Func<TrainingProgress<T>, bool>? _roundCallback;

    /// <summary>
    /// Called after every meta-iteration of <see cref="Train"/> with its loss. When it returns false, meta-training ends
    /// there and the learner keeps what it has learned. The builder sets it for its training callbacks; it is not saved.
    /// </summary>
    Func<TrainingProgress<T>, bool>? ITrainingEpochReporter<T>.TrainingEpochCallback
    {
        get => _roundCallback;
        set => _roundCallback = value;
    }

    /// <summary>How many meta-iterations <see cref="Train"/> runs unless it is stopped.</summary>
    internal int PlannedMetaIterations => _options.NumMetaIterations;

    /// <inheritdoc/>
    /// <remarks>A cancelled build ends it after the running meta-iteration with an <see cref="OperationCanceledException"/>.</remarks>
    public virtual MetaTrainingResult<T> Train()
    {
        if (DataLoader == null)
        {
            throw new InvalidOperationException("Cannot train without an episodic data loader.");
        }

        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        var lossHistory = new List<T>();
        var accuracyHistory = new List<T>();

        for (int iter = 0; iter < _options.NumMetaIterations; iter++)
        {
            BuildCancellation.ThrowIfRequested();

            var stepResult = MetaTrainStep(_options.MetaBatchSize);
            lossHistory.Add(stepResult.MetaLoss);
            accuracyHistory.Add(stepResult.Accuracy);

            // Checkpointing
            if (_options.EnableCheckpointing && _options.CheckpointFrequency > 0 &&
                iter > 0 && iter % _options.CheckpointFrequency == 0)
            {
                // Save checkpoint to current directory (override Save method for custom paths)
                Save($"checkpoint_{iter}.bin");
            }

            if (_roundCallback is { } callback
                && !callback(new TrainingProgress<T>(
                    iter, _options.NumMetaIterations, stepResult.MetaLoss, metrics: null, stopwatch.Elapsed,
                    (iter + 1) / Math.Max(stopwatch.Elapsed.TotalSeconds, 1e-9))))
            {
                break;
            }
        }

        // A build cancelled during the last iteration is a cancelled build, whatever the callback answered.
        BuildCancellation.ThrowIfRequested();

        stopwatch.Stop();

        // MetaTrainingResult constructor: lossHistory, accuracyHistory, trainingTime
        return new MetaTrainingResult<T>(
            lossHistory: new Vector<T>(lossHistory.ToArray()),
            accuracyHistory: new Vector<T>(accuracyHistory.ToArray()),
            trainingTime: stopwatch.Elapsed
        );
    }

    /// <inheritdoc/>
    public virtual MetaEvaluationResult<T> Evaluate(int numTasks)
    {
        if (numTasks <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(numTasks), numTasks, "Number of tasks must be a positive integer.");
        }

        if (DataLoader == null)
        {
            throw new InvalidOperationException("Cannot evaluate without an episodic data loader.");
        }

        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        var losses = new List<T>();
        var accuracies = new List<T>();

        for (int i = 0; i < numTasks; i++)
        {
            BuildCancellation.ThrowIfRequested();

            var task = DataLoader.GetNextTask();

            // Adapt to task
            var adaptedModel = Adapt(ToMetaLearningTask(task));

            // Evaluate on query set
            var (loss, accuracy) = ScoreAdaptedModel(adaptedModel, task.QuerySetX, task.QuerySetY);
            losses.Add(loss);
            accuracies.Add(accuracy);
        }

        stopwatch.Stop();

        // MetaEvaluationResult constructor: taskAccuracies, taskLosses, evaluationTime
        return new MetaEvaluationResult<T>(
            taskAccuracies: new Vector<T>(accuracies.ToArray()),
            taskLosses: new Vector<T>(losses.ToArray()),
            evaluationTime: stopwatch.Elapsed
        );
    }

    /// <summary>
    /// The loss and accuracy of an adapted model on labelled examples. A few-shot head scores with its own class
    /// mapping (its columns are the support classes in ascending label order, and a Vector output is one predicted
    /// class per row); a neural process scores its class logits on a classification task; any other model goes through
    /// <see cref="ComputeLossFromOutput"/> and <see cref="ComputeAccuracy"/>.
    /// </summary>
    private (T Loss, T Accuracy) ScoreAdaptedModel(IModel<TInput, TOutput, ModelMetadata<T>> adaptedModel, TInput input, TOutput expected)
    {
        if (ScoreClasses(adaptedModel, input, expected) is { } score) return score;

        var predictions = adaptedModel.Predict(input);
        return (ComputeLossFromOutput(predictions, expected), ComputeAccuracy(predictions, expected));
    }

    // The score of a model that knows its own classes, or null for any other.
    private (T Loss, T Accuracy)? ScoreClasses(IModel<TInput, TOutput, ModelMetadata<T>> adaptedModel, TInput input, TOutput expected)
        => adaptedModel switch
        {
            AiDotNet.MetaLearning.Algorithms.FewShotHeadModel<T, TInput, TOutput> head => head.Score(input, expected, LossFunction),
            AiDotNet.MetaLearning.Algorithms.NeuralProcessModel<T, TInput, TOutput> process => process.ScoreClasses(input, expected),
            AiDotNet.MetaLearning.Algorithms.MatchingNetworksModel<T, TInput, TOutput> matching => matching.Score(input, expected, LossFunction),
            AiDotNet.MetaLearning.Models.TADAMModel<T, TInput, TOutput> tadam => tadam.Score(input, expected, LossFunction),
            AiDotNet.MetaLearning.Models.RelationNetworkModel<T, TInput, TOutput> relation => relation.Score(input, expected, LossFunction),
            _ => null,
        };

    /// <inheritdoc/>
    public virtual MetaAdaptationResult<T> AdaptAndEvaluate(MetaLearningTask<T, TInput, TOutput> task)
    {
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();

        // Convert to IMetaLearningTask and adapt
        var metaTask = ToMetaLearningTask(task);
        var adaptedModel = Adapt(metaTask);

        // Evaluate on the query and support sets
        var (queryLoss, queryAccuracy) = ScoreAdaptedModel(adaptedModel, task.QuerySetX, task.QuerySetY);
        var (supportLoss, supportAccuracy) = ScoreAdaptedModel(adaptedModel, task.SupportSetX, task.SupportSetY);

        stopwatch.Stop();

        // MetaAdaptationResult constructor: queryAccuracy, queryLoss, supportAccuracy, supportLoss, adaptationSteps, adaptationTimeMs
        return new MetaAdaptationResult<T>(
            queryAccuracy: queryAccuracy,
            queryLoss: queryLoss,
            supportAccuracy: supportAccuracy,
            supportLoss: supportLoss,
            adaptationSteps: _options.AdaptationSteps,
            adaptationTimeMs: stopwatch.Elapsed.TotalMilliseconds
        );
    }

    /// <inheritdoc/>
    public IFullModel<T, TInput, TOutput> GetMetaModel() => MetaModel;

    /// <inheritdoc/>
    public void SetMetaModel(IFullModel<T, TInput, TOutput> model)
    {
        Guard.NotNull(model);
        MetaModel = model;

        // A loss chosen from the old meta-model's outputs may not fit the new one's (probabilities versus raw scores).
        if (_lossChosenFromMetaModel)
        {
            LossFunction = ClassificationLossFor(model);
        }

        // The cached parameter view and the registered components still point at the old model; drop both so
        // GetParameters, SetParameters and Serialize read the replacement.
        _cachedParamModel = null;
        InvalidateParameterComponents();

        // Reset optimizer state when the model changes to avoid stale momentum/velocity vectors
        // from the previous model's parameter space
        ResetOptimizerState();
    }

    // Distinguishes complete learner checkpoints from legacy encoder-only files.
    private const int LearnerCheckpointMagic = unchecked((int)0xA1D04D4C);
    private const int LearnerCheckpointVersion = 1;

    /// <inheritdoc/>
    /// <remarks>
    /// Saves the learner's complete model serialization, including encoder parameters, learner-owned
    /// weights and declared state, plus its training iteration. Declared optimizer buffers are retained.
    /// </remarks>
    public virtual void Save(string filePath)
    {
        byte[] payload = Serialize();
        using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        using var writer = new BinaryWriter(stream);
        writer.Write(LearnerCheckpointMagic);
        writer.Write(LearnerCheckpointVersion);
        writer.Write(_currentIteration);
        writer.Write(payload.Length);
        writer.Write(payload);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Complete checkpoints restore learner-owned state. Legacy encoder-only checkpoints and their
    /// optional .meta iteration files remain readable, with transient optimizer state reset.
    /// </remarks>
    public virtual void Load(string filePath)
    {
        byte[]? payload = null;
        int iteration = 0;
        using (var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read))
        using (var reader = new BinaryReader(stream))
        {
            if (stream.Length >= sizeof(int) && reader.ReadInt32() == LearnerCheckpointMagic)
            {
                if (stream.Length - stream.Position < 3 * sizeof(int))
                    throw new InvalidDataException("Truncated meta-learner checkpoint header.");
                int version = reader.ReadInt32();
                if (version != LearnerCheckpointVersion)
                    throw new InvalidDataException($"Unsupported meta-learner checkpoint version {version}.");
                iteration = reader.ReadInt32();
                int length = reader.ReadInt32();
                if (length < 0 || length != stream.Length - stream.Position)
                    throw new InvalidDataException("Invalid meta-learner checkpoint payload length.");
                payload = reader.ReadBytes(length);
            }
        }
        if (payload is null)
        {
            LoadLegacyCheckpoint(filePath);
            return;
        }
        ResetOptimizerState();
        Deserialize(payload);
        _currentIteration = iteration;
    }

    private void LoadLegacyCheckpoint(string filePath)
    {
        if (MetaModel is not IModelSerializer serializer)
            throw new NotSupportedException("The meta-model does not support serialization.");
        serializer.LoadModel(filePath);

        // A legacy file carries no iteration of its own: start from zero unless a valid sidecar supplies one.
        _currentIteration = 0;
        var metaPath = filePath + ".meta";
        if (File.Exists(metaPath))
        {
            try
            {
                if (int.TryParse(File.ReadAllText(metaPath), out int iteration))
                    _currentIteration = iteration;
            }
            catch (IOException ex)
            {
                // Legacy iteration metadata is optional; encoder restoration has already succeeded.
                System.Diagnostics.Trace.TraceWarning(
                    $"Meta-learner legacy checkpoint: the iteration sidecar could not be read; starting from 0. {ex}");
            }
            catch (UnauthorizedAccessException ex)
            {
                // Preserve legacy loading when only the optional sidecar is inaccessible.
                System.Diagnostics.Trace.TraceWarning(
                    $"Meta-learner legacy checkpoint: the iteration sidecar is not accessible; starting from 0. {ex}");
            }
        }
        ResetOptimizerState();
    }

    /// <inheritdoc/>
    public virtual void Reset()
    {
        _currentIteration = 0;
        RandomGenerator = AiDotNet.Helpers.FitSeed.Start(_options.RandomSeed, out int usedSeed);
        UsedSeed = usedSeed;

        // A reset learner starts clean: momentum or moment estimates carried over from earlier training would
        // otherwise shape its first updates.
        ResetOptimizerState();
    }

    #endregion

    #region Gradient Utilities

    /// <summary>
    /// Computes gradients of the loss with respect to model parameters using the model's
    /// built-in gradient computation via <see cref="IGradientComputable{T, TInput, TOutput}"/>.
    /// </summary>
    /// <param name="model">The model to compute gradients for.</param>
    /// <param name="input">Input data.</param>
    /// <param name="expectedOutput">Expected output.</param>
    /// <returns>Gradient vector with respect to all model parameters.</returns>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the model does not implement <see cref="IGradientComputable{T, TInput, TOutput}"/>
    /// and no fallback computation is possible.
    /// </exception>
    /// <remarks>
    /// <para>
    /// This method leverages the model's own gradient computation capabilities, which typically use:
    /// - Automatic differentiation (backpropagation for neural networks)
    /// - GPU acceleration via the Engine system when available
    /// - Optimized JIT-compiled gradient kernels
    /// </para>
    /// <para>
    /// <b>Production Implementation:</b> Models that implement <see cref="IGradientComputable{T, TInput, TOutput}"/>
    /// provide their own efficient gradient computation. This is the preferred path for production use.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Gradients tell us how to adjust each parameter to reduce the loss.
    /// This method asks the model to compute those gradients using its internal backpropagation
    /// mechanism, which is much more accurate and efficient than numerical approximations.
    /// </para>
    /// </remarks>
    protected virtual Vector<T> ComputeGradients(
        IFullModel<T, TInput, TOutput> model,
        TInput input,
        TOutput expectedOutput)
        => ComputeGradients(model, input, expectedOutput, lossOverride: null);

    /// <summary>
    /// Computes gradients against a loss function OTHER than the configured one.
    /// </summary>
    /// <param name="model">The model to differentiate.</param>
    /// <param name="input">Input data.</param>
    /// <param name="expectedOutput">Expected output.</param>
    /// <param name="lossOverride">
    /// The loss to differentiate; <c>null</c> uses <see cref="LossFunction"/>, making this identical to
    /// the three-argument overload.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>Why an algorithm would want a different loss than the one it was configured with.</b> Some
    /// meta-learners train a network that is not the thing the loss is defined on. MbPA's embedding
    /// network emits a KEY, not a prediction: the prediction comes from a separate output head that the
    /// algorithm owns and adapts by hand. Differentiating the configured loss against the embedding
    /// network's raw output therefore compares a key with a label and trains the embedding to BE the
    /// label -- which trains the wrong function and leaves the head out of the meta-objective entirely.
    /// </para>
    /// <para>
    /// Passing a loss that closes over the head restores the composition: the loss the embedding network
    /// differentiates is the real, head-composed one, and the chain rule through the head is expressed
    /// once, in the loss, instead of being approximated or skipped.
    /// </para>
    /// <para>
    /// The override reaches BOTH paths on purpose. Handing it only to
    /// <see cref="IGradientComputable{T, TInput, TOutput}"/> would leave models that fall back to the
    /// finite-difference estimator silently differentiating the configured loss instead -- the same
    /// wrong objective, now reachable only by choosing a different model class, which is the hardest
    /// kind of discrepancy to find.
    /// </para>
    /// </remarks>
    protected virtual Vector<T> ComputeGradients(
        IFullModel<T, TInput, TOutput> model,
        TInput input,
        TOutput expectedOutput,
        ILossFunction<T>? lossOverride)
    {
        BuildCancellation.ThrowIfRequested();

        var effectiveLoss = lossOverride ?? LossFunction;
        var alignedExpected = AlignTargetsForLoss(model, input, expectedOutput, effectiveLoss);

        // PRODUCTION PATH: Use model's built-in gradient computation (IGradientComputable)
        // This is the preferred method as it uses proper backpropagation with GPU acceleration
        if (model is IGradientComputable<T, TInput, TOutput> gradientModel)
        {
            return gradientModel.ComputeGradients(input, alignedExpected, effectiveLoss);
        }

        // FALLBACK PATH: Manual gradient computation using loss function derivative
        // This should only be used for simple models that don't implement IGradientComputable
        // WARNING: This is less efficient and may not work correctly for all model architectures
        return ComputeGradientsFallback(model, input, alignedExpected, lossOverride);
    }

    /// <summary>The entropies of the meta-model's predictions for a number of examples.</summary>
    /// <remarks>
    /// Whether the outputs are already probabilities is read from the meta-model's output head, not from the
    /// configured training loss: a softmax network trained with mean squared error still outputs probabilities, and
    /// applying softmax to them again would make TIM and OpenMAML optimize a different distribution.
    /// </remarks>
    private protected Algorithms.WeightedEntropyLoss<T> PredictionEntropy(int rows, double conditionalWeight, double marginalWeight)
        => new(rows, ClassificationLossForOutputs(MetaModel) is CategoricalCrossEntropyLoss<T> or BinaryCrossEntropyLoss<T>,
            conditionalWeight, marginalWeight);

    /// <summary>
    /// The gradient, at the meta-model's current parameters, of the transductive objective of TIM (Boudiaf et al. 2020,
    /// eq. 3): <c>0.1 * CE(support) - H(Y) + 0.1 * H(Y|X)</c> over the queries. The query labels are not read.
    /// </summary>
    /// <remarks>Both weights are 0.1 in all experiments of the paper (section 3).</remarks>
    private protected Vector<T> TransductiveGradient(IMetaLearningTask<T, TInput, TOutput> task)
    {
        const double SupportWeight = 0.1, ConditionalWeight = 0.1;
        int rows = Algorithms.ClassifierOutputs<T>.RowCount(task.QueryInput);
        var blank = Algorithms.ClassifierOutputs<T>.ToOutput<TOutput>(new Tensor<T>(new[] { rows, 1 }));
        var information = ComputeGradients(MetaModel, task.QueryInput, blank, PredictionEntropy(rows, ConditionalWeight, -1.0));
        var support = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
        return Engine.Add(information, Engine.Multiply(support, NumOps.FromDouble(SupportWeight)));
    }

    /// <summary>
    /// Fallback gradient computation for models that don't implement <see cref="IGradientComputable{T, TInput, TOutput}"/>.
    /// Uses numerical differentiation or loss derivative propagation.
    /// </summary>
    /// <param name="model">The model to compute gradients for.</param>
    /// <param name="input">Input data.</param>
    /// <param name="expectedOutput">Expected output.</param>
    /// <returns>Gradient vector (may be less accurate than model's native gradient computation).</returns>
    /// <remarks>
    /// <para>
    /// This fallback method uses finite differences to approximate gradients when the model
    /// doesn't support automatic differentiation. This is computationally expensive O(n) where
    /// n is the number of parameters, compared to O(1) backpropagation.
    /// </para>
    /// <para>
    /// <b>WARNING:</b> For production use, ensure your model implements
    /// <see cref="IGradientComputable{T, TInput, TOutput}"/> for efficient and accurate gradients.
    /// </para>
    /// </remarks>
    private protected Vector<T> ComputeGradientsFallback(
        IFullModel<T, TInput, TOutput> model,
        TInput input,
        TOutput expectedOutput,
        ILossFunction<T>? lossOverride)
    {
        var lossFunction = lossOverride ?? LossFunction;

        // Emit a warning once about the expensive fallback being used
        if (!_gradientFallbackWarningEmitted)
        {
            _gradientFallbackWarningEmitted = true;
            System.Diagnostics.Debug.WriteLine(
                $"[MetaLearning Warning] Model {model.GetType().Name} does not implement IGradientComputable<T, TInput, TOutput>. " +
                $"Using expensive O(n) finite difference gradient approximation. " +
                $"For production use, implement IGradientComputable for efficient backpropagation.");
        }

        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        var gradients = new Vector<T>(parameters.Length);

        // Compute baseline loss, on the batch's rows (TryScoreOutputs) rather than one flattened vector
        var expectedVector = ConvertToVector(expectedOutput);

        if (!TryScoreOutputs(lossFunction, model.Predict(input), expectedOutput, expectedVector, out T baseLoss))
        {
            throw new InvalidOperationException(
                $"Cannot compute gradients: unable to convert predictions or expected output to Vector<T>. " +
                $"Prediction type: {typeof(TOutput).Name}. Ensure the model implements IGradientComputable<T, TInput, TOutput> " +
                $"for proper gradient computation.");
        }

        // SPSA gradient approximation: estimates ALL N gradients with just 2 forward passes
        // per sample (vs N forward passes for per-parameter finite differences).
        // Reference: Spall, J.C., IEEE TAC, 1992.
        T epsilon = NumOps.FromDouble(1e-3);
        T twoEpsilon = NumOps.Multiply(epsilon, NumOps.FromDouble(2.0));
        T plusOne = NumOps.One;
        T minusOne = NumOps.Negate(NumOps.One);
        var delta = new Vector<T>(parameters.Length);
        int numSamples = 3;

        // The probes install perturbed parameters; a Predict or loss that throws must not leave them installed.
        try
        {
            for (int s = 0; s < numSamples; s++)
            {
                FillRademacher(delta, plusOne, minusOne);

                var eDelta = Engine.Multiply(delta, epsilon);
                InterfaceGuard.Parameterizable(model).SetParameters(Engine.Add(parameters, eDelta));
                T lossPlus = TryScoreOutputs(lossFunction, model.Predict(input), expectedOutput, expectedVector, out var plus)
                    ? plus
                    : baseLoss;

                InterfaceGuard.Parameterizable(model).SetParameters(Engine.Subtract(parameters, eDelta));
                T lossMinus = TryScoreOutputs(lossFunction, model.Predict(input), expectedOutput, expectedVector, out var minus)
                    ? minus
                    : baseLoss;

                T lossDiff = NumOps.Subtract(lossPlus, lossMinus);
                var scaledDelta = Engine.Multiply(delta, twoEpsilon);
                gradients = Engine.Add(gradients, Engine.Divide(
                    Engine.Fill(parameters.Length, lossDiff), scaledDelta));
            }
        }
        finally
        {
            InterfaceGuard.Parameterizable(model).SetParameters(parameters);
        }

        return Engine.Multiply(gradients, NumOps.FromDouble(1.0 / numSamples));
    }

    private void FillRademacher(Vector<T> target, T plusOne, T minusOne)
    {
        var span = target.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = RandomGenerator.NextDouble() < 0.5 ? minusOne : plusOne;
    }

    /// <summary>
    /// Computes second-order gradients for full MAML by backpropagating through the adaptation process.
    /// </summary>
    /// <param name="model">The model to compute second-order gradients for.</param>
    /// <param name="adaptationSteps">Sequence of (input, target) pairs used during inner loop adaptation.</param>
    /// <param name="queryInput">Query input for meta-gradient computation.</param>
    /// <param name="queryTarget">Query target for meta-gradient computation.</param>
    /// <param name="innerLearningRate">Learning rate used during inner loop adaptation.</param>
    /// <returns>Meta-gradients that account for how changing initial parameters affects learning trajectory.</returns>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the model doesn't implement <see cref="ISecondOrderGradientComputable{T, TInput, TOutput}"/>
    /// and second-order gradients are required.
    /// </exception>
    /// <remarks>
    /// <para>
    /// Second-order gradients are required for full MAML (Model-Agnostic Meta-Learning).
    /// They capture how changes to initial parameters affect the entire adaptation trajectory,
    /// not just the final adapted parameters.
    /// </para>
    /// <para>
    /// <b>Computational Cost:</b> O(K * P^2) where K is adaptation steps and P is parameter count.
    /// For large models, consider using first-order MAML (FOMAML) approximation instead.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Normal gradients ask "how should I change parameters to improve?"
    /// Second-order gradients ask "how should I change my starting point so that learning
    /// itself becomes more effective?"
    /// </para>
    /// </remarks>
    protected virtual Vector<T> ComputeSecondOrderGradients(
        IFullModel<T, TInput, TOutput> model,
        List<(TInput input, TOutput target)> adaptationSteps,
        TInput queryInput,
        TOutput queryTarget,
        T innerLearningRate)
    {
        // Use model's built-in second-order gradient computation if available
        if (model is ISecondOrderGradientComputable<T, TInput, TOutput> secondOrderModel)
        {
            return secondOrderModel.ComputeSecondOrderGradients(
                adaptationSteps,
                queryInput,
                queryTarget,
                LossFunction,
                innerLearningRate);
        }

        // Exact second-order MAML for any model that exposes first-order gradients. Unroll the plain SGD
        // inner loop theta_{k+1} = theta_k - alpha * grad L_k(theta_k), take the query gradient at the adapted
        // parameters, then backpropagate it through every inner step: v <- (I - alpha * H_k(theta_k)) v.
        // The Hessian-vector products come from central differences of the model's own gradients, so the
        // Hessian term is kept (FOMAML drops it) without ever forming the P x P Hessian.
        var parameterizable = InterfaceGuard.Parameterizable(model);
        double alpha = NumOps.ToDouble(innerLearningRate);
        var trajectory = new List<Vector<T>>(adaptationSteps.Count);
        // Each inner step's random progress (dropout masks): the Hessian-vector products below must differentiate the
        // loss that step actually evaluated, so both of their gradient evaluations replay the step's draws.
        var randomProgress = new List<Action?>(adaptationSteps.Count);
        var network = model as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>;
        var parameters = parameterizable.GetParameters();
        foreach (var (input, target) in adaptationSteps)
        {
            trajectory.Add(parameters);
            randomProgress.Add(network?.CaptureRandomProgress());
            parameterizable.SetParameters(parameters);
            var gradients = ComputeGradients(model, input, target);
            parameters = ApplyGradients(parameters, gradients, alpha);
        }

        parameterizable.SetParameters(parameters);
        var metaGradient = ComputeGradients(model, queryInput, queryTarget);
        var afterQuery = network?.CaptureRandomProgress();

        for (int k = adaptationSteps.Count - 1; k >= 0; k--)
        {
            var (input, target) = adaptationSteps[k];
            var hessianVector = FiniteDifferenceHessianVectorProduct(model, trajectory[k], metaGradient, input, target, randomProgress[k]);
            metaGradient = Engine.Subtract(metaGradient, Engine.Multiply(hessianVector, NumOps.FromDouble(alpha)));
        }

        // Leave the model at its adapted parameters and its random progress where the forward pass left it.
        afterQuery?.Invoke();
        parameterizable.SetParameters(parameters);
        return metaGradient;
    }

    /// <summary>
    /// Hessian-vector product <c>H(theta) v</c> of the loss on (<paramref name="input"/>, <paramref name="target"/>)
    /// by central differences of the model's gradients: <c>(g(theta + eps v) - g(theta - eps v)) / (2 eps)</c>.
    /// Exact up to rounding for losses that are quadratic in the parameters; O(eps^2) otherwise.
    /// </summary>
    private Vector<T> FiniteDifferenceHessianVectorProduct(
        IFullModel<T, TInput, TOutput> model,
        Vector<T> theta,
        Vector<T> v,
        TInput input,
        TOutput target,
        Action? replayRandomDraws = null)
    {
        double thetaNorm = EuclideanNorm(theta);
        double vNorm = EuclideanNorm(v);
        if (vNorm == 0.0 || double.IsNaN(vNorm) || double.IsInfinity(vNorm))
        {
            return Engine.Multiply(v, NumOps.Zero);
        }

        // cbrt(machine epsilon of T) balances truncation and rounding error for a central difference. The parameters
        // are stored as T, so the step must be resolvable in T: with double's epsilon a Half parameter of 1 plus a
        // 1e-5 step rounds back to 1 and the product comes out zero.
        double machineEpsilon = AiDotNet.Extensions.MatrixExtensions.MachineEpsilon<T>();
        double eps = Math.Pow(machineEpsilon, 1.0 / 3.0) * (1.0 + thetaNorm) / vNorm;

        var parameterizable = InterfaceGuard.Parameterizable(model);
        var step = Engine.Multiply(v, NumOps.FromDouble(eps));
        var thetaPlus = Engine.Add(theta, step);
        var thetaMinus = Engine.Subtract(theta, step);
        replayRandomDraws?.Invoke();
        parameterizable.SetParameters(thetaPlus);
        var gradPlus = ComputeGradients(model, input, target);
        replayRandomDraws?.Invoke();
        parameterizable.SetParameters(thetaMinus);
        var gradMinus = ComputeGradients(model, input, target);
        parameterizable.SetParameters(theta);

        // Divide by the step actually taken (theta + step and theta - step as stored in T), in double, so the
        // rounding of the perturbed parameters and of the difference does not bias or overflow the product.
        var taken = Engine.Subtract(thetaPlus, thetaMinus).AsTensor().Cast<double>();
        double takenAlongV = Engine.TensorSum(Engine.TensorMultiply(taken, v.AsTensor().Cast<double>())) / (vNorm * vNorm);
        if (!(takenAlongV > 0) || double.IsInfinity(takenAlongV))
        {
            return Engine.Multiply(v, NumOps.Zero);
        }

        var difference = Engine.TensorSubtract(gradPlus.AsTensor().Cast<double>(), gradMinus.AsTensor().Cast<double>());
        return Engine.TensorMultiplyScalar(difference, 1.0 / takenAlongV).Cast<T>().AsVector();
    }

    private static double EuclideanNorm(Vector<T> values)
    {
        if (values.Length == 0)
            return 0.0;
        double sum = 0.0;
        foreach (double x in values.AsTensor().Cast<double>().ToArray())
            sum += x * x;
        return Math.Sqrt(sum);
    }

    /// <summary>
    /// Computes the meta-gradient of <c>Σ_i w_i · L_query(θ_i)</c> with respect to the initialisation θ₀, where
    /// θ_{i+1} = θ_i − α_i · clip(∇L_support(θ_i)) is the inner trajectory, optionally differentiating through the
    /// inner updates (second order).
    /// </summary>
    /// <param name="initParams">The initialisation θ₀.</param>
    /// <param name="task">The task whose support set drives the inner loop and whose query set is scored.</param>
    /// <param name="stepLearningRates">α_i for each inner step; its length is the number of inner steps K.</param>
    /// <param name="queryLossWeights">
    /// w_i for the query loss after inner step i (index i − 1 holds the weight of θ_i), length K. A one-hot weight on
    /// the last step gives the MAML objective; per-step weights give the multi-step loss of Antoniou et al. (2019).
    /// </param>
    /// <param name="secondOrder">
    /// <c>true</c> backpropagates through the inner updates (dθ_{i+1}/dθ_i = I − α_i H_support(θ_i)); <c>false</c>
    /// treats each dθ_{i+1}/dθ_i as the identity (first-order MAML).
    /// </param>
    /// <param name="finalQueryLoss">The query loss at the fully adapted parameters θ_K.</param>
    /// <param name="stepRateGradients">
    /// When supplied (length K), receives d/dα_i of the same objective: −λ_{i+1}·clip(∇L_support(θ_i)), where λ_{i+1}
    /// is the adjoint at θ_{i+1}. In first order the later step Jacobians are the identity, matching a step whose
    /// support gradient is detached but whose learning rate is not (Antoniou et al. 2019, LSLR).
    /// </param>
    /// <returns>The meta-gradient with respect to θ₀.</returns>
    /// <remarks>
    /// <para>
    /// The backward pass is reverse-mode accumulation of the adjoint λ: starting from λ = 0 at step K, each step adds
    /// w_i ∇L_query(θ_i) and, in second order, multiplies by the transposed step Jacobian I − α_i H(θ_i). The
    /// Hessian-vector products are central differences of the model's own analytic gradients, so the result matches
    /// autograd with <c>create_graph=True</c> up to O(ε²) (exactly, up to rounding, for losses quadratic in the
    /// parameters). An actively norm-clipped step θ − α τ g/‖g‖ has the transposed Jacobian
    /// I − α (τ/‖g‖) H (I − ĝĝᵀ), so the adjoint is projected off the raw support gradient before the Hessian product;
    /// unclipped steps use the adjoint unchanged. Each support step's random draws (dropout masks) are replayed for
    /// both Hessian probes, and the forward pass's random progress is restored afterwards.
    /// </para>
    /// <para>
    /// The model is left at <paramref name="initParams"/>. Second order requires plain SGD inner steps; a supplied
    /// <see cref="InnerOptimizer"/> is rejected.
    /// </para>
    /// </remarks>
    private protected Vector<T> ComputeUnrolledMetaGradient(
        Vector<T> initParams,
        IMetaLearningTask<T, TInput, TOutput> task,
        double[] stepLearningRates,
        double[] queryLossWeights,
        bool secondOrder,
        out T finalQueryLoss,
        double[]? stepRateGradients = null)
    {
        Guard.NotNull(initParams);
        Guard.NotNull(task);
        Guard.NotNull(stepLearningRates);
        Guard.NotNull(queryLossWeights);
        int steps = stepLearningRates.Length;
        if (queryLossWeights.Length != steps)
            throw new ArgumentException(
                $"Expected one query-loss weight per inner step ({steps}), got {queryLossWeights.Length}.",
                nameof(queryLossWeights));
        if (stepRateGradients is not null && stepRateGradients.Length != steps)
            throw new ArgumentException(
                $"Expected one step-rate gradient slot per inner step ({steps}), got {stepRateGradients.Length}.",
                nameof(stepRateGradients));
        if (secondOrder && InnerOptimizer is not null)
            throw new InvalidOperationException(
                "Second-order meta-gradients differentiate plain SGD inner steps; leave InnerOptimizer null.");

        var trajectory = new Vector<T>[steps + 1];
        var clipScales = new double[steps];
        // Raw support gradient of each actively clipped step (null when clipping did not change the step).
        var clippedRaw = new Vector<T>?[steps];
        var stepGradients = new Vector<T>[steps];
        // Each support step's random progress (dropout masks): the Hessian probes must differentiate the loss that
        // step actually evaluated, so both of their gradient evaluations replay the step's draws.
        var randomProgress = new Action?[steps];
        var network = MetaModel as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>;
        trajectory[0] = initParams;
        try
        {
            for (int k = 0; k < steps; k++)
            {
                ParamModel.SetParameters(trajectory[k]);
                randomProgress[k] = network?.CaptureRandomProgress();
                var raw = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
                var clipped = ClipGradients(raw);
                clipScales[k] = ClipScale(raw, clipped);
                clippedRaw[k] = ReferenceEquals(raw, clipped) ? null : raw;
                stepGradients[k] = clipped;
                trajectory[k + 1] = ApplyInnerGradients(trajectory[k], clipped, stepLearningRates[k], k == 0);
            }

            ParamModel.SetParameters(trajectory[steps]);
            finalQueryLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);

            var queryGradients = new Vector<T>?[steps + 1];
            for (int i = steps; i >= 1; i--)
            {
                if (queryLossWeights[i - 1] != 0.0)
                {
                    ParamModel.SetParameters(trajectory[i]);
                    queryGradients[i] = ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput);
                }
            }

            var afterForward = network?.CaptureRandomProgress();

            var adjoint = new Vector<T>(initParams.Length);
            for (int i = steps; i >= 1; i--)
            {
                if (queryGradients[i] is { } queryGradient)
                    adjoint = Engine.Add(adjoint, ScaleVector(queryGradient, queryLossWeights[i - 1]));

                if (stepRateGradients is not null)
                    stepRateGradients[i - 1] = -Dot(adjoint, stepGradients[i - 1]);

                if (secondOrder)
                {
                    var direction = clippedRaw[i - 1] is { } rawGradient
                        ? ProjectOffDirection(adjoint, rawGradient)
                        : adjoint;
                    var hessianTimesAdjoint = HessianVectorProduct(
                        MetaModel, trajectory[i - 1], direction, task.SupportInput, task.SupportOutput,
                        randomProgress[i - 1]);
                    adjoint = Engine.Subtract(
                        adjoint, ScaleVector(hessianTimesAdjoint, stepLearningRates[i - 1] * clipScales[i - 1]));
                }
            }

            afterForward?.Invoke();
            return adjoint;
        }
        finally
        {
            ParamModel.SetParameters(initParams);
        }
    }

    /// <summary>
    /// Returns <c>v − g (g·v)/(g·g)</c>: <paramref name="vector"/> with its component along <paramref name="direction"/>
    /// removed, or <paramref name="vector"/> itself when <paramref name="direction"/> is zero.
    /// </summary>
    private protected Vector<T> ProjectOffDirection(Vector<T> vector, Vector<T> direction)
    {
        double directionNormSquared = L2NormSquared(direction);
        if (!(directionNormSquared > 0) || double.IsInfinity(directionNormSquared))
            return vector;
        return Engine.Subtract(vector, ScaleVector(direction, Dot(vector, direction) / directionNormSquared));
    }

    /// <summary>The dot product a·b, in double.</summary>
    private double Dot(Vector<T> a, Vector<T> b) => NumOps.ToDouble(Engine.Sum(Engine.Multiply(a, b)));

    /// <summary>
    /// The factor <see cref="ClipGradients"/> scaled <paramref name="raw"/> by to produce <paramref name="clipped"/>.
    /// </summary>
    private protected double ClipScale(Vector<T> raw, Vector<T> clipped)
    {
        if (ReferenceEquals(raw, clipped))
            return 1.0;
        double rawNormSquared = L2NormSquared(raw);
        return rawNormSquared > 0 ? Math.Sqrt(L2NormSquared(clipped) / rawNormSquared) : 1.0;
    }

    /// <summary>
    /// Computes H(θ)·v, the Hessian of the loss on (<paramref name="input"/>, <paramref name="target"/>) at
    /// <paramref name="parameters"/> times <paramref name="direction"/>, as a central difference of the model's
    /// gradients along <paramref name="direction"/>.
    /// </summary>
    /// <param name="model">The model to differentiate; its parameters are restored to <paramref name="parameters"/>.</param>
    /// <param name="parameters">The point θ at which the Hessian is taken.</param>
    /// <param name="direction">The vector v.</param>
    /// <param name="input">The loss's input.</param>
    /// <param name="target">The loss's target.</param>
    /// <param name="replayRandomDraws">
    /// Restores the random progress (dropout masks) of the gradient evaluation being differentiated, invoked before
    /// each probe so both probes see the same draws; <c>null</c> for a deterministic model.
    /// </param>
    /// <returns>H(θ)·v; zero when v is zero.</returns>
    /// <remarks>
    /// (∇L(θ + εv) − ∇L(θ − εv)) / (2ε) has error O(ε²) and is exact for losses quadratic in θ. The step is scaled
    /// to the size of θ and v, with ε ≈ 1e-5 for double and 5e-3 for lower precision.
    /// </remarks>
    private protected Vector<T> HessianVectorProduct(
        IFullModel<T, TInput, TOutput> model,
        Vector<T> parameters,
        Vector<T> direction,
        TInput input,
        TOutput target,
        Action? replayRandomDraws = null)
    {
        double directionNorm = Math.Sqrt(L2NormSquared(direction));
        if (!(directionNorm > 0) || double.IsInfinity(directionNorm))
            return new Vector<T>(direction.Length);

        double relative = typeof(T) == typeof(double) ? 1e-5 : 5e-3;
        double epsilon = relative * (1.0 + Math.Sqrt(L2NormSquared(parameters))) / directionNorm;
        var offset = ScaleVector(direction, epsilon);
        var parameterizable = InterfaceGuard.Parameterizable(model);

        Vector<T> gradientPlus;
        Vector<T> gradientMinus;
        try
        {
            replayRandomDraws?.Invoke();
            parameterizable.SetParameters(Engine.Add(parameters, offset));
            gradientPlus = ComputeGradients(model, input, target);
            replayRandomDraws?.Invoke();
            parameterizable.SetParameters(Engine.Subtract(parameters, offset));
            gradientMinus = ComputeGradients(model, input, target);
        }
        finally
        {
            parameterizable.SetParameters(parameters);
        }

        return ScaleVector(Engine.Subtract(gradientPlus, gradientMinus), 1.0 / (2.0 * epsilon));
    }

    /// <summary>
    /// Applies gradients to update model parameters using simple SGD.
    /// </summary>
    /// <param name="parameters">Current parameters.</param>
    /// <param name="gradients">Gradients to apply.</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <returns>Updated parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method performs vanilla SGD: θ = θ - lr * gradients.
    /// It does NOT use the stored <see cref="MetaOptimizer"/> or <see cref="InnerOptimizer"/>; algorithm
    /// updates go through <see cref="ApplyInnerGradients(Vector{T}, Vector{T}, double)"/> and
    /// <see cref="ApplyOuterGradients(Vector{T}, Vector{T}, double)"/>, which use them when supplied.
    /// </para>
    /// </remarks>
    protected virtual Vector<T> ApplyGradients(
        Vector<T> parameters,
        Vector<T> gradients,
        double learningRate)
    {
        // Use IEngine for GPU/CPU-accelerated vectorized operations
        // Vanilla SGD: θ = θ - lr * gradients
        var lr = NumOps.FromDouble(learningRate);
        var scaledGradients = Engine.Multiply(gradients, lr);
        return Engine.Subtract(parameters, scaledGradients);
    }

    /// <summary>
    /// Rejects a supplied <see cref="InnerOptimizer"/> when the configuration's meta-gradient differentiates
    /// through, or meta-learns, plain SGD inner steps, since another optimizer's steps would make it wrong.
    /// </summary>
    /// <param name="required">Whether the active configuration assumes plain SGD inner steps.</param>
    /// <param name="configuration">The configuration that assumes it, as completes "{algorithm} uses ...".</param>
    /// <exception cref="ArgumentException">Thrown when <paramref name="required"/> and an inner optimizer was supplied.</exception>
    protected void RequirePlainSgdInnerSteps(bool required, string configuration)
    {
        if (required && InnerOptimizer is not null)
            throw new ArgumentException(
                $"{GetType().Name} uses {configuration}, which assumes plain SGD inner steps; leave InnerOptimizer null.",
                "options");
    }

    /// <summary>
    /// Takes one inner-loop (task adaptation) step: through <see cref="InnerOptimizer"/> when one was supplied,
    /// otherwise plain SGD at <paramref name="innerLearningRate"/>.
    /// </summary>
    /// <param name="parameters">The parameters being adapted.</param>
    /// <param name="gradients">The support-set gradients at <paramref name="parameters"/>.</param>
    /// <param name="innerLearningRate">The SGD step size, used only when no inner optimizer was supplied.</param>
    /// <returns>The adapted parameters.</returns>
    /// <remarks>
    /// <para>A supplied optimizer steps at its own learning rate, so <paramref name="innerLearningRate"/> does not
    /// apply to it. Its state (momentum, Adam moments) belongs to one adaptation: it is reset whenever
    /// <paramref name="parameters"/> is not the vector the previous inner step returned, which is exactly when a
    /// new adaptation starts from the meta-parameters.</para>
    /// </remarks>
    protected Vector<T> ApplyInnerGradients(Vector<T> parameters, Vector<T> gradients, double innerLearningRate)
    {
        var optimizer = InnerOptimizer;
        if (optimizer is null)
            return ApplyGradients(parameters, gradients, innerLearningRate);

        if (_lastInnerStep is null || _lastInnerStep.Length != 1 || !ReferenceEquals(_lastInnerStep[0], parameters))
            optimizer.Reset();

        var updated = JoinedParameterStep<T>.Run(optimizer, parameters, gradients);
        _lastInnerStep = new[] { updated };
        return updated;
    }

    /// <summary>
    /// Takes one inner-loop step whose place in the adaptation the caller states, for loops that step a slice or a
    /// copy rather than the vector the previous step returned.
    /// </summary>
    /// <param name="parameters">The parameters being adapted.</param>
    /// <param name="gradients">The gradients at <paramref name="parameters"/>.</param>
    /// <param name="innerLearningRate">The SGD step size, used only when no inner optimizer was supplied.</param>
    /// <param name="firstStep">Whether this step starts a new adaptation, which resets the inner optimizer.</param>
    /// <returns>The adapted parameters.</returns>
    protected Vector<T> ApplyInnerGradients(Vector<T> parameters, Vector<T> gradients, double innerLearningRate, bool firstStep)
    {
        var optimizer = InnerOptimizer;
        if (optimizer is null)
            return ApplyGradients(parameters, gradients, innerLearningRate);

        if (firstStep)
            optimizer.Reset();

        var updated = JoinedParameterStep<T>.Run(optimizer, parameters, gradients);
        _lastInnerStep = new[] { updated };
        return updated;
    }

    /// <summary>
    /// Takes one inner-loop step on a coefficient array in place, for algorithms that adapt a small set of
    /// coefficients (prompt, LoRA or gating weights) rather than a parameter vector.
    /// </summary>
    /// <param name="parameters">The coefficients being adapted; updated in place.</param>
    /// <param name="gradients">The gradients at <paramref name="parameters"/>.</param>
    /// <param name="innerLearningRate">The SGD step size, used only when no inner optimizer was supplied.</param>
    /// <param name="firstStep">Whether this step starts a new adaptation, which resets the inner optimizer.</param>
    protected void ApplyInnerGradientsInPlace(double[] parameters, double[] gradients, double innerLearningRate, bool firstStep)
    {
        if (InnerOptimizer is null)
        {
            for (int i = 0; i < parameters.Length; i++)
                parameters[i] -= innerLearningRate * gradients[i];
            return;
        }

        if (parameters.Length == 0)
            return;

        double[] gradSlice = gradients;
        if (gradients.Length > parameters.Length)
        {
            gradSlice = new double[parameters.Length];
            Array.Copy(gradients, 0, gradSlice, 0, parameters.Length);
        }

        var current = new Tensor<double>(parameters, new[] { parameters.Length }).Cast<T>().ToVector();
        var gradient = new Tensor<double>(gradSlice, new[] { parameters.Length }).Cast<T>().ToVector();

        var updated = ApplyInnerGradients(current, gradient, innerLearningRate, firstStep);
        Tensor<T>.FromVector(updated).Cast<double>().AsSpan().CopyTo(parameters);
    }

    /// <summary>
    /// Takes one inner-loop step over several parameter groups at once, as one optimizer step over their
    /// concatenation, so a stateful <see cref="InnerOptimizer"/> keeps one consistent state for all of them.
    /// </summary>
    /// <param name="innerLearningRate">The SGD step size, used only when no inner optimizer was supplied.</param>
    /// <param name="groups">Each group's parameters and gradients, in a fixed order; an empty group is allowed.</param>
    /// <returns>The adapted parameters of each group, in the order given.</returns>
    /// <remarks>
    /// The optimizer is reset when any group is not the vector the previous grouped inner step returned for it.
    /// </remarks>
    protected Vector<T>[] ApplyInnerGradients(double innerLearningRate, params (Vector<T> Parameters, Vector<T> Gradients)[] groups)
    {
        var optimizer = InnerOptimizer;
        if (optimizer is null)
            return ApplyGradientsToGroups(innerLearningRate, groups);

        var last = _lastInnerStep;
        bool continuing = last is not null && last.Length == groups.Length;
        for (int g = 0; continuing && last is not null && g < groups.Length; g++)
            continuing = ReferenceEquals(last[g], groups[g].Parameters);
        if (!continuing)
            optimizer.Reset();

        var updated = StepGroups(optimizer, groups);
        _lastInnerStep = updated;
        return updated;
    }

    /// <summary>
    /// Takes one outer-loop (meta-parameter) step: through <see cref="MetaOptimizer"/> when one was supplied,
    /// otherwise plain SGD at <paramref name="outerLearningRate"/>.
    /// </summary>
    /// <param name="parameters">The meta-parameters.</param>
    /// <param name="gradients">The meta-gradient at <paramref name="parameters"/>.</param>
    /// <param name="outerLearningRate">The SGD step size, used only when no meta-optimizer was supplied.</param>
    /// <returns>The updated meta-parameters.</returns>
    /// <remarks>
    /// A supplied optimizer steps at its own learning rate and keeps its state across meta-iterations (MAML,
    /// Finn et al. 2017, meta-trains with Adam this way). An algorithm whose meta-update covers several
    /// parameter vectors must use the grouped overload, so they share one optimizer state.
    /// </remarks>
    protected Vector<T> ApplyOuterGradients(Vector<T> parameters, Vector<T> gradients, double outerLearningRate)
    {
        var optimizer = MetaOptimizer;
        return optimizer is null
            ? ApplyGradients(parameters, gradients, outerLearningRate)
            : JoinedParameterStep<T>.Run(optimizer, parameters, gradients);
    }

    /// <summary>
    /// Takes one outer-loop step over several parameter groups at once, as one <see cref="MetaOptimizer"/> step
    /// over their concatenation (or plain SGD per group when no meta-optimizer was supplied).
    /// </summary>
    /// <param name="outerLearningRate">The SGD step size, used only when no meta-optimizer was supplied.</param>
    /// <param name="groups">Each group's parameters and gradients, in a fixed order; an empty group is allowed.</param>
    /// <returns>The updated parameters of each group, in the order given.</returns>
    protected Vector<T>[] ApplyOuterGradients(double outerLearningRate, params (Vector<T> Parameters, Vector<T> Gradients)[] groups)
    {
        var optimizer = MetaOptimizer;
        return optimizer is null
            ? ApplyGradientsToGroups(outerLearningRate, groups)
            : StepGroups(optimizer, groups);
    }

    private Vector<T>[] ApplyGradientsToGroups(double learningRate, (Vector<T> Parameters, Vector<T> Gradients)[] groups)
    {
        var updated = new Vector<T>[groups.Length];
        for (int g = 0; g < groups.Length; g++)
            updated[g] = groups[g].Parameters.Length == 0
                ? groups[g].Parameters
                : ApplyGradients(groups[g].Parameters, groups[g].Gradients, learningRate);
        return updated;
    }

    private static Vector<T>[] StepGroups(
        IGradientBasedOptimizer<T, TInput, TOutput> optimizer,
        (Vector<T> Parameters, Vector<T> Gradients)[] groups)
    {
        var parameterParts = new Vector<T>[groups.Length];
        var gradientParts = new Vector<T>[groups.Length];
        for (int g = 0; g < groups.Length; g++)
        {
            var (parameters, gradients) = groups[g];
            // An empty group (a disabled component) contributes nothing, whatever its gradient holds.
            if (parameters.Length > 0 && parameters.Length != gradients.Length)
                throw new ArgumentException("Each group's gradient must have its parameters' length.", nameof(groups));
            parameterParts[g] = parameters;
            gradientParts[g] = parameters.Length == 0 ? new Vector<T>(0) : gradients;
        }

        var allParameters = Vector<T>.Concatenate(parameterParts);
        var allGradients = Vector<T>.Concatenate(gradientParts);

        var stepped = JoinedParameterStep<T>.Run(optimizer, allParameters, allGradients);
        var updated = new Vector<T>[groups.Length];
        int offset = 0;
        for (int g = 0; g < groups.Length; g++)
        {
            int length = groups[g].Parameters.Length;
            updated[g] = length == 0 ? new Vector<T>(0) : stepped.GetSubVector(offset, length);
            offset += length;
        }

        return updated;
    }

    /// <summary>
    /// Clears both optimizers' state, for when it no longer describes the meta-model's parameters.
    /// </summary>
    private void ResetOptimizerState()
    {
        MetaOptimizer?.Reset();
        InnerOptimizer?.Reset();
        _lastInnerStep = null;
    }

    /// <summary>
    /// Applies gradients with per-layer learning rates using <see cref="ILayeredModel{T}"/> metadata.
    /// </summary>
    /// <remarks>
    /// <para>Per-layer learning rates are a key meta-learning technique where different parts of the
    /// network adapt at different speeds. For example, early (feature extraction) layers might use
    /// smaller learning rates to preserve general features, while later (task-specific) layers
    /// use larger rates for faster adaptation.</para>
    ///
    /// <para><b>For Beginners:</b> When fine-tuning a neural network for a new task, you often
    /// want to make small adjustments to early layers (which detect basic patterns) and larger
    /// adjustments to later layers (which detect task-specific patterns). This method enables
    /// that by using the layer structure to apply different learning rates to different layers.</para>
    /// </remarks>
    /// <param name="model">The model to update (must implement ILayeredModel).</param>
    /// <param name="gradients">The full gradient vector.</param>
    /// <param name="perLayerLearningRates">Learning rates for each layer, indexed by layer index.
    /// If null or missing an index, uses <paramref name="defaultLearningRate"/>.</param>
    /// <param name="defaultLearningRate">Default learning rate for layers not in the map.</param>
    /// <returns>Updated parameter vector.</returns>
    protected virtual Vector<T> ApplyPerLayerGradients(
        IFullModel<T, TInput, TOutput> model,
        Vector<T> gradients,
        Dictionary<int, double>? perLayerLearningRates,
        double defaultLearningRate)
    {
        if (model is not ILayeredModel<T> layeredModel || perLayerLearningRates == null)
        {
            return ApplyGradients(InterfaceGuard.Parameterizable(model).GetParameters(), gradients, defaultLearningRate);
        }

        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        if (gradients.Length != parameters.Length)
        {
            throw new InvalidOperationException(
                $"Gradient length ({gradients.Length}) does not match parameter length ({parameters.Length}).");
        }

        var allLayerInfo = layeredModel.GetAllLayerInfo();
        var updated = parameters.Clone();

        foreach (var info in allLayerInfo.Where(l => l.ParameterCount > 0 && l.IsTrainable))
        {
            // Validate that the layer's parameter range is within bounds
            if (info.ParameterOffset < 0 ||
                info.ParameterOffset + info.ParameterCount > parameters.Length ||
                info.ParameterOffset + info.ParameterCount > gradients.Length)
            {
                System.Diagnostics.Debug.WriteLine(
                    $"[MetaLearnerBase] Skipping layer '{info.Name}' (index {info.Index}): " +
                    $"ParameterOffset={info.ParameterOffset}, ParameterCount={info.ParameterCount} " +
                    $"is out of bounds (parameters.Length={parameters.Length}, gradients.Length={gradients.Length}). " +
                    "LayerInfo metadata may be stale or misconfigured.");
                continue;
            }

            double lr = perLayerLearningRates.TryGetValue(info.Index, out double layerLr)
                ? layerLr
                : defaultLearningRate;

            // Offsets were bounds-checked against the int-sized vectors above.
            int offset = checked((int)info.ParameterOffset);
            int count = checked((int)info.ParameterCount);
            var layerStep = Engine.Subtract(
                parameters.GetSubVector(offset, count),
                ScaleVector(gradients.GetSubVector(offset, count), lr));
            layerStep.AsSpan().CopyTo(updated.AsWritableSpan().Slice(offset, count));
        }

        return updated;
    }

    /// <summary>
    /// Clips gradients to prevent exploding gradients.
    /// </summary>
    /// <param name="gradients">Gradients to clip.</param>
    /// <param name="threshold">Maximum gradient norm. If null, uses options value.</param>
    /// <returns>Clipped gradients.</returns>
    protected virtual Vector<T> ClipGradients(Vector<T> gradients, double? threshold = null)
    {
        var clipThreshold = threshold ?? _options.GradientClipThreshold;

        if (!clipThreshold.HasValue || clipThreshold.Value <= 0)
        {
            return gradients;
        }

        // Compute L2 norm using IEngine for vectorized element-wise multiplication
        // gradients² = gradients * gradients (element-wise)
        var squaredGradients = Engine.Multiply(gradients, gradients);

        // Sum all squared elements to get ||gradients||²
        T sumSquared = Engine.Sum(squaredGradients);

        double norm = Math.Sqrt(NumOps.ToDouble(sumSquared));

        if (norm <= clipThreshold.Value)
        {
            return gradients;
        }

        // Scale gradients using IEngine for vectorized multiplication
        // clipped = gradients * (threshold / norm)
        var scale = NumOps.FromDouble(clipThreshold.Value / norm);
        return Engine.Multiply(gradients, scale);
    }

    /// <summary>
    /// Updates auxiliary parameters using multi-sample SPSA (Simultaneous Perturbation Stochastic
    /// Approximation) with a caller-provided loss function. The loss delegate must use the
    /// auxiliary parameters (which are perturbed in-place via the <paramref name="auxParams"/> ref)
    /// so that the finite-difference gradient estimate reflects their actual effect on the loss.
    /// </summary>
    /// <param name="taskBatch">The current task batch for loss evaluation.</param>
    /// <param name="auxParams">The auxiliary parameters to update (modified in place).</param>
    /// <param name="learningRate">Learning rate for the update step.</param>
    /// <param name="computeLoss">
    /// Delegate that computes the average loss over the task batch using the current state of
    /// <paramref name="auxParams"/>. The delegate is called with params already perturbed,
    /// so it should read the auxiliary param field directly (which is the same ref).
    /// </param>
    /// <param name="numSamples">Number of perturbation directions to average (default 3).</param>
    /// <param name="epsilon">Perturbation magnitude for finite differences (default 1e-5).</param>
    /// <remarks>
    /// <para>
    /// SPSA (Spall, 1992) estimates gradients using one-sided finite differences: one base
    /// evaluation plus one perturbed evaluation per sample direction (numSamples + 1 total).
    /// Multi-sample averaging reduces variance of the gradient estimate.
    /// </para>
    /// <para><b>For Beginners:</b> When we can't compute exact gradients for auxiliary parameters
    /// (because they're not part of the main neural network), we estimate them by:
    /// 1. Randomly perturbing all parameters simultaneously
    /// 2. Measuring how the loss changes via a delegate that actually USES the perturbed params
    /// 3. Inferring the gradient direction from the change
    /// Doing this multiple times and averaging gives a more reliable gradient estimate.
    /// </para>
    /// </remarks>
    protected void UpdateAuxiliaryParamsSPSA(
        TaskBatch<T, TInput, TOutput> taskBatch,
        ref Vector<T> auxParams,
        double learningRate,
        Func<TaskBatch<T, TInput, TOutput>, double> computeLoss,
        int numSamples = 3,
        double epsilon = 1e-5)
    {
        if (auxParams.Length == 0 || taskBatch.Tasks.Length == 0)
            return;

        // Guard hyperparameters to prevent divide-by-zero
        numSamples = Math.Max(numSamples, 1);
        epsilon = Math.Max(epsilon, 1e-10);

        // Compute base loss once (shared across all samples)
        // The delegate reads the current (unperturbed) aux params
        double baseLoss = computeLoss(taskBatch);
        if (double.IsNaN(baseLoss) || double.IsInfinity(baseLoss))
            return;

        double clipBound = Options.GradientClipThreshold.HasValue && Options.GradientClipThreshold.Value > 0
            ? Options.GradientClipThreshold.Value
            : 10.0;

        // Accumulate gradient estimates across multiple perturbation directions
        var gradientAccum = new double[auxParams.Length];
        var originalParams = auxParams.Clone();
        T epsilonT = NumOps.FromDouble(epsilon);
        int validSamples = 0;

        for (int s = 0; s < numSamples; s++)
        {
            // Generate random Rademacher direction (+1/-1 per component)
            var direction = new double[auxParams.Length];
            for (int i = 0; i < auxParams.Length; i++)
                direction[i] = RandomGenerator.NextDouble() > 0.5 ? 1.0 : -1.0;

            // Perturb parameters: auxParams = originalParams + epsilon * direction
            var dirVec = new Tensor<double>(direction, new[] { auxParams.Length }).Cast<T>().ToVector();
            Engine.Add(originalParams, Engine.Multiply(dirVec, epsilonT)).AsSpan().CopyTo(auxParams.AsWritableSpan());

            // Compute perturbed loss — delegate reads the now-perturbed aux params
            double perturbedLoss = computeLoss(taskBatch);

            // Restore parameters
            originalParams.AsSpan().CopyTo(auxParams.AsWritableSpan());

            if (double.IsNaN(perturbedLoss) || double.IsInfinity(perturbedLoss))
                continue;

            // Accumulate per-component gradient estimate: g_i = (loss+ - loss0) / (epsilon * direction_i)
            double directionalGrad = (perturbedLoss - baseLoss) / epsilon;
            if (double.IsNaN(directionalGrad) || double.IsInfinity(directionalGrad))
                continue;

            // Bound finite-difference noise when computeLoss is stochastic (e.g., diffusion or posterior sampling)
            if (directionalGrad > clipBound) directionalGrad = clipBound;
            else if (directionalGrad < -clipBound) directionalGrad = -clipBound;

            for (int i = 0; i < auxParams.Length; i++)
                gradientAccum[i] += directionalGrad * direction[i];
            validSamples++;
        }

        if (validSamples == 0)
            return;

        // Average gradient estimates over the valid finite samples only (so dropped non-finite perturbations do not
        // attenuate the effective step size), then enforce the configured L2 gradient norm clip on the averaged vector.
        double invSamples = 1.0 / validSamples;
        double gradNormSq = 0.0;
        for (int i = 0; i < auxParams.Length; i++)
        {
            gradientAccum[i] *= invSamples;
            gradNormSq += gradientAccum[i] * gradientAccum[i];
        }

        double clipScale = 1.0;
        if (Options.GradientClipThreshold.HasValue && Options.GradientClipThreshold.Value > 0.0)
        {
            double gradNorm = Math.Sqrt(gradNormSq);
            if (gradNorm > Options.GradientClipThreshold.Value)
                clipScale = Options.GradientClipThreshold.Value / gradNorm;
        }

        double stepScale = learningRate * clipScale;
        var updateVec = Engine.Multiply(
            new Tensor<double>(gradientAccum, new[] { auxParams.Length }).Cast<T>().ToVector(),
            NumOps.FromDouble(stepScale));
        Engine.Subtract(auxParams, updateVec).AsSpan().CopyTo(auxParams.AsWritableSpan());
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Computes the element-wise average of a list of vectors.
    /// </summary>
    /// <param name="vectors">The vectors to average. If lengths differ, shorter vectors
    /// contribute zeros for the missing trailing dimensions (truncated to first vector's length).</param>
    /// <returns>The element-wise average vector, or an empty vector if the list is empty.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Given multiple gradient vectors (one per task), this computes
    /// the average gradient by summing all vectors element-wise and dividing by the count.
    /// This is used to aggregate gradients across a batch of meta-learning tasks.</para>
    /// </remarks>
    protected Vector<T> AverageVectors(List<Vector<T>> vectors)
    {
        if (vectors.Count == 0) return new Vector<T>(0);
        int expectedLength = vectors[0].Length;
        var result = new Vector<T>(expectedLength);
        if (expectedLength == 0) return result;
        foreach (var v in vectors)
        {
            // A longer vector is truncated to the first vector's length; a shorter one is padded with zeros.
            var aligned = v.Length == expectedLength
                ? v
                : v.Length > expectedLength
                    ? v.GetSubVector(0, expectedLength)
                    : Vector<T>.Concatenate(v, new Vector<T>(expectedLength - v.Length));
            result = Engine.Add(result, aligned);
        }
        return Engine.Multiply(result, NumOps.FromDouble(1.0 / vectors.Count));
    }

    /// <summary>
    /// Creates a TaskBatch from a list of MetaLearningTasks.
    /// </summary>
    protected TaskBatch<T, TInput, TOutput> CreateTaskBatch(
        IReadOnlyList<MetaLearningTask<T, TInput, TOutput>> tasks)
    {
        var taskArray = tasks.Select(t => (IMetaLearningTask<T, TInput, TOutput>)new TaskWrapper<T, TInput, TOutput>(t)).ToArray();
        return new TaskBatch<T, TInput, TOutput>(taskArray);
    }

    /// <summary>
    /// Converts a MetaLearningTask to IMetaLearningTask.
    /// </summary>
    protected IMetaLearningTask<T, TInput, TOutput> ToMetaLearningTask(MetaLearningTask<T, TInput, TOutput> task)
    {
        // Use TaskWrapper for unified task adaptation (consolidates former duplicate wrappers)
        return new TaskWrapper<T, TInput, TOutput>(task);
    }

    /// <summary>
    /// Computes accuracy for classification tasks.
    /// </summary>
    /// <param name="predictions">Model predictions (logits or probabilities per class).</param>
    /// <param name="labels">Ground truth labels (one-hot encoded or class indices).</param>
    /// <returns>Accuracy as a value between 0.0 and 1.0, or 0.0 if computation is not possible.</returns>
    /// <remarks>
    /// <para>
    /// This method computes classification accuracy by comparing predicted class indices
    /// (argmax of predictions) against true class indices (argmax of labels for one-hot,
    /// or direct value for class indices).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Accuracy is simply the fraction of samples where the model's
    /// predicted class matches the true class. For example, 0.85 means 85% correct predictions.
    /// </para>
    /// </remarks>
    protected virtual T ComputeAccuracy(TOutput predictions, TOutput labels)
    {
        // Convert to vectors for comparison
        var predVector = ConvertToVector(predictions);
        var labelVector = ConvertToVector(labels);

        if (predVector == null || labelVector == null)
        {
            return NumOps.Zero;
        }

        // Handle different data layouts:
        // 1. Batch of logits: [batch_size * num_classes] vs [batch_size * num_classes] (one-hot)
        // 2. Single sample: [num_classes] vs [num_classes] (one-hot)
        // 3. Class indices: [batch_size] vs [batch_size]

        // If lengths match and are small (likely single sample classification)
        if (predVector.Length == labelVector.Length && predVector.Length > 0)
        {
            // One-hot encoded when every label is exactly 0 or 1 (a NaN label is neither).
            var labelTensor = Tensor<T>.FromVector(labelVector);
            var zeroOrOne = Engine.TensorAdd(
                Engine.TensorEquals(labelTensor, NumOps.Zero),
                Engine.TensorEquals(labelTensor, NumOps.One));
            bool isOneHot = NumOps.GreaterThan(Engine.TensorMinValue(zeroOrOne), NumOps.Zero);

            if (isOneHot && predVector.Length > 1)
            {
                // One-hot encoded: find argmax of both and compare
                int predClass = FindArgmax(predVector);
                int labelClass = FindArgmax(labelVector);
                return predClass == labelClass ? NumOps.One : NumOps.Zero;
            }
            else
            {
                // Likely class indices or regression - compare the values rounded half to even (Math.Round's mode).
                var matches = Engine.TensorEquals(
                    Engine.TensorRound(Tensor<T>.FromVector(predVector)),
                    Engine.TensorRound(labelTensor));
                // Count the matches with an integer op: a sum of the 0/1 mask in T stops being exact past 2048
                // under Half, and the length itself is not representable there either.
                int matched = Engine.TensorCountNonzero(matches);
                return NumOps.FromDouble((double)matched / predVector.Length);
            }
        }

        // Cannot compute accuracy - different layouts or unsupported format
        return NumOps.Zero;
    }

    /// <summary>
    /// Finds the index of the maximum value in a vector (argmax).
    /// </summary>
    /// <remarks>The first maximum wins a tie, as the engine's TensorArgMax keeps it.</remarks>
    private int FindArgmax(Vector<T> vector)
    {
        if (vector.Length == 0)
        {
            return -1;
        }

        return Engine.TensorArgMax(Tensor<T>.FromVector(vector), 0)[0];
    }

    /// <summary>
    /// Computes loss from TOutput by converting to Vector&lt;T&gt; if needed.
    /// </summary>
    /// <param name="predictions">The predictions from the model.</param>
    /// <param name="expectedOutput">The expected output.</param>
    /// <returns>The computed loss value.</returns>
    protected virtual T ComputeLossFromOutput(TOutput predictions, TOutput expectedOutput)
        // If conversion fails, return zero (subclasses should override for specific types)
        => TryScoreOutputs(LossFunction, predictions, expectedOutput, ConvertToVector(expectedOutput), out var loss)
            ? loss
            : NumOps.Zero;

    /// <summary>
    /// Scores a prediction against its targets; false when either cannot be read as numbers.
    /// </summary>
    /// <remarks>
    /// Softmax cross-entropy on a batch of score rows is the mean of each row's loss, with one-hot or class-index
    /// targets, so it is scored on the batch's shape. Flattening the rows into one vector would take a single softmax
    /// over every score in the batch, and a class-index target would not match the flattened length.
    /// </remarks>
    private bool TryScoreOutputs(
        ILossFunction<T> lossFunction, TOutput predictions, TOutput expectedOutput, Vector<T>? expectedVector, out T loss)
    {
        if (lossFunction is CrossEntropyWithLogitsLoss<T> or Algorithms.EmbeddingObjectiveLoss<T>
            && AsBatchTensor(predictions) is { } predictedRows
            && AsBatchTensor(expectedOutput, allowVector: true) is { } targetRows)
        {
            loss = lossFunction.ComputeTapeLoss(predictedRows, targetRows).ToVector()[0];
            return true;
        }

        Vector<T>? predictedVector = ConvertToVector(predictions);
        if (predictedVector == null || expectedVector == null)
        {
            loss = NumOps.Zero;
            return false;
        }

        if (predictedVector.Length != expectedVector.Length
            && TryExpandClassIndicesToOneHot(predictions, expectedOutput, out var expandedTargets)
            && ConvertToVector(expandedTargets) is { } expandedVector
            && expandedVector.Length == predictedVector.Length)
        {
            loss = lossFunction.CalculateLoss(predictedVector, expandedVector);
            return true;
        }

        loss = lossFunction.CalculateLoss(predictedVector, expectedVector);
        return true;
    }

    private protected TOutput AlignTargetsForLoss(
        IFullModel<T, TInput, TOutput> model,
        TInput input,
        TOutput expectedOutput,
        ILossFunction<T> lossFunction)
    {
        if (lossFunction is CrossEntropyWithLogitsLoss<T>)
            return expectedOutput;

        // MbPAHeadLoss and EmbeddingClassificationLoss encode class indices themselves;
        // their backbone output width is the embedding width rather than the head class count.
        if (lossFunction is AiDotNet.MetaLearning.Algorithms.MbPAHeadLoss<T>
            || lossFunction is AiDotNet.MetaLearning.Algorithms.EmbeddingClassificationLoss<T>)
            return expectedOutput;

        if (expectedOutput is not Tensor<T> targetTensor)
            return expectedOutput;

        bool isClassIndexCandidate = targetTensor.Shape.Length == 1
            || (targetTensor.Shape.Length == 2 && targetTensor.Shape[1] == 1);
        if (!isClassIndexCandidate)
            return expectedOutput;

        if (input is Tensor<T> inputTensor)
        {
            // Only expand when the target's leading axis is the input's batch axis.
            // An unbatched 1D input with a rank-1 one-hot target (e.g. [0, 1, 0]) must stay unchanged.
            if (inputTensor.Rank < 2 || targetTensor.Shape[0] != inputTensor.Shape[0])
                return expectedOutput;
        }

        // Always inspect the model's actual prediction shape rather than Architecture.OutputSize:
        // algorithms like BOIL can adapt or project through heads whose live output width differs
        // from the declared architecture output size.
        var samplePred = model.Predict(input);
        return TryExpandClassIndicesToOneHot(samplePred, expectedOutput, out var expanded)
            ? expanded
            : expectedOutput;
    }

    [AiDotNet.Attributes.ScalarKernel("Converts a batch of scalar class-index targets into a one-hot target tensor for meta-learning loss alignment")]
    private bool TryExpandClassIndicesToWidth(Tensor<T> targetTensor, int width, TOutput fallback, out TOutput expanded)
    {
        expanded = fallback;
        if (width <= 1)
            return false;

        int batch = targetTensor.Shape[0];
        if (batch <= 0)
            return false;

        bool validTargetShape = (targetTensor.Shape.Length == 1 && targetTensor.Shape[0] == batch)
            || (targetTensor.Shape.Length == 2 && targetTensor.Shape[0] == batch && targetTensor.Shape[1] == 1);
        if (!validTargetShape)
            return false;

        var targetSpan = targetTensor.AsSpan();
        var oneHot = new Tensor<T>(new[] { batch, width });
        var outSpan = oneHot.AsWritableSpan();
        for (int b = 0; b < batch; b++)
        {
            double raw = NumOps.ToDouble(targetSpan[b]);
            if (double.IsNaN(raw) || double.IsInfinity(raw))
                return false;
            int idx = (int)Math.Round(raw);
            if (Math.Abs(raw - idx) > 1e-6 || idx < 0 || idx >= width)
                return false;
            outSpan[b * width + idx] = NumOps.One;
        }

        if (oneHot is TOutput typed)
        {
            expanded = typed;
            return true;
        }

        return false;
    }

    [AiDotNet.Attributes.ScalarKernel("Converts a batch of scalar class-index targets into a one-hot target tensor for meta-learning loss alignment")]
    private bool TryExpandClassIndicesToOneHot(TOutput predictions, TOutput expectedOutput, out TOutput expanded)
    {
        expanded = expectedOutput;
        if (predictions is not Tensor<T> predTensor || expectedOutput is not Tensor<T> targetTensor)
            return false;

        if (predTensor.Shape.Length < 2)
            return false;

        int batch = predTensor.Shape[0];
        if (batch <= 0 || predTensor.Length % batch != 0)
            return false;

        int width = predTensor.Length / batch;
        if (width <= 1)
            return false;

        bool validTargetShape = (targetTensor.Shape.Length == 1 && targetTensor.Shape[0] == batch)
            || (targetTensor.Shape.Length == 2 && targetTensor.Shape[0] == batch && targetTensor.Shape[1] == 1);
        if (!validTargetShape)
            return false;

        var targetSpan = targetTensor.AsSpan();
        var oneHot = new Tensor<T>(predTensor.Shape.ToArray());
        var outSpan = oneHot.AsWritableSpan();
        for (int b = 0; b < batch; b++)
        {
            double raw = NumOps.ToDouble(targetSpan[b]);
            if (double.IsNaN(raw) || double.IsInfinity(raw))
                return false;
            int idx = (int)Math.Round(raw);
            if (Math.Abs(raw - idx) > 1e-6 || idx < 0 || idx >= width)
                return false;
            outSpan[b * width + idx] = NumOps.One;
        }

        if (oneHot is TOutput typed)
        {
            expanded = typed;
            return true;
        }

        return false;
    }

    // A prediction with a batch axis (a matrix or a tensor of rank two or more), as a tensor; class-index targets may
    // also be a vector.
    private static Tensor<T>? AsBatchTensor(TOutput output, bool allowVector = false) => output switch
    {
        Tensor<T> tensor when tensor.Shape.Length >= 2 || (allowVector && tensor.Shape.Length == 1) => tensor,
        Matrix<T> matrix => Tensor<T>.FromMatrix(matrix),
        Vector<T> vector when allowVector => Tensor<T>.FromVector(vector),
        _ => null,
    };

    /// <summary>
    /// Converts TOutput to Vector&lt;T&gt; if possible.
    /// </summary>
    /// <param name="output">The output to convert.</param>
    /// <returns>The converted vector, or null if conversion is not possible.</returns>
    protected virtual Vector<T>? ConvertToVector(TOutput output)
    {
        // Direct Vector<T> type
        if (output is Vector<T> vector)
        {
            return vector;
        }

        // Tensor<T> type - convert to vector
        if (output is Tensor<T> tensor)
        {
            return tensor.ToVector();
        }

        // Array type
        if (output is T[] array)
        {
            return new Vector<T>(array);
        }

        // Cannot convert
        return null;
    }

    /// <summary>
    /// Computes mean of a list of values.
    /// </summary>
    protected T ComputeMean(List<T> values)
    {
        if (values.Count == 0)
        {
            return NumOps.Zero;
        }

        T sum = Engine.Sum(new Vector<T>(values));
        return NumOps.Divide(sum, NumOps.FromDouble(values.Count));
    }

    #region Shared Algorithm Utilities

    /// <summary>
    /// Concatenates two nullable vectors into a single vector.
    /// Returns the non-null vector if one is null, or null if both are null.
    /// </summary>
    protected Vector<T>? ConcatVectors(Vector<T>? a, Vector<T>? b)
    {
        if (a == null) return b;
        if (b == null) return a;
        return Vector<T>.Concatenate(a, b);
    }

    /// <summary>
    /// Scales every element of a parameter vector by a scalar factor.
    /// </summary>
    protected Vector<T> ScaleVector(Vector<T> parameters, double scale)
    {
        return Engine.Multiply(parameters, NumOps.FromDouble(scale));
    }

    /// <summary>
    /// Computes cosine similarity between two Vector&lt;T&gt; instances.
    /// </summary>
    /// <remarks>Only the first min(|a|, |b|) entries take part, so vectors of different lengths compare their overlap.</remarks>
    protected double CosineSimilarity(Vector<T> a, Vector<T> b, double epsilon = 1e-8)
    {
        int len = Math.Min(a.Length, b.Length);
        if (len == 0)
        {
            return 0.0;
        }

        var aHead = a.Length == len ? a : a.GetSubVector(0, len);
        var bHead = b.Length == len ? b : b.GetSubVector(0, len);
        T dot = Engine.DotProduct(aHead, bHead);
        T norms = NumOps.Multiply(
            NumOps.Sqrt(Engine.DotProduct(aHead, aHead)),
            NumOps.Sqrt(Engine.DotProduct(bHead, bHead)));
        return NumOps.ToDouble(NumOps.Divide(dot, NumOps.Add(norms, NumOps.FromDouble(epsilon))));
    }

    /// <summary>
    /// Computes the squared L2 norm of a Vector&lt;T&gt;.
    /// </summary>
    protected double L2NormSquared(Vector<T> vector)
    {
        return NumOps.ToDouble(Engine.DotProduct(vector, vector));
    }

    /// <summary>
    /// Returns a new L2-normalized copy of a Vector&lt;T&gt;.
    /// </summary>
    protected Vector<T> L2Normalize(Vector<T> vector, double epsilon = 1e-10)
    {
        T norm = NumOps.Add(NumOps.Sqrt(Engine.DotProduct(vector, vector)), NumOps.FromDouble(epsilon));
        return Engine.Divide(vector, norm);
    }

    /// <summary>
    /// Compresses a Vector&lt;T&gt; into a smaller Vector&lt;T&gt; of target dimension using bucket averaging with tanh.
    /// Used for gradient compression and embedding.
    /// </summary>
    /// <remarks>
    /// Entry e is tanh(sum(vector[e*b .. e*b+b-1]) / b) with b = max(1, |vector| / targetDim); entries past the end of
    /// the vector count as zero and a trailing remainder beyond targetDim * b is dropped.
    /// </remarks>
    protected Vector<T> CompressVector(Vector<T> vector, int targetDim)
    {
        if (targetDim < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(targetDim), targetDim, "Target dimension must be non-negative.");
        }

        int bucketSize = Math.Max(1, vector.Length / targetDim);
        int covered = targetDim * bucketSize;
        Vector<T> window = covered == vector.Length
            ? vector
            : covered < vector.Length
                ? vector.GetSubVector(0, covered)
                : Vector<T>.Concatenate(vector, new Vector<T>(covered - vector.Length));
        var bucketSums = Engine.ReduceSum(
            Engine.Reshape(Tensor<T>.FromVector(window), new[] { targetDim, bucketSize }), new[] { 1 }, false);
        var bucketMeans = Engine.TensorDivideScalar(bucketSums, NumOps.FromDouble(bucketSize));
        return Engine.Tanh(bucketMeans).ToVector();
    }

    /// <summary>
    /// Computes softmax over a Vector&lt;T&gt; of logits (SIMD-accelerated via Engine).
    /// </summary>
    protected Vector<T> Softmax(Vector<T> logits) => Engine.Softmax(logits);

    /// <summary>
    /// Computes element-wise exponential (SIMD-accelerated via Engine).
    /// </summary>
    protected Vector<T> VectorExp(Vector<T> input)
    {
        var tensor = Tensor<T>.FromVector(input);
        return Engine.TensorExp(tensor).ToVector();
    }

    /// <summary>
    /// Computes element-wise natural logarithm (SIMD-accelerated via Engine).
    /// </summary>
    protected Vector<T> VectorLog(Vector<T> input)
    {
        var tensor = Tensor<T>.FromVector(input);
        return Engine.TensorLog(tensor).ToVector();
    }

    /// <summary>
    /// Computes element-wise tanh (SIMD-accelerated via Engine).
    /// </summary>
    protected Vector<T> VectorTanh(Vector<T> input) => Engine.Tanh(input);

    /// <summary>
    /// Computes scalar tanh(x) = (e^x - e^-x) / (e^x + e^-x) using NumOps primitives.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The saturating branches are load-bearing, not an optimisation. Past about 709 a double's <c>e^x</c>
    /// overflows to infinity, and the quotient is then <c>(inf - 0) / (inf + 0)</c>, which evaluates to NaN
    /// instead of saturating at 1 - so a large input silently produced NaN rather than the value tanh has.
    /// ATAML fed this the bucket mean of SQUARED gradients, which is unbounded, so one large gradient made
    /// every attention weight NaN, then every adapted parameter NaN, and meta-training threw on the first
    /// step. The other callers - CompressVector here, HyperCLIP, GNNMeta and ConstellationNet - pass bucket
    /// means and activations that are bounded in practice but not by construction, so the guard belongs in
    /// the shared helper rather than at one call site.
    /// </para>
    /// <para>
    /// tanh(20) differs from 1 by about 8e-18, which is below a double's epsilon, so clamping there is exact
    /// at this precision while leaving the identity untouched over the range that carries any signal.
    /// </para>
    /// </remarks>
    protected T ScalarTanh(T x)
    {
        double value = NumOps.ToDouble(x);
        if (double.IsNaN(value)) return x;
        if (value >= 20.0) return NumOps.One;
        if (value <= -20.0) return NumOps.Negate(NumOps.One);

        T expX = NumOps.Exp(x);
        T expNegX = NumOps.Exp(NumOps.Negate(x));
        return NumOps.Divide(NumOps.Subtract(expX, expNegX), NumOps.Add(expX, expNegX));
    }

    /// <summary>
    /// Computes scalar sigmoid(x) = 1 / (1 + e^-x) using NumOps primitives.
    /// </summary>
    protected T ScalarSigmoid(T x)
    {
        T expNegX = NumOps.Exp(NumOps.Negate(x));
        return NumOps.Divide(NumOps.One, NumOps.Add(NumOps.One, expNegX));
    }

    /// <summary>
    /// Samples from a standard normal distribution using the Box-Muller transform.
    /// </summary>
    protected double SampleNormal(double mean = 0, double stddev = 1)
    {
        double u1 = 1.0 - RandomGenerator.NextDouble();
        double u2 = RandomGenerator.NextDouble();
        double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        return mean + stddev * z;
    }

    /// <summary>
    /// Samples from a Gamma distribution using the Marsaglia-Tsang method.
    /// </summary>
    protected double SampleGamma(double shape, double scale = 1.0)
    {
        if (shape >= 1.0)
        {
            double d = shape - 1.0 / 3.0;
            double c = 1.0 / Math.Sqrt(9.0 * d);
            while (true)
            {
                double u1 = Math.Max(1e-10, RandomGenerator.NextDouble());
                double u2 = RandomGenerator.NextDouble();
                double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
                double v = 1.0 + c * z;
                if (v > 0)
                {
                    v = v * v * v;
                    double u3 = Math.Max(1e-10, RandomGenerator.NextDouble());
                    if (Math.Log(u3) < 0.5 * z * z + d - d * v + d * Math.Log(v))
                        return d * v * scale;
                }
            }
        }
        else
        {
            double g = SampleGamma(shape + 1.0, 1.0);
            return g * Math.Pow(Math.Max(1e-10, RandomGenerator.NextDouble()), 1.0 / shape) * scale;
        }
    }

    /// <summary>
    /// Samples from a Beta distribution using the Gamma distribution trick:
    /// Beta(a,b) = Gamma(a) / (Gamma(a) + Gamma(b)).
    /// </summary>
    protected double SampleBeta(double alpha, double beta)
    {
        double x = SampleGamma(alpha);
        double y = SampleGamma(beta);
        return x / (x + y + 1e-10);
    }

    /// <summary>
    /// A vector of <paramref name="length"/> values drawn uniformly from <c>[-scale, scale)</c> with this learner's
    /// <see cref="RandomGenerator"/>, in the same draw order as filling it element by element.
    /// </summary>
    /// <remarks>The draws are made in double and converted to <typeparamref name="T"/> in one pass.</remarks>
    private protected Vector<T> UniformSymmetricVector(int length, double scale)
    {
        var values = new double[length];
        for (int i = 0; i < length; i++) values[i] = (RandomGenerator.NextDouble() - 0.5) * 2.0 * scale;
        return new Tensor<double>(values, new[] { length }).Cast<T>().ToVector();
    }

    /// <summary>
    /// One episode of a few-shot classifier trained through its head: the support and query examples are embedded
    /// together in ONE training forward of the embedding network, <paramref name="head"/> scores the query embeddings
    /// against the support embeddings, and the query loss is differentiated with respect to the embedding network and
    /// every tensor in <paramref name="headParameters"/>.
    /// </summary>
    /// <param name="task">The episode.</param>
    /// <param name="head">Logits <c>[queries, classes]</c> from the support set and the query embeddings.</param>
    /// <param name="headParameters">The head's learned tensors, read by <paramref name="head"/>; their gradients are returned in order.</param>
    /// <param name="embed">A per-row transform applied to all embeddings before the head (identity when null).</param>
    /// <param name="trainEmbedding">False for a frozen embedding network: only the head's gradients are computed.</param>
    /// <param name="auxiliaryLoss">An extra scalar <c>[1]</c> term added to the query loss, built from the same support and query embeddings.</param>
    /// <returns>The query loss, the embedding network's gradient (empty when frozen) and each head tensor's gradient.</returns>
    /// <remarks>
    /// <para>
    /// The loss and every gradient come from the same embeddings: the ones the network's own training forward produced
    /// (batch statistics, the dropout mask it drew). The head's gradients are taken over a second, head-only pass on
    /// those embeddings, so a network whose training and inference forwards differ still yields one objective.
    /// </para>
    /// <para>
    /// The configured <see cref="LossFunction"/> scores the head: cross-entropy (with logits, or the default
    /// categorical cross-entropy, whose numerically stable form it is) scores the logits against the class indices;
    /// any other loss scores the class probabilities against one-hot targets.
    /// </para>
    /// </remarks>
    private protected AiDotNet.MetaLearning.Algorithms.FewShotEpisodeResult<T> FewShotHeadEpisode(
        IMetaLearningTask<T, TInput, TOutput> task,
        Func<AiDotNet.MetaLearning.Algorithms.FewShotSupport<T>, Tensor<T>, Tensor<T>> head,
        IReadOnlyList<Tensor<T>>? headParameters = null,
        Func<Tensor<T>, Tensor<T>>? embed = null,
        bool trainEmbedding = true,
        Func<AiDotNet.MetaLearning.Algorithms.FewShotSupport<T>, Tensor<T>, Tensor<T>>? auxiliaryLoss = null)
    {
        if (task is null) throw new ArgumentNullException(nameof(task));
        if (head is null) throw new ArgumentNullException(nameof(head));
        var parameters = headParameters ?? Array.Empty<Tensor<T>>();

        // Each split's rows must carry their own labels; stacking misaligned splits would pair a support example with a
        // query label.
        int supportRows = AiDotNet.MetaLearning.Algorithms.ClassifierOutputs<T>.RowCount(task.SupportInput);
        int queryRows = AiDotNet.MetaLearning.Algorithms.ClassifierOutputs<T>.RowCount(task.QueryInput);
        int[] supportLabels = AiDotNet.MetaLearning.Algorithms.ClassifierOutputs<T>.ClassIds(task.SupportOutput, supportRows, nameof(task));
        int[] queryLabels = AiDotNet.MetaLearning.Algorithms.ClassifierOutputs<T>.ClassIds(task.QueryOutput, queryRows, nameof(task));
        if (supportRows == 0 || queryRows == 0)
            throw new ArgumentException("A few-shot episode needs at least one support and one query example.", nameof(task));

        var episode = AiDotNet.MetaLearning.Algorithms.PrototypeEpisode<T>.Build(supportLabels, queryLabels);
        var stackedInput = AiDotNet.MetaLearning.Algorithms.ClassifierOutputs<T>.StackRows(task.SupportInput, task.QueryInput);
        var placeholder = new Tensor<T>(new[] { episode.Rows, 1 });
        var stackedTarget = AiDotNet.MetaLearning.Algorithms.ClassifierOutputs<T>.ToOutput<TOutput>(placeholder);
        var objective = new AiDotNet.MetaLearning.Algorithms.FewShotEpisodeObjective<T>(
            supportLabels, episode, head, embed, auxiliaryLoss, LossFunction);

        var embeddingGradient = new Vector<T>(0);
        Tensor<T>? embeddings = null;
        if (trainEmbedding)
        {
            objective.CaptureNextEmbeddings();
            embeddingGradient = ComputeGradients(MetaModel, stackedInput, stackedTarget, objective);
            embeddings = MetaModel is IGradientComputable<T, TInput, TOutput> ? objective.TakeCapturedEmbeddings() : null;
            if (embeddings is null && MetaModel is IGradientComputable<T, TInput, TOutput>)
            {
                // The network differentiated its own loss against the placeholder targets instead of this objective,
                // so its gradient is not the episode's: estimate the objective's gradient from its forward passes.
                embeddingGradient = ComputeGradientsFallback(MetaModel, stackedInput, stackedTarget, objective);
            }
        }

        // The embeddings of the training forward when the network's own tape produced them; a frozen network, or one
        // differentiated numerically, is embedded once in inference mode.
        if (embeddings is null)
        {
            using (new NoGradScope<T>())
            {
                embeddings = AiDotNet.MetaLearning.Algorithms.FewShotEpisodeObjective<T>.Snapshot(MetaModel.Predict(stackedInput));
            }
        }

        var headGradients = new Vector<T>[parameters.Count];
        // The head's gradients come from the shared stepper (the episode's gradients are combined across tasks before
        // one update, so nothing is stepped here).
        Tensor<T> episodeEmbeddings = embeddings;
        var (loss, gradients) = AiDotNet.Training.TapeTrainingStepper<T>.ObjectiveGradients(
            parameters, () => objective.ComputeTapeLoss(episodeEmbeddings, placeholder));
        for (int i = 0; i < headGradients.Length; i++) headGradients[i] = gradients[i].ToVector();

        double lossValue = NumOps.ToDouble(loss);
        if (double.IsNaN(lossValue) || double.IsInfinity(lossValue))
            throw new InvalidOperationException("The episode's query loss is not finite; check the inputs and the learning rates.");

        return new AiDotNet.MetaLearning.Algorithms.FewShotEpisodeResult<T>(loss, embeddingGradient, headGradients);
    }

    /// <summary>
    /// One episode trained through a head that scores the embedding network's output as a whole: the support and query
    /// examples are embedded together in ONE training forward, <paramref name="lossOfEmbeddings"/> turns the
    /// <c>[rows, width]</c> embeddings into the episode's scalar loss, and that loss is differentiated with respect to
    /// the embedding network and every tensor in <paramref name="headParameters"/>.
    /// </summary>
    /// <param name="stackedInput">The support examples followed by the query examples.</param>
    /// <param name="rows">The number of stacked examples.</param>
    /// <param name="headParameters">The head's learned tensors, read by <paramref name="lossOfEmbeddings"/>.</param>
    /// <param name="lossOfEmbeddings">The episode's loss, a one-element tensor, from the stacked embeddings.</param>
    /// <param name="trainEmbedding">False for a frozen embedding network: only the head's gradients are computed.</param>
    /// <returns>The loss, the embedding network's gradient (empty when frozen) and each head tensor's gradient.</returns>
    /// <remarks>
    /// The loss and every gradient come from the embeddings of the network's own training forward. A network that
    /// ignores the objective it is handed (it differentiates its own loss against the placeholder targets) is detected,
    /// and the objective's gradient is then estimated from forward passes instead.
    /// </remarks>
    private protected AiDotNet.MetaLearning.Algorithms.FewShotEpisodeResult<T> EmbeddingObjectiveEpisode(
        TInput stackedInput,
        int rows,
        IReadOnlyList<Tensor<T>> headParameters,
        Func<Tensor<T>, Tensor<T>> lossOfEmbeddings,
        bool trainEmbedding = true)
    {
        if (headParameters is null) throw new ArgumentNullException(nameof(headParameters));
        var objective = new AiDotNet.MetaLearning.Algorithms.EmbeddingEpisodeObjective<T>(rows, lossOfEmbeddings);
        var placeholder = new Tensor<T>(new[] { rows, 1 });
        var target = AiDotNet.MetaLearning.Algorithms.ClassifierOutputs<T>.ToOutput<TOutput>(placeholder);

        var embeddingGradient = new Vector<T>(0);
        Tensor<T>? embeddings = null;
        if (trainEmbedding)
        {
            objective.CaptureNextEmbeddings();
            embeddingGradient = ComputeGradients(MetaModel, stackedInput, target, objective);
            embeddings = MetaModel is IGradientComputable<T, TInput, TOutput> ? objective.TakeCapturedEmbeddings() : null;
            if (embeddings is null && MetaModel is IGradientComputable<T, TInput, TOutput>)
                embeddingGradient = ComputeGradientsFallback(MetaModel, stackedInput, target, objective);
        }

        if (embeddings is null)
        {
            using (new NoGradScope<T>())
            {
                embeddings = AiDotNet.MetaLearning.Algorithms.FewShotEpisodeObjective<T>.Snapshot(MetaModel.Predict(stackedInput));
            }
        }

        var headGradients = new Vector<T>[headParameters.Count];
        // The head's gradients come from the shared stepper (the episode's gradients are combined across tasks before
        // one update, so nothing is stepped here).
        Tensor<T> episodeEmbeddings = embeddings;
        var (loss, gradients) = AiDotNet.Training.TapeTrainingStepper<T>.ObjectiveGradients(
            headParameters, () => objective.ComputeTapeLoss(episodeEmbeddings, placeholder));
        for (int i = 0; i < headGradients.Length; i++) headGradients[i] = gradients[i].ToVector();

        double lossValue = NumOps.ToDouble(loss);
        if (double.IsNaN(lossValue) || double.IsInfinity(lossValue))
            throw new InvalidOperationException("The episode's loss is not finite; check the inputs and the learning rates.");

        return new AiDotNet.MetaLearning.Algorithms.FewShotEpisodeResult<T>(loss, embeddingGradient, headGradients);
    }

    /// <summary>
    /// One outer step of a few-shot classifier trained through a learned head: every task of the batch is run through
    /// <see cref="FewShotHeadEpisode"/> from the same starting parameters, and the averaged gradients update the
    /// embedding network (unless frozen) and the head's parameter vectors in one optimizer step.
    /// </summary>
    /// <param name="taskBatch">The tasks.</param>
    /// <param name="outerLearningRate">The SGD step when no meta-optimizer is configured.</param>
    /// <param name="headParameters">The head's current parameter vectors (possibly none).</param>
    /// <param name="headFor">Builds the head from the per-task tensor views of <paramref name="headParameters"/>.</param>
    /// <param name="trainEmbedding">False keeps the embedding network fixed.</param>
    /// <param name="embed">A per-row transform applied before the head.</param>
    /// <param name="auxiliaryFor">Builds an extra loss term from the same tensors (null for none).</param>
    /// <returns>The mean query loss and the updated head parameter vectors, in the order given.</returns>
    /// <remarks>Nothing is modified until every task has produced finite gradients.</remarks>
    private protected (T Loss, Vector<T>[] Head) MetaTrainThroughHead(
        TaskBatch<T, TInput, TOutput> taskBatch,
        double outerLearningRate,
        IReadOnlyList<Vector<T>> headParameters,
        Func<IReadOnlyList<Tensor<T>>, Func<AiDotNet.MetaLearning.Algorithms.FewShotSupport<T>, Tensor<T>, Tensor<T>>> headFor,
        bool trainEmbedding = true,
        Func<Tensor<T>, Tensor<T>>? embed = null,
        Func<IReadOnlyList<Tensor<T>>, Func<AiDotNet.MetaLearning.Algorithms.FewShotSupport<T>, Tensor<T>, Tensor<T>>>? auxiliaryFor = null)
    {
        if (taskBatch is null) throw new ArgumentNullException(nameof(taskBatch));
        if (headParameters is null) throw new ArgumentNullException(nameof(headParameters));
        if (headFor is null) throw new ArgumentNullException(nameof(headFor));

        var initParams = ParamModel.GetParameters();
        var losses = new List<T>();
        var embeddingGradients = new List<Vector<T>>();
        var headGradients = new List<Vector<T>>[headParameters.Count];
        for (int i = 0; i < headGradients.Length; i++) headGradients[i] = new List<Vector<T>>();

        try
        {
            foreach (var task in taskBatch.Tasks)
            {
                ParamModel.SetParameters(initParams);
                var tensors = headParameters.Select(p => Tensor<T>.FromVector(p)).ToArray();
                var result = FewShotHeadEpisode(task, headFor(tensors), tensors, embed, trainEmbedding, auxiliaryFor?.Invoke(tensors));
                losses.Add(result.Loss);
                if (trainEmbedding) embeddingGradients.Add(ClipGradients(result.Gradient));
                for (int i = 0; i < headGradients.Length; i++) headGradients[i].Add(ClipGradients(result.HeadGradients[i]));
            }
        }
        finally
        {
            ParamModel.SetParameters(initParams);
        }

        var groups = new List<(Vector<T> Parameters, Vector<T> Gradients)>();
        if (trainEmbedding) groups.Add((initParams, AverageVectors(embeddingGradients)));
        for (int i = 0; i < headGradients.Length; i++)
            groups.Add((headParameters[i], headParameters[i].Length == 0 ? new Vector<T>(0) : AverageVectors(headGradients[i])));

        var updated = groups.Count == 0 ? Array.Empty<Vector<T>>() : ApplyOuterGradients(outerLearningRate, groups.ToArray());
        int offset = 0;
        if (trainEmbedding)
        {
            ParamModel.SetParameters(updated[0]);
            offset = 1;
        }

        var head = new Vector<T>[headParameters.Count];
        for (int i = 0; i < head.Length; i++) head[i] = updated[offset + i];
        return (ComputeMean(losses), head);
    }

    /// <summary>The widths a lazily sized head was built for (empty until the first episode sizes it).</summary>
    [AiDotNet.Attributes.Scratch]
    private int[] _headLayout = Array.Empty<int>();

    /// <summary>
    /// Sizes a head whose parameters depend on widths only an episode reveals (the embedding width, the target
    /// width). The first call allocates the head through <see cref="AllocateHead"/>; later calls with the same widths
    /// do nothing, and different widths throw instead of replacing trained parameters.
    /// </summary>
    /// <param name="layout">The widths, e.g. <c>{ embeddingWidth }</c> or <c>{ embeddingWidth, targetWidth }</c>.</param>
    /// <exception cref="ArgumentException">The head already holds parameters for other widths.</exception>
    /// <remarks>The widths are saved with the learner and restored before its parameters, so a checkpoint loads into a fresh learner.</remarks>
    private protected void EnsureHeadLayout(params int[] layout)
    {
        if (layout is null || layout.Length == 0) throw new ArgumentException("A head layout needs at least one width.", nameof(layout));
        if (layout.Any(w => w <= 0)) throw new ArgumentException("Every head width must be positive.", nameof(layout));
        if (_headLayout.Length == 0)
        {
            AllocateHead(layout);
            _headLayout = (int[])layout.Clone();
            InvalidateParameterComponents();
            return;
        }

        if (!_headLayout.SequenceEqual(layout))
        {
            throw new ArgumentException(
                $"This learner's head was trained for widths [{string.Join(", ", _headLayout)}], but the episode has widths "
                + $"[{string.Join(", ", layout)}]. Use episodes of one shape with a trained learner, or create a new learner.",
                nameof(layout));
        }
    }

    /// <summary>The width of the embedding network's output for <paramref name="input"/> (one row per example), from an inference forward.</summary>
    private protected int EmbeddingWidth(TInput input)
    {
        using (new NoGradScope<T>())
        {
            return AiDotNet.MetaLearning.Algorithms.ClassifierOutputs<T>.AsRows(MetaModel.Predict(input)).Shape[1];
        }
    }

    /// <summary>
    /// Sizes a head that depends on the embedding width from the first task of <paramref name="taskBatch"/>; the
    /// embedding network is shared by every task, so one forward fixes the width for the whole batch.
    /// </summary>
    private protected void EnsureEmbeddingHead(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch is null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) throw new ArgumentException("The task batch is empty.", nameof(taskBatch));
        EnsureHeadLayout(EmbeddingWidth(taskBatch.Tasks[0].SupportInput));
    }

    /// <summary>Checks that every task of <paramref name="taskBatch"/> has the same head widths before any of them changes the head.</summary>
    /// <param name="taskBatch">The tasks.</param>
    /// <param name="widthsOf">The widths of one task.</param>
    /// <exception cref="ArgumentException">Two tasks, or a task and the trained head, have different widths.</exception>
    private protected void PreflightHeadLayout(TaskBatch<T, TInput, TOutput> taskBatch, Func<IMetaLearningTask<T, TInput, TOutput>, int[]> widthsOf)
    {
        if (taskBatch is null) throw new ArgumentNullException(nameof(taskBatch));
        int[]? first = _headLayout.Length > 0 ? _headLayout : null;
        foreach (var task in taskBatch.Tasks)
        {
            var widths = widthsOf(task);
            if (first is null)
            {
                first = widths;
            }
            else if (!first.SequenceEqual(widths))
            {
                throw new ArgumentException(
                    $"The batch mixes head widths [{string.Join(", ", first)}] and [{string.Join(", ", widths)}]; every task "
                    + "of a batch must have the same embedding and target widths as the learner's head.", nameof(taskBatch));
            }
        }
    }

    /// <summary>The widths <see cref="EnsureHeadLayout"/> sized the head for, or empty.</summary>
    private protected IReadOnlyList<int> HeadWidths => _headLayout;

    /// <summary>
    /// Allocates and initializes a lazily sized head for <paramref name="layout"/>. Learners whose head depends on an
    /// episode's widths override this; it also runs when a saved learner is loaded, before the saved values arrive.
    /// </summary>
    private protected virtual void AllocateHead(int[] layout)
    {
    }

    /// <summary>
    /// Applies the standard outer-loop meta-update: averages meta-gradients and updates parameters.
    /// </summary>
    protected void ApplyOuterUpdate(Vector<T> initParams, List<Vector<T>> metaGradients, double outerLR)
    {
        ParamModel.SetParameters(initParams);
        if (metaGradients.Count > 0)
            ParamModel.SetParameters(ApplyOuterGradients(initParams, AverageVectors(metaGradients), outerLR));
    }

    /// <summary>
    /// Performs the standard MAML-style inner loop: K gradient steps on support data starting from initParams.
    /// Returns the adapted parameter vector.
    /// </summary>
    protected virtual Vector<T> StandardInnerAdapt(
        Vector<T> initParams,
        IMetaLearningTask<T, TInput, TOutput> task,
        int steps,
        double innerLR)
    {
        var adaptedParams = initParams;
        for (int step = 0; step < steps; step++)
        {
            BuildCancellation.ThrowIfRequested();
            ParamModel.SetParameters(adaptedParams);
            var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            adaptedParams = ApplyInnerGradients(adaptedParams, grad, innerLR, step == 0);
        }
        return adaptedParams;
    }

    /// <summary>
    /// Computes the standard auxiliary loss for SPSA updates: average query loss across all tasks.
    /// </summary>
    protected double StandardAuxLoss(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var ip = ParamModel.GetParameters();
        var losses = new List<T>(taskBatch.Tasks.Length);
        foreach (var t in taskBatch.Tasks)
        {
            BuildCancellation.ThrowIfRequested();
            ParamModel.SetParameters(ip);
            losses.Add(ComputeLossFromOutput(MetaModel.Predict(t.QueryInput), t.QueryOutput));
        }
        ParamModel.SetParameters(ip);
        return NumOps.ToDouble(ComputeMean(losses));
    }

    #endregion

    /// <summary>
    /// Clones the meta-model for task-specific adaptation.
    /// </summary>
    /// <remarks>
    /// Uses <see cref="System.ICloneable"/> when the model implements it, otherwise the model's
    /// <c>DeepCopy()</c>, which every <see cref="IFullModel{T, TInput, TOutput}"/> provides. Cloning keeps
    /// task adaptation from corrupting the meta-model's parameters.
    /// </remarks>
    protected virtual IFullModel<T, TInput, TOutput> CloneModel()
    {
        // Models that implement System.ICloneable keep their own clone semantics.
        if (MetaModel is ICloneable cloneable)
        {
            return (IFullModel<T, TInput, TOutput>)cloneable.Clone();
        }

        // Every IFullModel (NeuralNetwork<T> and the rest of the library) already provides an
        // independent deep copy, so task adaptation never touches the meta-model's parameters.
        return MetaModel.DeepCopy();
    }

    #endregion

    #region ModelBase Overrides

    /// <summary>
    /// Predicts output by delegating to the meta-trained base model.
    /// </summary>
    public override TOutput Predict(TInput input) => MetaModel.Predict(input);

    /// <summary>
    /// Trains the meta-learner on a single input-output pair. For meta-learning,
    /// use MetaTrain or Train() overload instead.
    /// </summary>
    public override void Train(TInput input, TOutput expectedOutput)
    {
        MetaModel.Train(input, expectedOutput);
    }

    /// <inheritdoc />
    public override ILossFunction<T> DefaultLossFunction => LossFunction ?? new MeanSquaredErrorLoss<T>();

    /// <inheritdoc />
    public override IFullModel<T, TInput, TOutput> WithParameters(Vector<T> parameters)
    {
        var copy = DeepCopy();
        InterfaceGuard.Parameterizable(copy).SetParameters(parameters);
        return copy;
    }

    /// <inheritdoc />
    /// <remarks>
    /// It used to be a bare <c>MemberwiseClone</c>: a copy shared the original's meta-model and every piece of
    /// learned state, so meta-training the copy silently trained the original too. The copy now owns a
    /// duplicate of everything mutable (<see cref="AiDotNet.Models.CloneEngine.CopyFittedFields"/>) - its random
    /// generator included, at the same stream position - and its declared state registers against the copy rather
    /// than the original.
    /// </remarks>
    public override IFullModel<T, TInput, TOutput> DeepCopy()
    {
        var copy = (MetaLearnerBase<T, TInput, TOutput>)MemberwiseClone();
        copy.ResetBookkeepingAfterMemberwiseClone();
        AiDotNet.Models.CloneEngine.CopyFittedFields(this, copy);
        return copy;
    }

    #endregion
}

#region Helper Classes

/// <summary>
/// Wraps a MetaLearningTask as an IMetaLearningTask.
/// </summary>
internal class TaskWrapper<T, TInput, TOutput> : IMetaLearningTask<T, TInput, TOutput>
{
    private readonly MetaLearningTask<T, TInput, TOutput> _task;

    public TaskWrapper(MetaLearningTask<T, TInput, TOutput> task)
    {
        _task = task;
    }

    public TInput SupportInput => _task.SupportSetX;
    public TOutput SupportOutput => _task.SupportSetY;
    public TInput QueryInput => _task.QuerySetX;
    public TOutput QueryOutput => _task.QuerySetY;
    public int NumWays => _task.NumWays;
    public int NumShots => _task.NumShots;
    public int NumQueryPerClass => _task.NumQueryPerClass;
    public string? Name => _task.Name;
    public Dictionary<string, object>? Metadata => _task.Metadata;
    public int? TaskId { get; set; }

    // Alias properties for compatibility
    public TInput QuerySetX => QueryInput;
    public TOutput QuerySetY => QueryOutput;
    public TInput SupportSetX => SupportInput;
    public TOutput SupportSetY => SupportOutput;
}

#endregion
