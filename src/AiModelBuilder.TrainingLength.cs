using System.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    // What the current build reports on its result (AiModelResult.ReturnedEpoch and TrainingNotices).
    private int? _returnedEpoch;
    private readonly List<string> _trainingNotices = new();

    // The optimizers whose options this build changes, and what gives each its own options back.
    private readonly List<(IOptimizer<T, TInput, TOutput> Optimizer, Action End)> _optimizersWithBuildOptions = new();

    /// <summary>
    /// The options of the optimizer that this build may change. They hold until the build ends; the caller's object is
    /// never written, because it may serve other optimizers and builds.
    /// </summary>
    private OptimizationAlgorithmOptions<T, TInput, TOutput> OptionsForBuild(IOptimizer<T, TInput, TOutput> optimizer)
    {
        var known = UnwrapOptimizer(optimizer);
        bool added = _optimizersWithBuildOptions.Any(entry => ReferenceEquals(entry.Optimizer, optimizer));
        if (known is not null)
        {
            if (!added) _optimizersWithBuildOptions.Add((optimizer, known.EndRunOptions));
            return known.UseRunOptions();
        }

        // An optimizer of the caller's own making reads no other object than its options, so their values go back instead.
        var options = optimizer.GetOptions();
        if (!added)
        {
            int? maxIterations = options.ConfiguredMaxIterations;
            double learningRate = options.InitialLearningRate;
            var adam = options as AdamOptimizerOptions<T, TInput, TOutput>;
            int adamBatchSize = adam?.BatchSize ?? 0;
            var gradient = options as GradientBasedOptimizerOptions<T, TInput, TOutput>;
            var schedule = gradient?.LearningRateScheduler;
            _optimizersWithBuildOptions.Add((optimizer, () =>
            {
                options.ConfiguredMaxIterations = maxIterations;
                options.InitialLearningRate = learningRate;
                if (adam is not null) adam.BatchSize = adamBatchSize;
                if (gradient is not null) gradient.LearningRateScheduler = schedule;
            }));
        }

        return options;
    }

    private void EndBuildOptions()
    {
        foreach (var (_, end) in _optimizersWithBuildOptions) end();
        _optimizersWithBuildOptions.Clear();
    }

    /// <summary>Makes the optimizer follow a schedule until the build ends.</summary>
    private void InstallScheduleForBuild(
        IOptimizer<T, TInput, TOutput> optimizer, LearningRateSchedulers.ILearningRateScheduler schedule)
    {
        var options = OptionsForBuild(optimizer);
        if (UnwrapOptimizer(optimizer) is GradientBasedOptimizerBase<T, TInput, TOutput> known)
            known.SetLearningRateScheduler(schedule);
        else if (options is GradientBasedOptimizerOptions<T, TInput, TOutput> gradientOptions)
            gradientOptions.LearningRateScheduler = schedule;
    }

    private static string ModelName(object model) => model.GetType().Name.Split('`')[0];

    private void ResetTrainingReport()
    {
        _returnedEpoch = null;
        _trainingNotices.Clear();
    }

    /// <summary>
    /// Records that a report or audit is missing, and why. Such a failure doesn't stop the build; a step that changes the
    /// model or its scores must throw instead.
    /// </summary>
    /// <param name="part">What is missing, as the subject of a sentence.</param>
    /// <param name="ex">The failure.</param>
    /// <param name="result">The result, when it was already made and its notices were copied.</param>
    private void ReportMissing(string part, Exception ex, AiModelResult<T, TInput, TOutput>? result = null)
    {
        Trace.TraceWarning($"[AiDotNet] {part} failed: {ex}");
        ReportMissing(part, $"{ex.GetType().Name}: {ex.Message}", result);
    }

    private void ReportMissing(string part, string reason, AiModelResult<T, TInput, TOutput>? result = null)
    {
        // The first reason is the cause; a later one about the same part only follows from it.
        string start = $"{part} is missing: ";
        if (!_trainingNotices.Any(notice => notice.StartsWith(start, StringComparison.Ordinal)))
            _trainingNotices.Add(start + reason);
        if (result is not null) result.TrainingNotices = _trainingNotices.ToArray();
    }

    private void ReportLastEpoch(int epoch, string reason)
    {
        _returnedEpoch = epoch;
        _trainingNotices.Add($"The model of the last epoch ({epoch}) was returned: {reason}");
    }

    /// <summary>
    /// Settles how long a model trains: the epochs set on the optimizer's options, by the user or the model, else the
    /// length its paper recipe records, else the general default, which is reported once per build.
    /// </summary>
    /// <param name="optimizer">The optimizer that trains the model.</param>
    /// <param name="stepsPerEpoch">The optimizer steps of one epoch, or 0 when unknown.</param>
    /// <param name="lengthSetElsewhere">Whether another setting, such as a step budget, already limits the run.</param>
    /// <returns>The optimizer steps the recipe trains for, or null when epochs decide.</returns>
    private long? ApplyTrainingLength(
        IOptimizer<T, TInput, TOutput>? optimizer, long stepsPerEpoch, bool lengthSetElsewhere)
    {
        var options = optimizer?.GetOptions();
        if (optimizer is null || options is null || lengthSetElsewhere || options.ConfiguredMaxIterations is not null
            || _model is not IOwnTrainingSetup<T>)
        {
            return null;
        }

        // Without a recipe for pre-training the model is built with the one for fine-tuning.
        var recipe = PaperOptimizerFactory.Find(_model)
            ?? PaperOptimizerFactory.Find(_model, phase: AiDotNet.Attributes.TrainingPhase.FineTuning);
        if (recipe is { Epochs: > 0 } or { TrainingSteps: > 0 })
        {
            // Of two lengths a recipe states, the epochs are the one that carries over to data of another size.
            long epochs = recipe.Epochs > 0
                ? recipe.Epochs
                : stepsPerEpoch > 0
                    ? (recipe.TrainingSteps + stepsPerEpoch - 1) / stepsPerEpoch
                    : recipe.TrainingSteps;
            OptionsForBuild(optimizer).ConfiguredMaxIterations = (int)Math.Min(int.MaxValue, Math.Max(1, epochs));
            return recipe.Epochs > 0 ? null : recipe.TrainingSteps;
        }

        string notice =
            $"{ModelName(_model)} records no training length from its paper, so it trains for up to " +
            $"{options.MaxIterations} epochs, a general default and not the paper's value. Set " +
            $"{nameof(options.MaxIterations)} on the options of the optimizer that trains it to choose another.";
        _trainingNotices.Add(notice);
        Trace.TraceWarning("[AiDotNet] " + notice);
        return null;
    }

    /// <summary>Lets the paper's schedule span the run instead of the length assumed when its optimizer was built.</summary>
    private void FitPaperSchedule(IOptimizer<T, TInput, TOutput>? optimizer, long epochs, long stepsPerEpoch, long? maxSteps)
    {
        long steps = epochs > 0 && stepsPerEpoch > 0
            ? epochs > long.MaxValue / stepsPerEpoch ? long.MaxValue : epochs * stepsPerEpoch
            : 0;
        if (maxSteps is > 0 && (steps == 0 || maxSteps < steps)) steps = maxSteps.Value;
        if (optimizer is not GradientBasedOptimizerBase<T, TInput, TOutput> gradientOptimizer) return;
        OptionsForBuild(optimizer);
        gradientOptimizer.FitPaperScheduleToRun(steps);
    }

    private static long StepsPerEpoch(long samples, int batchSize)
        => samples <= 0 ? 0 : (samples + Math.Max(1, batchSize) - 1) / Math.Max(1, batchSize);

    private Action? _restoreFitnessCalculator;

    /// <summary>
    /// Makes the optimizer score with the calculator given to <see cref="ConfigureFitnessCalculator"/>, which wins over
    /// the one on its options, until the build ends.
    /// </summary>
    private void ApplyConfiguredFitnessCalculator(IOptimizer<T, TInput, TOutput> optimizer)
    {
        if (_trainingCore.FitnessCalculator is not { } calculator) return;
        if (UnwrapOptimizer(optimizer) is not { } scoring)
        {
            ReportUnusedFitnessCalculator($"{optimizer.GetType().Name} scores models by a rule of its own");
            return;
        }

        _restoreFitnessCalculator?.Invoke();
        _restoreFitnessCalculator = scoring.UseFitnessCalculator(calculator);
    }

    private static OptimizerBase<T, TInput, TOutput>? UnwrapOptimizer(IOptimizer<T, TInput, TOutput>? optimizer)
    {
        while (optimizer is DistributedTraining.IShardedOptimizer<T, TInput, TOutput> sharded) optimizer = sharded.WrappedOptimizer;
        return optimizer as OptimizerBase<T, TInput, TOutput>;
    }

    /// <summary>Says that a configured fitness calculator does not decide the best epoch, and what does.</summary>
    private void ReportUnusedFitnessCalculator(string rule, OptimizationAlgorithmOptions<T, TInput, TOutput>? options = null)
    {
        var calculator = _trainingCore.FitnessCalculator ?? (options ?? _optimizer?.GetOptions())?.FitnessCalculator;
        if (calculator is not null && calculator is not FitnessCalculators.DefaultFitnessCalculator<T, TInput, TOutput>)
            _trainingNotices.Add($"The configured {calculator.GetType().Name.Split('`')[0]} was not used: {rule}.");
    }

    /// <summary>
    /// Why the weights of the best epoch cannot be returned for the configured build, or null when they can.
    /// </summary>
    private string? NoBestEpochReason(OptimizationAlgorithmOptions<T, TInput, TOutput>? options, bool hasValidationData)
    {
        if (options is { RestoreBestModel: false }) return $"{nameof(options.RestoreBestModel)} is off.";
        if (_model is IOwnTrainingSetup<T> { HasValidationScore: false })
            return $"{ModelName(_model)} has no validation score that tells which epoch is best.";
        if (!hasValidationData) return "there was no validation data to compare the epochs on.";
        if (_configuredModelCompressionStrategy is ModelCompression.PruningCompressionStrategy<T>)
            return "the network was pruned while it trained, so earlier epochs are different networks.";
        if (_knowledgeDistillationOptions is not null && _knowledgeDistillationOptions.MultiTokenLookaheadSteps > 0)
            return "distillation trained extra heads that are not part of the returned model.";
        return null;
    }

    /// <summary>
    /// The end of each epoch, and of the run, for a loop that trains a model through its own <c>Train</c>: schedules, the
    /// best epoch, early stopping, callbacks and the monitor.
    /// </summary>
    private sealed class DirectTrainingRun
    {
        private readonly AiModelBuilder<T, TInput, TOutput> _builder;
        private readonly IFullModel<T, TInput, TOutput> _model;
        private readonly IOwnTrainingSetup<T> _trainee;
        private readonly OptimizerBase<T, TInput, TOutput>? _optimizer;
        private readonly OptimizationInputData<T, TInput, TOutput>? _evaluationData;
        private readonly Func<T>? _validationLoss;
        private readonly EpochProgressBridge? _epochBridge;
        private readonly string? _lastEpochReason;
        private readonly BestEpoch? _bestEpoch;
        private int _lastEpoch;

        /// <param name="builder">The builder whose result reports the run.</param>
        /// <param name="model">The model the build returns.</param>
        /// <param name="trainee">The same model, as the loop trains it.</param>
        /// <param name="optimizer">The optimizer whose options and fitness calculator score the epochs.</param>
        /// <param name="evaluationData">The splits to score with the optimizer's fitness calculator, or null.</param>
        /// <param name="epochBridge">Reports epochs to the callbacks and the monitor, or null without any.</param>
        /// <param name="validationLoss">
        /// The loss on held-out data, lower being better, for data the fitness calculator cannot score, such as the
        /// held-out nodes of one graph. It replaces <paramref name="evaluationData"/>.
        /// </param>
        public DirectTrainingRun(
            AiModelBuilder<T, TInput, TOutput> builder,
            IFullModel<T, TInput, TOutput> model,
            IOwnTrainingSetup<T> trainee,
            IOptimizer<T, TInput, TOutput>? optimizer,
            OptimizationInputData<T, TInput, TOutput>? evaluationData,
            EpochProgressBridge? epochBridge,
            Func<T>? validationLoss = null)
        {
            _builder = builder;
            _model = model;
            _trainee = trainee;
            _optimizer = optimizer as OptimizerBase<T, TInput, TOutput>;
            _evaluationData = evaluationData;
            _epochBridge = epochBridge;
            _validationLoss = validationLoss;
            if (validationLoss is not null)
                builder.ReportUnusedFitnessCalculator("this training compares its epochs by the loss on the held-out data", optimizer?.GetOptions());
            _lastEpochReason = _optimizer is null
                ? "its optimizer does not score epochs."
                : builder.NoBestEpochReason(
                    _optimizer.GetOptions(),
                    validationLoss is not null || evaluationData is not null && HasRows(evaluationData.XValidation));
            _bestEpoch = _lastEpochReason is null ? new BestEpoch(model) : null;
        }

        /// <summary>Ends an epoch.</summary>
        /// <param name="epoch">The epoch, counted from 0.</param>
        /// <param name="meanLoss">
        /// The mean of the epoch's batch losses, also what callbacks and the monitor get: a pass over the training data only
        /// to report a number would cost a good part of another epoch.
        /// </param>
        /// <returns>Whether training goes on.</returns>
        public bool EndEpoch(int epoch, T meanLoss)
        {
            _lastEpoch = epoch + 1;
            _trainee.EndTrainingEpoch(meanLoss);

            // The optimizer's own loop does not run here, so its scoring and early stopping are applied before a
            // callback can end the run on an epoch that was never compared.
            bool stop = _optimizer is not null && _trainee.HasValidationScore && Score(_optimizer, epoch);
            return (_epochBridge is null || _epochBridge.OnEpoch(epoch, meanLoss)) && !stop;
        }

        private bool Score(OptimizerBase<T, TInput, TOutput> optimizer, int epoch)
        {
            if (_validationLoss is not null)
            {
                if (_bestEpoch is null && !optimizer.GetOptions().UseEarlyStopping) return false;
                T loss = _validationLoss();
                _bestEpoch?.Offer(_lastEpoch, MathHelper.GetNumericOperations<T>().ToDouble(loss), _model);
                return OptimizerBase<T, TInput, TOutput>.RecordLossAndCheckEarlyStopping(optimizer, epoch, () => loss);
            }

            return _evaluationData is not null && optimizer.RecordEpochAndCheckEarlyStopping(
                epoch, _model, _evaluationData,
                _bestEpoch is null ? null : () => _bestEpoch.Keep(_lastEpoch, _model));
        }

        /// <summary>Leaves the model in the state of the epoch the build returns, and reports which one that is.</summary>
        public void Finish()
        {
            if (_bestEpoch is { Epoch: > 0 })
            {
                _bestEpoch.Restore(_lastEpoch);
                _builder._returnedEpoch = _bestEpoch.Epoch;
            }
            else if (_lastEpoch > 0)
            {
                _builder.ReportLastEpoch(_lastEpoch, _lastEpochReason ?? "no epoch had a finite validation score.");
            }
        }
    }

    /// <summary>The state of the epoch with the best validation score so far.</summary>
    private sealed class BestEpoch
    {
        private double _loss = double.PositiveInfinity;
        private ModelStateCopy _state;

        /// <param name="model">The model about to be trained.</param>
        /// <exception cref="InvalidOperationException">The model's state could not be put back after training.</exception>
        public BestEpoch(IFullModel<T, TInput, TOutput> model)
        {
            ModelStateCopy.EnsureRestorable(model);
            _state = new ModelStateCopy(model);
        }

        /// <summary>The best epoch, counted from 1, or 0 when no epoch had a finite score.</summary>
        public int Epoch { get; private set; }

        /// <summary>Keeps the state when <paramref name="loss"/> is the lowest so far.</summary>
        /// <param name="epoch">The epoch, counted from 1.</param>
        /// <param name="loss">Its validation loss.</param>
        /// <param name="model">The model as the epoch left it.</param>
        /// <param name="averaged">The averaged weights the loss was measured with, or null for the model's own.</param>
        public void Offer(int epoch, double loss, IFullModel<T, TInput, TOutput> model, VisionLanguage.EmaTeacher<T>? averaged = null)
        {
            if (double.IsNaN(loss) || double.IsInfinity(loss) || loss >= _loss) return;
            Keep(epoch, model, averaged);
            _loss = loss;
        }

        /// <summary>Keeps the state of an epoch the caller found to be the best so far.</summary>
        public void Keep(int epoch, IFullModel<T, TInput, TOutput> model, VisionLanguage.EmaTeacher<T>? averaged = null)
        {
            if (!ReferenceEquals(_state.Model, model)) _state = new ModelStateCopy(model);
            if (averaged is null)
            {
                _state.Capture();
            }
            else
            {
                averaged.Run(() =>
                {
                    _state.Capture();
                    return true;
                });
            }

            Epoch = epoch;
        }

        /// <summary>Puts the best epoch's state back unless the model still holds it.</summary>
        public void Restore(int lastEpoch)
        {
            if (Epoch > 0 && Epoch != lastEpoch) _state.Restore();
            _state = new ModelStateCopy(_state.Model);
        }
    }

    /// <summary>
    /// One copy of a model's whole state: not only the parameters, because running statistics change in training too.
    /// </summary>
    /// <remarks>
    /// A network's weights and buffers are written back into the live network, which rebuilds nothing. Any other model
    /// goes through its own saved form, inside an internal persistence scope: a copy for the best epoch is not a user
    /// save, so it does not need the ModelSave capability.
    /// </remarks>
    private sealed class ModelStateCopy
    {
        private readonly AiDotNet.Training.TrainedStateCopy<T>? _network;
        private byte[]? _saved;

        public ModelStateCopy(IFullModel<T, TInput, TOutput> model)
        {
            Model = model;
            if (model is NeuralNetworks.NeuralNetworkBase<T> network) _network = new AiDotNet.Training.TrainedStateCopy<T>(network);
        }

        public IFullModel<T, TInput, TOutput> Model { get; }

        /// <summary>Keeps the model's current state in place of the one kept before.</summary>
        public void Capture()
        {
            if (_network is not null)
            {
                _network.Capture();
                return;
            }

            _saved = null;
            _saved = Save(Model);
        }

        /// <summary>Puts the kept state back into the model.</summary>
        public void Restore()
        {
            if (_network is not null)
            {
                _network.Restore();
                return;
            }

            Load(Model, _saved ?? throw new InvalidOperationException("No state of the model was kept."));
        }

        /// <summary>Finds, before training, a model whose state could not be put back afterwards.</summary>
        /// <remarks>
        /// A model that is no network is tried on a copy, so the one to be trained stays as it is. Only a refusal counts:
        /// a model that cannot be saved or copied until it is trained says so with other errors.
        /// </remarks>
        /// <exception cref="InvalidOperationException">Such a part exists; the message names it and the ways out.</exception>
        public static void EnsureRestorable(IFullModel<T, TInput, TOutput> model)
        {
            if (model is NeuralNetworks.NeuralNetworkBase<T> network)
            {
                AiDotNet.Training.TrainedStateCopy<T>.EnsureRestorable(network);
                return;
            }

            // Building the copy must not use up the seeds of layers the model has yet to draw.
            var scope = NeuralNetworks.Layers.LayerInitializationSeedScope.CaptureScope();
            IFullModel<T, TInput, TOutput>? copy = null;
            try
            {
                copy = model.DeepCopy();
                Load(copy, Save(copy));
            }
            catch (Exception ex) when (ex is NotSupportedException or NotImplementedException)
            {
                throw AiDotNet.Training.TrainedStateCopy<T>.NotRestorable($"the state of {ModelName(model)}", ex);
            }
            catch (Exception ex)
            {
                Trace.TraceInformation($"[AiDotNet] {ModelName(model)} could not be tried before training: {ex.Message}");
            }
            finally
            {
                NeuralNetworks.Layers.LayerInitializationSeedScope.RestoreScope(scope);
                if (!ReferenceEquals(copy, model)) (copy as IDisposable)?.Dispose();
            }
        }

        private static byte[] Save(IFullModel<T, TInput, TOutput> model)
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                return model.Serialize();
            }
        }

        private static void Load(IFullModel<T, TInput, TOutput> model, byte[] state)
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                model.Deserialize(state);
            }
        }
    }
}
