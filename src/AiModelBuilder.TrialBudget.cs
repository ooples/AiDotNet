using System.Globalization;
using AiDotNet.CrossValidators;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.NeuralNetworks;

namespace AiDotNet;

// Searches that first train every trial a little and only the promising ones fully (ASHA, Hyperband). A trial's budget
// is its share of the epochs its optimizer is configured for.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private const string ResourceName = "resource";

    /// <summary>The epochs a budgeted search gives its trials, and the partly trained trials it may go on with.</summary>
    private sealed class TrialBudget
    {
        private readonly int _maxResource;
        private readonly List<(IReadOnlyDictionary<string, object> Values, object? State, int? Number)> _trained = new();

        private TrialBudget(int maxResource) => _maxResource = maxResource;

        /// <summary>The budget of a search that has one, or <c>null</c>.</summary>
        public static TrialBudget? For(
            IHyperparameterOptimizer<T, TInput, TOutput> search, HyperparameterSearchSpace searchSpace)
        {
            if ((search as HyperparameterOptimizerBase<T, TInput, TOutput>)?.MaxResource is not int maxResource) return null;
            if (searchSpace.Parameters.ContainsKey(ResourceName))
            {
                throw new ArgumentException(
                    $"{search.GetType().Name} sets '{ResourceName}' itself: the share of the epochs a trial gets. Give the " +
                    "search space another name.", nameof(searchSpace));
            }

            return new TrialBudget(maxResource);
        }

        public bool IsFull(IReadOnlyDictionary<string, object> values) => Resource(values) >= _maxResource;

        /// <summary>A trial's part of the configured epochs, and at least one.</summary>
        public int EpochsOf(IReadOnlyDictionary<string, object> values, int configuredEpochs)
            => Math.Max(1, (int)Math.Round(
                (double)configuredEpochs * Resource(values) / _maxResource, MidpointRounding.AwayFromZero));

        /// <summary>
        /// Remembers a trial that was trained in part: a <see cref="TrialCheckpoint"/>, the runs of its folds, or null
        /// when its training was not kept.
        /// </summary>
        /// <param name="number">Its number in the folder of the search, or null.</param>
        public void Keep(IReadOnlyDictionary<string, object> values, object? state, int? number)
        {
            if (!IsFull(values)) _trained.Add((values, state, number));
        }

        /// <summary>
        /// Remembers a trial whose score came from the folder of an interrupted search. Its training is read when the trial is
        /// promoted.
        /// </summary>
        /// <returns>The number of the trial this one went on with, whose training is no longer needed, or null.</returns>
        public int? KeepReplayed(IReadOnlyDictionary<string, object> values, SavedTrial trial)
        {
            Take(values, out object? _);
            int? before = TookNumber;
            Keep(values, trial, trial.Number);
            return before;
        }

        /// <summary>The last trial that was taken, when it was trained before the search was interrupted.</summary>
        public SavedTrial? TookSaved { get; private set; }

        /// <summary>The number of the last trial that was taken, or null.</summary>
        public int? TookNumber { get; private set; }

        /// <summary>Forgets the last trial that was taken, before a trial that takes none.</summary>
        public void TakeNone() => (TookSaved, TookNumber) = (null, null);

        /// <summary>Takes what was kept of the longest training with these settings.</summary>
        /// <returns>Whether a smaller budget trained these settings before.</returns>
        public bool Take<TState>(IReadOnlyDictionary<string, object> values, out TState? state) where TState : class
        {
            int resource = Resource(values);
            int longest = -1;
            for (int i = 0; i < _trained.Count; i++)
            {
                int trained = Resource(_trained[i].Values);
                if (trained < resource && SameSettings(_trained[i].Values, values)
                    && (longest < 0 || trained > Resource(_trained[longest].Values)))
                {
                    longest = i;
                }
            }

            object? kept = longest < 0 ? null : _trained[longest].State;
            state = kept as TState;
            TookSaved = kept as SavedTrial;
            TookNumber = longest < 0 ? null : _trained[longest].Number;
            if (longest >= 0) _trained.RemoveAt(longest);
            return longest >= 0;
        }

        public static int Resource(IReadOnlyDictionary<string, object> values)
            => values.TryGetValue(ResourceName, out object? resource)
                ? Convert.ToInt32(resource, CultureInfo.InvariantCulture)
                : throw new InvalidOperationException($"The search gave a trial no '{ResourceName}'.");

        private static bool SameSettings(IReadOnlyDictionary<string, object> first, IReadOnlyDictionary<string, object> second)
            => first.Count == second.Count && first.All(value => value.Key == ResourceName
                || (second.TryGetValue(value.Key, out object? other) && Equals(value.Value, other)));
    }

    /// <summary>A partly trained trial.</summary>
    private sealed class TrialCheckpoint
    {
        public TrialCheckpoint(
            IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer,
            OptimizationResult<T, TInput, TOutput> result, int epochs, int configuredEpochs, bool stopped,
            BestEpoch? best = null)
        {
            Best = best ?? new BestEpoch();
            Model = model;
            Optimizer = optimizer;
            Result = result;
            Epochs = epochs;
            ConfiguredEpochs = configuredEpochs;
            Stopped = stopped;
        }

        public IFullModel<T, TInput, TOutput> Model { get; }

        /// <summary>The optimizer with its state: moments, step count and learning rate schedule.</summary>
        public IOptimizer<T, TInput, TOutput> Optimizer { get; }

        public OptimizationResult<T, TInput, TOutput> Result { get; }

        public int Epochs { get; }

        public int ConfiguredEpochs { get; }

        /// <summary>The best epoch so far, when the build's own epoch loop trains the model.</summary>
        public BestEpoch Best { get; }

        /// <summary>Whether early stopping ended the training, so there is nothing left to train.</summary>
        public bool Stopped { get; }
    }

    private const string SharesEpochs = "This search gives each trial a share of the training epochs";

    private const string ComparesEpochs = "A pruner compares the trials after every training epoch";

    private void RequireEpochs(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, SearchData data, string reason)
    {
        bool ownTraining = UseDirectTrainingPath(model)
            || (data.RowData is { } rows && !(rows.QueryGroups is not null && TrainsInGroups(model)));
        if (!ownTraining && optimizer is IGradientBasedOptimizer<T, TInput, TOutput>) return;
        throw new NotSupportedException(
            $"{reason}, and {model.GetType().Name} is not trained in epochs here. Use grid, random or Bayesian search " +
            "without a pruner, or a model that a gradient-based optimizer trains.");
    }

    /// <summary>
    /// Trains a trial for its share of the epochs and scores it. A model goes on from where the same settings stopped at
    /// a smaller budget, with its weights and the optimizer's state, unless the options ask for a fresh start. Training
    /// that code outside this library runs cannot be paused; it starts again, and the build says so.
    /// </summary>
    private double ScoreBudgetedTrial(
        TrialBudget budget, IReadOnlyDictionary<string, object> values,
        Func<IReadOnlyDictionary<string, object>, (IFullModel<T, TInput, TOutput>, IOptimizer<T, TInput, TOutput>)> install,
        ICrossValidator<T, TInput, TOutput>? validator, bool restart, SearchData data, TrialScoring scoring,
        SearchJournal? journal, bool includeTrainingData)
    {
        budget.TakeNone();
        if (validator is not null && !restart)
        {
            return ScoreBudgetedFolds(budget, values, install, validator, data, scoring, journal, includeTrainingData);
        }

        TrialCheckpoint? checkpoint = null;
        bool trainedBefore = !restart && budget.Take(values, out checkpoint);
        var (model, optimizer) = checkpoint is null ? install(values) : Reinstall(checkpoint);
        string? lost = null;
        if (budget.TookSaved is { } saved && journal is not null)
        {
            var (built, builtOptimizer) = (model, optimizer);
            lost = saved.NotKept ?? journal.LoadTraining(saved.Number, reader =>
            {
                ApplyOptimizerSettings(built, builtOptimizer);
                checkpoint = LoadTrial(reader, built, builtOptimizer, data);
            });

            // A failed attempt leaves a model that is partly the saved one.
            if (lost is not null) checkpoint = null;
            (model, optimizer) = checkpoint is null ? install(values) : (checkpoint.Model, checkpoint.Optimizer);
        }

        RequireEpochs(model, optimizer, data, SharesEpochs);
        checkpoint ??= Untrained(model, optimizer);
        int epochs = budget.EpochsOf(values, checkpoint.ConfiguredEpochs);
        if (restart || !CanPause(checkpoint, data))
        {
            optimizer.GetOptions().MaxIterations = epochs;
            double restarted = ScoreTrial((model, optimizer), validator, data, scoring);
            if (restart) return restarted;
            if (trainedBefore) ReportRestartedTrial(values, NotPausable(optimizer));
            budget.Keep(values, state: null, journal?.Current);
            return restarted;
        }

        if (lost is not null) ReportRestartedTrial(values, TrainingLost + lost);
        var reached = TrainUntil(checkpoint, epochs, data);
        double score = ScoreOnValidationRows(reached.Model, reached.Result, data, scoring);
        budget.Keep(values, reached, journal?.Current);
        if (!budget.IsFull(values)) KeepTraining(journal, writer => SaveTrial(writer, reached, includeTrainingData));
        return score;
    }

    private static TrialCheckpoint Untrained(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer)
        => new(model, optimizer, Untested(model), epochs: 0, optimizer.GetOptions().MaxIterations, stopped: false);

    private static bool CannotTrainFurther(TrialCheckpoint trial, int epochs) => trial.Stopped || epochs <= trial.Epochs;

    /// <summary>The network and its rows when the build's own epoch loops train it, or <c>null</c> when the optimizer does.</summary>
    private (IOwnTrainingSetup<T> Network, Tensor<T> X, Tensor<T> Y)? OwnLoop(TrialCheckpoint trial, SearchData data)
        => (data.RowData?.QueryGroups is not null || ShouldUseDirectSupervisedNeuralTraining(trial.Model))
            && data.Split.XTrain is Tensor<T> x && data.Split.YTrain is Tensor<T> y
            && trial.Model is IOwnTrainingSetup<T> network
                ? (network, x, y)
                : null;

    private static OptimizerBase<T, TInput, TOutput>? PausableOptimizer(TrialCheckpoint trial, SearchData data)
        => data.RowData is null && trial.Optimizer is OptimizerBase<T, TInput, TOutput> { CanContinueRuns: true } own
            ? own
            : null;

    private bool CanPause(TrialCheckpoint trial, SearchData data)
        => OwnLoop(trial, data) is not null || PausableOptimizer(trial, data) is not null;

    /// <summary>
    /// Trains a trial that <see cref="CanPause"/> up to an epoch, from where it stopped. The optimizer's MaxIterations stays
    /// the length of the whole run, so that a trial trained in parts ends where one run ends.
    /// </summary>
    private TrialCheckpoint TrainUntil(TrialCheckpoint trial, int epochs, SearchData data)
    {
        if (CannotTrainFurther(trial, epochs)) return trial;
        var (model, optimizer) = (trial.Model, trial.Optimizer);
        if (trial.Epochs == 0) ApplyOptimizerSettings(model, optimizer);

        var trained = trial.Result;
        bool stopped = false;
        if (OwnLoop(trial, data) is { } loop)
        {
            if (data.RowData?.QueryGroups is { } groups && loop.Network is NeuralNetworkBase<T> grouped)
            {
                stopped = TrainInGroups(grouped, loop.X, loop.Y, groups, optimizer, epochs, trial.Epochs);
            }
            else
            {
                var part = new TrialLoop(trial.Best, pauses: epochs < trial.ConfiguredEpochs);
                trained = TrainTensorNeuralNetworkRows(
                    model, loop.Network, loop.X, loop.Y, epochs, epochBridge: null, optimizer, data.Split, _trainingSteps,
                    startEpoch: trial.Epochs, part);
                stopped = part.Stopped;
            }
        }
        else if (PausableOptimizer(trial, data) is { } pausable)
        {
            // Without the arena that other trials train in: its buffers are reused by the next training, and the
            // optimizer's state has to outlive this one.
            pausable.PauseAfterEpochs = epochs < trial.ConfiguredEpochs ? epochs : null;
            trained = OptimizeTrial(model, optimizer, data.Split);
            stopped = !pausable.IsPaused;
        }

        return new TrialCheckpoint(model, optimizer, trained, epochs, trial.ConfiguredEpochs, stopped, trial.Best);
    }

    private static void RequirePrunableSearch(
        IHyperparameterOptimizer<T, TInput, TOutput> search, HyperparameterSearchOptions<T, TInput, TOutput> options,
        TrialBudget? budget)
    {
        if (options.CrossValidator is not null)
        {
            throw new InvalidOperationException(
                $"{nameof(options.Pruner)} scores a trial on the validation rows after every epoch, which " +
                $"{nameof(options.CrossValidator)} replaces. Set one of them.");
        }

        if (budget is not null || search is PopulationBasedTrainingOptimizer<T, TInput, TOutput>)
        {
            throw new InvalidOperationException(
                $"{search.GetType().Name} stops weak trials itself, so it cannot be combined with {nameof(options.Pruner)}.");
        }

        if (search is not HyperparameterOptimizerBase<T, TInput, TOutput>)
        {
            throw new NotSupportedException(
                $"{search.GetType().Name} does not derive from HyperparameterOptimizerBase, so it cannot record a trial that " +
                $"{nameof(options.Pruner)} stopped.");
        }
    }

    /// <summary>
    /// Trains a trial one epoch at a time and scores it after each, until it is done or the pruner stops it.
    /// </summary>
    private double ScorePrunableTrial(
        ITrialPruner<T> pruner, IHyperparameterOptimizer<T, TInput, TOutput> search,
        (IFullModel<T, TInput, TOutput> Model, IOptimizer<T, TInput, TOutput> Optimizer) installed, SearchData data,
        TrialScoring scoring, List<double> epochScores, CancellationToken cancellationToken)
    {
        RequireEpochs(installed.Model, installed.Optimizer, data, ComparesEpochs);
        var record = RunningTrialOf(search);
        var trial = Untrained(installed.Model, installed.Optimizer);
        if (!CanPause(trial, data)) throw new NotSupportedException($"{NotPausable(trial.Optimizer)}, so it cannot be pruned.");

        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int epoch = trial.Epochs + 1;
            trial = TrainUntil(trial, epoch, data);
            double score = RequireRankable(ScoreOnValidationRows(trial.Model, trial.Result, data, scoring));
            epochScores.Add(score);
            bool prune = ReportEpoch(pruner, search, record, epoch, score, scoring);
            if (trial.Stopped || epoch >= trial.ConfiguredEpochs) return score;
            if (prune) throw new TrialPrunedException(epoch);
        }
    }

    private static HyperparameterTrial<T> RunningTrialOf(IHyperparameterOptimizer<T, TInput, TOutput> search)
        => (search as HyperparameterOptimizerBase<T, TInput, TOutput>)?.RunningTrial
            ?? throw new NotSupportedException(
                $"{search.GetType().Name} evaluates its trials without EvaluateTrialSafely of HyperparameterOptimizerBase, so " +
                "they cannot be pruned.");

    private static bool ReportEpoch(
        ITrialPruner<T> pruner, IHyperparameterOptimizer<T, TInput, TOutput> search, HyperparameterTrial<T> record, int epoch,
        double score, TrialScoring scoring)
    {
        record.ReportIntermediateValue(epoch, ScoreFor(search.Maximize, score, scoring));
        return pruner.ReportAndCheckPrune(record, epoch, ScoreFor(pruner.Maximize, score, scoring));
    }

    /// <summary>
    /// Tells the pruner the scores of a trial from the folder of an interrupted search, because it compares later trials
    /// with them.
    /// </summary>
    private static void ReplayEpochs(
        ITrialPruner<T> pruner, IHyperparameterOptimizer<T, TInput, TOutput> search, SearchJournal.Trial finished,
        TrialScoring scoring)
    {
        var record = RunningTrialOf(search);
        int epoch = 0;
        foreach (double score in finished.ReadEpochScores()) ReportEpoch(pruner, search, record, ++epoch, score, scoring);
    }

    private static void ApplyOptimizerSettings(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer)
    {
        if (model is IHyperparameterAware<T, TInput, TOutput> aware) aware.ApplyOptimizerHyperparameters(optimizer.GetOptions());
    }

    /// <summary>Scores a trial by cross-validation. Every fold goes on with its own model and its own optimizer.</summary>
    private double ScoreBudgetedFolds(
        TrialBudget budget, IReadOnlyDictionary<string, object> values,
        Func<IReadOnlyDictionary<string, object>, (IFullModel<T, TInput, TOutput>, IOptimizer<T, TInput, TOutput>)> install,
        ICrossValidator<T, TInput, TOutput> validator, SearchData data, TrialScoring scoring,
        SearchJournal? journal, bool includeTrainingData)
    {
        bool trainedBefore = budget.Take(values, out FoldRuns<T, TInput, TOutput>? kept);
        var (model, optimizer) = install(values);
        RequireEpochs(model, optimizer, data, SharesEpochs);
        var optimizerOptions = optimizer.GetOptions();
        int configured = optimizerOptions.MaxIterations;
        int epochs = budget.EpochsOf(values, configured);

        string? lost = null;
        FoldRuns<T, TInput, TOutput>? folds = null;
        if (optimizer is OptimizerBase<T, TInput, TOutput> { CanContinueRuns: true })
        {
            var template = CopyOptimizer(optimizer, model);
            OptimizerBase<T, TInput, TOutput> CreateFoldOptimizer(IFullModel<T, TInput, TOutput> foldModel)
                => (OptimizerBase<T, TInput, TOutput>)PrepareTrialOptimizer(CopyOptimizer(template, foldModel), foldModel);

            if (budget.TookSaved is { } saved && journal is not null)
            {
                lost = saved.NotKept ?? journal.LoadTraining(
                    saved.Number, reader => kept = LoadFolds(reader, model, CreateFoldOptimizer, data));
                if (lost is not null) kept = null;
            }

            folds = kept ?? new FoldRuns<T, TInput, TOutput>();
            folds.BeginStage(epochs < configured ? epochs : null, CreateFoldOptimizer);
        }

        // The folds above have optimizers of their own, for the whole run. This is for a validator that trains itself.
        optimizerOptions.MaxIterations = epochs;
        double score = ScoreFolds(validator, model, optimizer, data, scoring, folds);
        bool continues = folds is { Used: true };
        if (trainedBefore && !continues)
        {
            ReportRestartedTrial(values, folds is null
                ? NotPausable(optimizer)
                : $"{validator.GetType().Name} trains its folds in its own way, which cannot be paused");
        }
        else if (lost is not null)
        {
            ReportRestartedTrial(values, TrainingLost + lost);
        }

        budget.Keep(values, continues ? folds : null, journal?.Current);
        if (folds is not null && continues && !budget.IsFull(values))
        {
            KeepTraining(journal, writer => SaveFolds(writer, folds, includeTrainingData));
        }

        return score;
    }

    private const string TrainingLost = "the search was interrupted, and ";

    private static string NotPausable(IOptimizer<T, TInput, TOutput> optimizer)
        => $"{optimizer.GetType().Name} trains in an epoch loop of its own, which cannot be paused";

    private static void ReportRestartedTrial(IReadOnlyDictionary<string, object> values, string reason)
    {
        string settings = string.Join(", ", values.Where(value => value.Key != ResourceName).Select(
            value => string.Format(CultureInfo.InvariantCulture, "{0} = {1}", value.Key, value.Value)));
        string notice = $"The promoted trial with {settings} started again from the beginning: {reason}.";
        Console.WriteLine(notice);
        System.Diagnostics.Trace.TraceWarning("[AiDotNet] " + notice);
    }

    /// <summary>Puts a partly trained trial back in place.</summary>
    private (IFullModel<T, TInput, TOutput> Model, IOptimizer<T, TInput, TOutput> Optimizer) Reinstall(TrialCheckpoint trial)
    {
        if (_modelFactorySession is { } session) UseFactoryModel(session, trial.Model);
        else _model = trial.Model;
        if (_optimizer is not null) _optimizer = trial.Optimizer;
        return (trial.Model, trial.Optimizer);
    }
}
