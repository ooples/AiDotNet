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
        private readonly List<(IReadOnlyDictionary<string, object> Values, object? State)> _trained = new();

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
        public void Keep(IReadOnlyDictionary<string, object> values, object? state)
        {
            if (!IsFull(values)) _trained.Add((values, state));
        }

        /// <summary>
        /// Remembers a trial whose score came from the folder of an interrupted search, which holds no training to go on
        /// with.
        /// </summary>
        public void KeepReplayed(IReadOnlyDictionary<string, object> values)
        {
            Take(values, out object? _);
            if (!IsFull(values)) _trained.Add((values, Interrupted));
        }

        /// <summary>Whether the last trial that was taken had been trained before the search was interrupted.</summary>
        public bool TookInterrupted { get; private set; }

        private static readonly object Interrupted = new();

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
            TookInterrupted = ReferenceEquals(kept, Interrupted);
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
            OptimizationResult<T, TInput, TOutput> result, int epochs, int configuredEpochs, bool stopped)
        {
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

        /// <summary>Whether early stopping ended the training, so there is nothing left to train.</summary>
        public bool Stopped { get; }
    }

    private void RequireEpochs(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, SearchData data)
    {
        bool ownTraining = UseDirectTrainingPath(model)
            || (data.RowData is { } rows && !(rows.QueryGroups is not null && TrainsInGroups(model)));
        if (!ownTraining && optimizer is IGradientBasedOptimizer<T, TInput, TOutput>) return;
        throw new NotSupportedException(
            $"This search gives each trial a share of the training epochs, and {model.GetType().Name} is not trained in " +
            "epochs here. Use grid, random or Bayesian search, or a model that a gradient-based optimizer trains.");
    }

    /// <summary>
    /// Trains a trial for its share of the epochs and scores it. A model goes on from where the same settings stopped at
    /// a smaller budget, with its weights and the optimizer's state, unless the options ask for a fresh start. Training
    /// that code outside this library runs cannot be paused; it starts again, and the build says so.
    /// </summary>
    private double ScoreBudgetedTrial(
        TrialBudget budget, IReadOnlyDictionary<string, object> values,
        Func<IReadOnlyDictionary<string, object>, (IFullModel<T, TInput, TOutput>, IOptimizer<T, TInput, TOutput>)> install,
        ICrossValidator<T, TInput, TOutput>? validator, bool restart, SearchData data, TrialScoring scoring)
    {
        if (validator is not null && !restart)
        {
            return ScoreBudgetedFolds(budget, values, install, validator, data, scoring);
        }

        TrialCheckpoint? checkpoint = null;
        bool trainedBefore = !restart && budget.Take(values, out checkpoint);
        var (model, optimizer) = checkpoint is null ? install(values) : Reinstall(checkpoint);
        RequireEpochs(model, optimizer, data);
        var optimizerOptions = optimizer.GetOptions();
        int configured = checkpoint?.ConfiguredEpochs ?? optimizerOptions.MaxIterations;
        int epochs = budget.EpochsOf(values, configured);

        // The build's own epoch loops, or the optimizer's. MaxIterations stays the length of the whole run.
        var groups = data.RowData?.QueryGroups;
        var ownLoop = (groups is not null || ShouldUseDirectSupervisedNeuralTraining(model))
            && data.Split.XTrain is Tensor<T> x && data.Split.YTrain is Tensor<T> y && model is NeuralNetworkBase<T> network
                ? (Network: network, X: x, Y: y)
                : ((NeuralNetworkBase<T> Network, Tensor<T> X, Tensor<T> Y)?)null;
        var pausable = data.RowData is null && optimizer is OptimizerBase<T, TInput, TOutput> { CanContinueRuns: true } own
            ? own
            : null;
        if (restart || (ownLoop is null && pausable is null))
        {
            optimizerOptions.MaxIterations = epochs;
            double restarted = ScoreTrial((model, optimizer), validator, data, scoring);
            if (restart) return restarted;
            if (trainedBefore) ReportRestartedTrial(values, NotPausable(optimizer));
            budget.Keep(values, state: null);
            return restarted;
        }

        if (trainedBefore && budget.TookInterrupted) ReportRestartedTrial(values, TrainingLost);
        bool stopped = checkpoint?.Stopped ?? false;
        int trainedEpochs = checkpoint?.Epochs ?? 0;
        var trained = checkpoint?.Result ?? Untested(model);
        if (!stopped && epochs > trainedEpochs)
        {
            if (checkpoint is null && model is IHyperparameterAware<T, TInput, TOutput> aware)
            {
                aware.ApplyOptimizerHyperparameters(optimizerOptions);
            }

            if (ownLoop is { } grouped && groups is not null)
            {
                stopped = TrainInGroups(grouped.Network, grouped.X, grouped.Y, groups, optimizer, epochs, trainedEpochs);
            }
            else if (ownLoop is { } loop)
            {
                int iterations = TrainTensorNeuralNetworkRows(
                    model, loop.Network, loop.X, loop.Y, epochs, epochBridge: null, optimizer, data.Split,
                    startEpoch: trainedEpochs).Iterations;
                int rows = loop.X.Shape[0];
                int batchSize = Math.Min(
                    Math.Max(1, ResolveConfiguredDirectBatchSize(defaultBatchSize: 32)), Math.Max(1, rows));
                stopped = iterations < (epochs - trainedEpochs) * ((rows + batchSize - 1) / batchSize);
            }
            else if (pausable is not null)
            {
                // Without the arena that other trials train in: its buffers are reused by the next training, and the
                // optimizer's state has to outlive this one.
                pausable.PauseAfterEpochs = epochs < configured ? epochs : null;
                trained = optimizer.Optimize(data.Split);
                stopped = !pausable.IsPaused;
            }

            trainedEpochs = epochs;
        }

        double score = ScoreOnValidationRows(model, trained, data, scoring);
        budget.Keep(values, new TrialCheckpoint(model, optimizer, trained, trainedEpochs, configured, stopped));
        return score;
    }

    /// <summary>Scores a trial by cross-validation. Every fold goes on with its own model and its own optimizer.</summary>
    private double ScoreBudgetedFolds(
        TrialBudget budget, IReadOnlyDictionary<string, object> values,
        Func<IReadOnlyDictionary<string, object>, (IFullModel<T, TInput, TOutput>, IOptimizer<T, TInput, TOutput>)> install,
        ICrossValidator<T, TInput, TOutput> validator, SearchData data, TrialScoring scoring)
    {
        bool trainedBefore = budget.Take(values, out FoldRuns<T, TInput, TOutput>? kept);
        var (model, optimizer) = install(values);
        RequireEpochs(model, optimizer, data);
        var optimizerOptions = optimizer.GetOptions();
        int configured = optimizerOptions.MaxIterations;
        int epochs = budget.EpochsOf(values, configured);

        FoldRuns<T, TInput, TOutput>? folds = null;
        if (optimizer is OptimizerBase<T, TInput, TOutput> { CanContinueRuns: true })
        {
            var template = CopyOptimizer(optimizer, model);
            folds = kept ?? new FoldRuns<T, TInput, TOutput>();
            folds.BeginStage(
                epochs < configured ? epochs : null,
                foldModel => (OptimizerBase<T, TInput, TOutput>)PrepareTrialOptimizer(
                    CopyOptimizer(template, foldModel), foldModel));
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
        else if (trainedBefore && budget.TookInterrupted)
        {
            ReportRestartedTrial(values, TrainingLost);
        }

        budget.Keep(values, continues ? folds : null);
        return score;
    }

    private const string TrainingLost = "the search was interrupted, and its folder holds the scores but not the training";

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
