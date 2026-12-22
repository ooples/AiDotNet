using System.Globalization;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.NeuralNetworks;

namespace AiDotNet;

// Searches that first train every trial a little and only the promising ones fully (ASHA, Hyperband). A trial's budget
// is its share of the epochs its optimizer is configured for.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private const string ResourceName = "resource";

    /// <summary>The epochs a budgeted search gives its trials, and the trained networks it may go on training.</summary>
    private sealed class TrialBudget
    {
        private readonly int _maxResource;
        private readonly List<(IReadOnlyDictionary<string, object> Values, TrialCheckpoint Trial)> _checkpoints = new();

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

        public void Keep(IReadOnlyDictionary<string, object> values, TrialCheckpoint checkpoint)
            => _checkpoints.Add((values, checkpoint));

        /// <summary>Takes the network that was trained longest with these settings, or <c>null</c>.</summary>
        public TrialCheckpoint? Take(IReadOnlyDictionary<string, object> values)
        {
            int resource = Resource(values);
            int longest = -1;
            for (int i = 0; i < _checkpoints.Count; i++)
            {
                var trial = _checkpoints[i].Trial;
                if (trial.Resource < resource && SameSettings(_checkpoints[i].Values, values)
                    && (longest < 0 || trial.Resource > _checkpoints[longest].Trial.Resource))
                {
                    longest = i;
                }
            }

            if (longest < 0) return null;
            var found = _checkpoints[longest].Trial;
            _checkpoints.RemoveAt(longest);
            return found;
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
            OptimizationResult<T, TInput, TOutput> result, int resource, int epochs, int configuredEpochs, bool stopped)
        {
            Model = model;
            Optimizer = optimizer;
            Result = result;
            Resource = resource;
            Epochs = epochs;
            ConfiguredEpochs = configuredEpochs;
            Stopped = stopped;
        }

        public IFullModel<T, TInput, TOutput> Model { get; }

        /// <summary>The optimizer with its state: moments, step count and learning rate schedule.</summary>
        public IOptimizer<T, TInput, TOutput> Optimizer { get; }

        public OptimizationResult<T, TInput, TOutput> Result { get; }

        public int Resource { get; }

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
    /// a smaller budget, with its weights and the optimizer's state, unless the options ask for a fresh start. Some
    /// training cannot be continued and always starts again: every fold of a cross-validation, training with row data,
    /// and an optimizer written outside this library.
    /// </summary>
    private double ScoreBudgetedTrial(
        TrialBudget budget, IReadOnlyDictionary<string, object> values,
        Func<IReadOnlyDictionary<string, object>, (IFullModel<T, TInput, TOutput>, IOptimizer<T, TInput, TOutput>)> install,
        ICrossValidator<T, TInput, TOutput>? validator, bool restart, SearchData data, TrialScoring scoring)
    {
        var checkpoint = validator is null && !restart ? budget.Take(values) : null;
        var (model, optimizer) = checkpoint is null ? install(values) : Reinstall(checkpoint);
        RequireEpochs(model, optimizer, data);
        var optimizerOptions = optimizer.GetOptions();
        int configured = checkpoint?.ConfiguredEpochs ?? optimizerOptions.MaxIterations;
        int epochs = budget.EpochsOf(values, configured);

        // The build's own epoch loop, or the optimizer's. MaxIterations stays the length of the whole run.
        var ownLoop = ShouldUseDirectSupervisedNeuralTraining(model) && data.Split.XTrain is Tensor<T> x
            && data.Split.YTrain is Tensor<T> y && model is NeuralNetworkBase<T> network
                ? (Network: network, X: x, Y: y)
                : ((NeuralNetworkBase<T> Network, Tensor<T> X, Tensor<T> Y)?)null;
        var pausable = optimizer is OptimizerBase<T, TInput, TOutput> { CanContinueRuns: true } own ? own : null;
        if (restart || validator is not null || data.RowData is not null || (ownLoop is null && pausable is null))
        {
            optimizerOptions.MaxIterations = epochs;
            return ScoreTrial((model, optimizer), validator, data, scoring);
        }

        bool stopped = checkpoint?.Stopped ?? false;
        int trainedEpochs = checkpoint?.Epochs ?? 0;
        var trained = checkpoint?.Result ?? Untested(model);
        if (!stopped && epochs > trainedEpochs)
        {
            if (checkpoint is null && model is IHyperparameterAware<T, TInput, TOutput> aware)
            {
                aware.ApplyOptimizerHyperparameters(optimizerOptions);
            }

            if (ownLoop is { } loop)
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
        if (!budget.IsFull(values))
        {
            budget.Keep(values, new TrialCheckpoint(
                model, optimizer, trained, TrialBudget.Resource(values), trainedEpochs, configured, stopped));
        }

        return score;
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
