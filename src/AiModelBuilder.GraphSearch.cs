using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Optimizers;

namespace AiDotNet;

/// <content>
/// The hyperparameter search of a build that trains on graphs.
/// </content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    // The name under which Hyperband and ASHA pass how long a trial may train.
    private const string TrialBudget = "resource";

    private IEnumerable<string> SearchedOptions
        => _hyperparameterOptimizer is null || _hyperparameterSearchSpace is not { } space
            ? []
            : space.Parameters.Keys.Select(MapHyperparameterToProperty);

    private bool SearchesTrainingLength => SearchedOptions.Contains(nameof(OptimizationAlgorithmOptions<T, TInput, TOutput>.MaxIterations));

    /// <summary>
    /// Trains the model once for each trial, always from the same weights and with the same split and batches, and leaves
    /// the best values on the optimizer's options with the model back at its first weights.
    /// </summary>
    /// <remarks>
    /// A trial is judged by its loss on the validation nodes or graphs, never by the test ones. An optimizer built to
    /// maximize gets the negative loss.
    /// </remarks>
    /// <returns>The search's result, or null when no search is configured.</returns>
    private HyperparameterOptimizationResult<T>? SearchGraphHyperparameters(GraphTraining training, GraphTrainingRecord record)
    {
        if (_hyperparameterOptimizer is not { } search || _hyperparameterSearchSpace is not { Parameters.Count: > 0 } space) return null;
        if (!training.Data.HasValidation)
        {
            throw new InvalidOperationException(
                $"{nameof(ConfigureHyperparameterOptimizer)} compares its trials on validation data, but no nodes or graphs are "
                + "held out for validation. Select some with ValMask, or leave the masks out to split at random.");
        }

        var options = training.Optimizer.GetOptions();
        var properties = space.Parameters.Keys.ToDictionary(name => name, name => SearchedProperty(training, name));
        var before = properties.Values.Distinct().ToDictionary(property => property, property => property.GetValue(options));
        void Set(Dictionary<string, object> values)
        {
            foreach (var original in before) original.Key.SetValue(options, original.Value);
            foreach (var value in values)
            {
                if (properties.TryGetValue(value.Key, out var property))
                    property.SetValue(options, ConvertHyperparameterValue(value.Value, property.PropertyType));
            }
        }

        // One prediction creates whatever the network only creates when it first sees data, so that every trial starts equal.
        training.ValidationLoss();
        byte[] firstWeights = SnapshotModelState(training.Model);
        byte[] firstRandomState;
        using (var state = new MemoryStream())
        {
            using var writer = new BinaryWriter(state);
            TrainingState<T>.Save(writer, training.Model, training.Optimizer);
            writer.Flush();
            firstRandomState = state.ToArray();
        }

        void Restart()
        {
            RestoreModelState(training.Model, firstWeights);
            using (var reader = new BinaryReader(new MemoryStream(firstRandomState))) TrainingState<T>.Load(reader, training.Model);
            training.Optimizer.Reset();
            if (training.Network is NeuralNetworkBase<T> network)
            {
                network.InvalidateLayerWeightCaches();
                InstallTrainingOptimizer(network, training.GradientOptimizer);
            }
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        bool maximizes = search is HyperparameterOptimizerBase<T, TInput, TOutput> { LooksForHighest: true };
        int notices = _trainingNotices.Count;
        int trial = 0;
        string? firstError = null;
        bool hasScore = false;
        T Objective(Dictionary<string, object> values)
        {
            int number = trial++;
            try
            {
                training.CancellationToken.ThrowIfCancellationRequested();
                Set(values);
                Restart();
                int epochs = training.Epochs(GraphBatchSize);
                if (values.TryGetValue(TrialBudget, out var budget) && !properties.ContainsKey(TrialBudget))
                    epochs = Math.Max(1, Math.Min(epochs, Convert.ToInt32(budget, System.Globalization.CultureInfo.InvariantCulture)));
                RunGraphEpochs(training, epochs, bridge: null, record: null);
                T loss = training.ValidationLoss();
                double value = numOps.ToDouble(loss);
                record.LogTrial(number, values, loss);
                // A trial that diverged is the worst one, not one without a score.
                if (double.IsNaN(value) || double.IsInfinity(value))
                {
                    firstError ??= $"The validation loss is {value}.";
                    loss = numOps.MaxValue;
                }
                else
                {
                    hasScore = true;
                }

                return maximizes ? numOps.Negate(loss) : loss;
            }
            catch (Exception ex)
            {
                firstError ??= ex.Message;
                throw;
            }
        }

        HyperparameterOptimizationResult<T> result;
        try
        {
            result = search.Optimize(Objective, space, _hyperparameterTrials);
            if (!hasScore) throw new InvalidOperationException("No trial has a finite validation loss.");
            // The caller gets validation losses, whichever direction the search looks in.
            if (maximizes) result = WithNegatedScores(result);
        }
        catch (Exception ex)
        {
            Set(new Dictionary<string, object>());
            training.CancellationToken.ThrowIfCancellationRequested();
            throw new InvalidOperationException(
                $"The hyperparameter search found no usable trial. {(firstError is null ? ex.Message : "The first failed trial: " + firstError)}", ex);
        }

        if (training.CancellationToken.IsCancellationRequested) Set(new Dictionary<string, object>());
        training.CancellationToken.ThrowIfCancellationRequested();
        // What the trials reported about their own length and epoch says nothing about the model that is returned.
        _trainingNotices.RemoveRange(notices, _trainingNotices.Count - notices);
        _returnedEpoch = null;
        if (result.BestParameters is not { } best) throw new InvalidOperationException("The hyperparameter search returned no best values.");
        Set(best);
        Restart();
        record.LogBest(result.BestTrial?.TrialNumber ?? 0, best.Where(value => properties.ContainsKey(value.Key)).ToDictionary(value => value.Key, value => value.Value));
        return result;
    }

    /// <summary>
    /// Copies a result with every score negated. The search optimizer keeps its own trials as it ranked them.
    /// </summary>
    private static HyperparameterOptimizationResult<T> WithNegatedScores(HyperparameterOptimizationResult<T> result)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var trials = result.AllTrials.ToDictionary(trial => trial, trial => trial.WithScores(ops.Negate));
        var best = result.BestTrial is null ? null
            : trials.TryGetValue(result.BestTrial, out var copy) ? copy : result.BestTrial.WithScores(ops.Negate);
        return new HyperparameterOptimizationResult<T>
        {
            BestTrial = best,
            AllTrials = result.AllTrials.Select(trial => trials[trial]).ToList(),
            BestParameters = result.BestParameters,
            BestObjectiveValue = best is null ? result.BestObjectiveValue : best.ObjectiveValue,
            SearchSpace = result.SearchSpace,
            TotalTrials = result.TotalTrials,
            CompletedTrials = result.CompletedTrials,
            PrunedTrials = result.PrunedTrials,
            FailedTrials = result.FailedTrials,
            TotalTime = result.TotalTime,
            StartTime = result.StartTime,
            EndTime = result.EndTime,
        };
    }

    // The option a name of the search space sets. A name that sets nothing would make all trials of it equal.
    private System.Reflection.PropertyInfo SearchedProperty(GraphTraining training, string name)
    {
        var options = training.Optimizer.GetOptions();
        string propertyName = MapHyperparameterToProperty(name);
        var property = options.GetType().GetProperties()
            .FirstOrDefault(candidate => string.Equals(candidate.Name, propertyName, StringComparison.OrdinalIgnoreCase) && candidate.CanWrite);
        if (property is null)
        {
            throw new NotSupportedException(
                $"The search space has '{name}', but {options.GetType().Name.Split('`')[0]} has no setting {propertyName}. On graphs "
                + "a search changes the optimizer's settings; the network is already built when it starts.");
        }

        if (propertyName == nameof(options.InitialLearningRate)
            && _optimizer is GradientBasedOptimizerBase<T, TInput, TOutput> { LearningRateScheduler: not null })
        {
            throw new NotSupportedException(
                $"The search space has '{name}', but the learning rate scheduler sets the learning rate, so it would have no effect. "
                + "Remove the scheduler or the name.");
        }

        if (propertyName == "BatchSize" && !training.Data.BatchesGraphs)
        {
            throw new NotSupportedException(
                $"The search space has '{name}', but the batch size counts whole graphs, and this build trains on one graph or on "
                + "batches of nodes. Remove the name.");
        }

        return property;
    }
}
