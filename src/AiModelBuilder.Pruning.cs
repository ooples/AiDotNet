using AiDotNet.Interfaces;
using AiDotNet.ModelCompression;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Pruning;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Starts the structured pruning of a configured <see cref="PruningCompressionStrategy{T}"/> on the network about to
    /// train, or returns null when none is configured.
    /// </summary>
    /// <exception cref="NotSupportedException">Pruning is configured but the model is not a neural network.</exception>
    /// <param name="model">The model about to train.</param>
    /// <param name="optimizer">The optimizer training it; its best-epoch tracking restarts after the last pruning, so
    /// the best snapshot it keeps is a pruned one.</param>
    private NetworkPruningSchedule<T>? AttachConfiguredPruning(object? model, object? optimizer = null)
    {
        if (_configuredModelCompressionStrategy is not PruningCompressionStrategy<T> pruning) return null;
        if (model is not NeuralNetworkBase<T> network)
            throw new NotSupportedException(
                $"{nameof(PruningCompressionStrategy<T>)} prunes neural networks while they train; " +
                $"{model?.GetType().Name ?? "no model"} is not one.");
        var schedule = pruning.CreateSchedule();
        if (optimizer is OptimizerBase<T, TInput, TOutput> tracked) schedule.FinalPruningReached = tracked.RestartBestSolutionTracking;
        schedule.Attach(network);
        return schedule;
    }

    /// <summary>
    /// Ends the in-memory pruning and returns the model to build: the optimizer's best solution, which after the last
    /// pruning (best-epoch tracking restarted there) is the pruned network; when it is a separate copy, it loses the same
    /// zeroed channels. When the last pruning only happened now, no snapshot is pruned, so the trained network is built.
    /// </summary>
    private IFullModel<T, TInput, TOutput> FinishConfiguredPruning(NetworkPruningSchedule<T> schedule,
        IFullModel<T, TInput, TOutput> trained, IFullModel<T, TInput, TOutput>? best)
    {
        if (best is NeuralNetworkBase<T> snapshot && !ReferenceEquals(best, trained) && trained is NeuralNetworkBase<T> network)
            return schedule.Complete(network, snapshot) is null ? trained : best;
        CompleteConfiguredPruning(schedule, trained);
        return trained;
    }

    /// <summary>Ends a pruning <see cref="AttachConfiguredPruning"/> started: the prunings training did not reach happen,
    /// and zeroed channels are removed wherever the network can lose them.</summary>
    private static void CompleteConfiguredPruning(NetworkPruningSchedule<T>? schedule, object? trained)
    {
        if (schedule is null) return;
        if (trained is NeuralNetworkBase<T> network) schedule.Complete(network);
        else schedule.Detach();
    }
}
