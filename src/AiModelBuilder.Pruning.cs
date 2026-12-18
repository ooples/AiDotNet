using AiDotNet.ModelCompression;
using AiDotNet.NeuralNetworks;
using AiDotNet.Pruning;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Starts the structured pruning of a configured <see cref="PruningCompressionStrategy{T}"/> on the network about to
    /// train, or returns null when none is configured.
    /// </summary>
    /// <exception cref="NotSupportedException">Pruning is configured but the model is not a neural network.</exception>
    private NetworkPruningSchedule<T>? AttachConfiguredPruning(object? model)
    {
        if (_configuredModelCompressionStrategy is not PruningCompressionStrategy<T> pruning) return null;
        if (model is not NeuralNetworkBase<T> network)
            throw new NotSupportedException(
                $"{nameof(PruningCompressionStrategy<T>)} prunes neural networks while they train; " +
                $"{model?.GetType().Name ?? "no model"} is not one.");
        var schedule = pruning.CreateSchedule();
        schedule.Attach(network);
        return schedule;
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
