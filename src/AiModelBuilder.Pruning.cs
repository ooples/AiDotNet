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
        if (PrunableNetwork(model) is not { } network)
            throw new NotSupportedException(
                $"{nameof(PruningCompressionStrategy<T>)} prunes neural networks while they train; " +
                $"{model?.GetType().Name ?? "no model"} is not one (or a data-parallel replica of one).");
        var schedule = pruning.CreateSchedule();
        if (UnwrapDataParallel(optimizer) is OptimizerBase<T, TInput, TOutput> tracked)
        {
            tracked.ClearBestSolutionRestart();
            schedule.FinalPruningReached = tracked.RestartBestSolutionTracking;
        }
        schedule.Attach(network);
        return schedule;
    }

    /// <summary>
    /// The network a pruning schedule follows: the model itself, or the network inside a <see cref="DistributedTraining.DDPModel{T, TInput, TOutput}"/>,
    /// which keeps a full replica (and re-reads its parameter layout when the count changes). Sharding wrappers split
    /// the parameters and are not unwrapped.
    /// </summary>
    private static NeuralNetworkBase<T>? PrunableNetwork(object? model)
    {
        for (int depth = 0; depth < 16 && model is DistributedTraining.DDPModel<T, TInput, TOutput> ddp; depth++)
            model = ddp.WrappedModel;
        return model as NeuralNetworkBase<T>;
    }

    /// <summary>The optimizer inside <see cref="DistributedTraining.DDPOptimizer{T, TInput, TOutput}"/> wrappers.</summary>
    private static object? UnwrapDataParallel(object? optimizer)
    {
        for (int depth = 0; depth < 16 && optimizer is DistributedTraining.DDPOptimizer<T, TInput, TOutput> ddp; depth++)
            optimizer = ddp.WrappedOptimizer;
        return optimizer;
    }

    /// <summary>
    /// Ends the in-memory pruning and returns the model to build: the optimizer's best solution, which after the last
    /// pruning (best-epoch tracking restarted there) is the pruned network; when it is a separate copy, it loses the same
    /// zeroed channels. When the last pruning only happened now, no snapshot is pruned, so the trained network is built.
    /// </summary>
    /// <exception cref="InvalidOperationException">Every step evaluated after the last pruning diverged (non-finite
    /// fitness), so no finite snapshot of the pruned network exists; the trained network is still completed (pruned and
    /// slimmed) and the schedule detached before this is thrown.</exception>
    private IFullModel<T, TInput, TOutput> FinishConfiguredPruning(NetworkPruningSchedule<T> schedule,
        IFullModel<T, TInput, TOutput> trained, IFullModel<T, TInput, TOutput>? best, object? optimizer = null)
    {
        if (UnwrapDataParallel(optimizer) is OptimizerBase<T, TInput, TOutput> { RestartRefusedNonFiniteCandidate: true })
        {
            // The recorded best is from before the last pruning (a different, wider network), and the steps after it
            // diverged: neither is a valid pruned result.
            CompleteConfiguredPruning(schedule, trained);
            throw new InvalidOperationException(
                "Training diverged (non-finite fitness) after the last structured pruning, so no finite snapshot of the "
                + "pruned network exists. Lower the learning rate or prune more gradually (more PruningIterations or "
                + "StepsBetweenPrunings).");
        }
        // A data-parallel result wraps its network: the same channels go from the network inside, and the wrapper is
        // returned as trained.
        if (best is { } bestModel && PrunableNetwork(bestModel) is { } snapshot && PrunableNetwork(trained) is { } network
            && !ReferenceEquals(snapshot, network))
            return schedule.Complete(network, snapshot) is null ? trained : bestModel;
        CompleteConfiguredPruning(schedule, trained);
        return trained;
    }

    /// <summary>Ends a pruning <see cref="AttachConfiguredPruning"/> started: the prunings training did not reach happen,
    /// and zeroed channels are removed wherever the network can lose them.</summary>
    private static void CompleteConfiguredPruning(NetworkPruningSchedule<T>? schedule, object? trained)
    {
        if (schedule is null) return;
        if (PrunableNetwork(trained) is { } network) schedule.Complete(network);
        else schedule.Detach();
    }
}
