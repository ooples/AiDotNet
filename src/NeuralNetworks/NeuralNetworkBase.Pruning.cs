namespace AiDotNet.NeuralNetworks;

public abstract partial class NeuralNetworkBase<T>
{
    /// <summary>
    /// The structured pruning following this network's training, or null. Set by
    /// <see cref="AiDotNet.Pruning.NetworkPruningSchedule{T}.Attach"/>: it then sees every published gradient and every optimizer
    /// step, on every training path (in memory, streaming, accumulated and distillation steps).
    /// </summary>
    internal AiDotNet.Pruning.NetworkPruningSchedule<T>? PruningSchedule { get; set; }

    /// <summary>Whether <see cref="Layers"/> is this network's literal execution chain, so channels a layer makes are the
    /// channels the next layer reads.</summary>
    internal bool IsLiteralLayerChain => SupportsSequentialActivationFold;

    /// <summary>Refreshes what the network derives from its layers' shapes after pruning removed channels.</summary>
    internal void InvalidateAfterPruning() => InvalidateParameterCountCache();
}
