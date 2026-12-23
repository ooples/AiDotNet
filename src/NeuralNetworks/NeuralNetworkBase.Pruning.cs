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

    /// <summary>
    /// Gives the network back the channels structured pruning removed, with the weights of <paramref name="original"/>: a
    /// copy of it made before pruning. The layers stay the same objects.
    /// </summary>
    internal void RestorePrunedChannels(NeuralNetworkBase<T> original)
    {
        if (original is null) throw new ArgumentNullException(nameof(original));
        if (original.Layers.Count != Layers.Count)
            throw new ArgumentException($"The original has {original.Layers.Count} layers, not {Layers.Count}.", nameof(original));
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is AiDotNet.Pruning.IChannelPrunableLayer<T> pruned
                && original.Layers[i] is AiDotNet.Pruning.IChannelPrunableLayer<T> { PrunableChannels: > 0 } full)
            {
                pruned.RestoreChannels(full);
            }
            else if (Layers[i] is Layers.LayerBase<T> passing && original.Layers[i] is Layers.LayerBase<T> passingBefore)
            {
                // A layer between two pruned ones holds no weights, but declares the width that passes through it.
                passing.RestoreDeclaredShapes(passingBefore);
            }
        }

        InvalidateAfterPruning();
    }
}
