using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.LoRA;

/// <summary>
/// The projections inside decoder blocks and grouped-query attention that can carry an adapter, under the names PEFT
/// gives them (<c>q_proj</c>, <c>k_proj</c>, <c>v_proj</c>, <c>o_proj</c>, <c>gate_proj</c>, <c>up_proj</c>, <c>down_proj</c>).
/// </summary>
internal static class LoRAAdapterSlots
{
    internal static readonly string[] AttentionModules = { "q_proj", "k_proj", "v_proj", "o_proj" };
    internal static readonly string[] FeedForwardModules = { "gate_proj", "up_proj", "down_proj" };

    private static readonly AttentionProjection[] AttentionProjections =
        { AttentionProjection.Query, AttentionProjection.Key, AttentionProjection.Value, AttentionProjection.Output };
    private static readonly FeedForwardProjection[] FeedForwardProjections =
        { FeedForwardProjection.Gate, FeedForwardProjection.Up, FeedForwardProjection.Down };

    /// <summary>One projection: its PEFT name, the layer there now, and how to put another one in its place.</summary>
    internal readonly struct Slot<T>
    {
        internal Slot(string module, Func<LayerBase<T>> get, Action<LayerBase<T>> replace)
        {
            Module = module;
            Get = get;
            Replace = replace;
        }

        internal string Module { get; }
        internal Func<LayerBase<T>> Get { get; }
        internal Action<LayerBase<T>> Replace { get; }
    }

    /// <summary>The projections inside <paramref name="layer"/>; empty for any layer but the two kinds above.</summary>
    internal static IEnumerable<Slot<T>> In<T>(ILayer<T> layer)
    {
        if (layer is GroupedQueryAttentionLayer<T> attention)
        {
            for (int i = 0; i < AttentionProjections.Length; i++)
            {
                var projection = AttentionProjections[i];
                yield return new Slot<T>(AttentionModules[i], () => attention.GetProjection(projection), l => attention.ReplaceProjection(projection, l));
            }
        }
        else if (layer is PreLNTransformerBlock<T> block)
        {
            foreach (var slot in In(block.AttentionLayer)) yield return slot;
            for (int i = 0; i < FeedForwardProjections.Length; i++)
            {
                var projection = FeedForwardProjections[i];
                if (projection == FeedForwardProjection.Gate && !block.IsGated) continue;
                yield return new Slot<T>(FeedForwardModules[i], () => block.GetProjection(projection), l => block.ReplaceProjection(projection, l));
            }
        }
    }

    /// <summary>Freezes the weights of <paramref name="layer"/> and everything inside it, except what its adapters learn.</summary>
    internal static void FreezeAllButAdapters<T>(LayerBase<T> layer)
    {
        if (layer is ILoRAAdapter<T> adapter)
        {
            (adapter.BaseLayer as LayerBase<T>)?.SetAllParametersFrozen(true);
            return;
        }

        layer.SetOwnParametersFrozen(true);
        foreach (var child in layer.GetSubLayers())
            if (child is LayerBase<T> inside) FreezeAllButAdapters(inside);
    }

    /// <summary>True when <paramref name="layer"/> has an adapter on one of its projections.</summary>
    internal static bool HasAdapters<T>(ILayer<T> layer) => layer switch
    {
        GroupedQueryAttentionLayer<T> attention => attention.HasReplacedProjections,
        PreLNTransformerBlock<T> block => block.HasReplacedProjections,
        _ => false
    };
}
