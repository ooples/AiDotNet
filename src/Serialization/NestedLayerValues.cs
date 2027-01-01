using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Serialization;

/// <summary>What a saved layer needs to know about a layer it was constructed with.</summary>
internal interface INestedLayerState
{
    /// <summary>Whether this layer's state can be saved without its parameter values and read back.</summary>
    bool CanSaveWithoutValues { get; }

    /// <summary>
    /// Whether every parameter value of <paramref name="inner"/> is a part of this layer's parameter vector, so restoring
    /// that vector restores them.
    /// </summary>
    bool ParameterVectorIncludes(object inner);

    /// <summary>
    /// Whether the extra state saved after this layer's parameter vector holds every parameter value of
    /// <paramref name="inner"/>: the frozen layer under an adapter.
    /// </summary>
    bool ExtrasInclude(object inner);

    /// <summary>Writes what <c>Serialize</c> writes, except the parameter values.</summary>
    void SerializeWithoutValues(BinaryWriter writer);
}

/// <summary>
/// Describes a layer for a network's file, in which the layer's parameter vector follows its description.
/// </summary>
/// <remarks>
/// <see cref="LayerStateBag.FormatCloneObject"/> writes a layer that another one was constructed with together with its
/// values, because the description alone has to rebuild it. In a network's file those values follow anyway, so every level
/// of nesting repeated them. Inside <see cref="Describe{T}"/> a layer whose values follow is described without them. A
/// layer whose values do not (a frozen one, for example) keeps them, as does everything it was constructed with.
/// </remarks>
internal static class NestedLayerValues
{
    // The layer whose parameter vector is written after the description being made on this thread.
    [ThreadStatic] private static INestedLayerState? t_owner;

    /// <summary>The metadata of a layer whose parameter vector is saved with it.</summary>
    internal static Dictionary<string, string> Describe<T>(LayerBase<T> layer)
    {
        using (Follow(layer)) return layer.GetMetadata();
    }

    /// <summary>Whether the values of <paramref name="layer"/> follow the description being made.</summary>
    internal static bool AreSavedByOwner(object layer)
        => t_owner is { } owner && layer is INestedLayerState { CanSaveWithoutValues: true } 
            && (owner.ParameterVectorIncludes(layer) || owner.ExtrasInclude(layer));

    /// <summary>Until disposed, layers are described with their values.</summary>
    internal static Scope KeepValues() => Follow(null);

    private static Scope Follow(INestedLayerState? owner)
    {
        var scope = new Scope(t_owner);
        t_owner = owner is { CanSaveWithoutValues: true } ? owner : null;
        return scope;
    }

    internal readonly struct Scope : IDisposable
    {
        private readonly INestedLayerState? _previous;

        internal Scope(INestedLayerState? previous) => _previous = previous;

        public void Dispose() => t_owner = _previous;
    }
}
