using System.Collections;
using System.IO;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks;

/// <summary>Networks this network was given, such as a text encoder: which of them its own file covers.</summary>
public abstract partial class NeuralNetworkBase<T> : INestedWeightOwner
{
    bool INestedWeightOwner.HasWeights
        => Layers.Count > 0 || GetExtraTrainableLayers().Any(layer => layer is not null)
            || GetExtraTrainableTensors().Any() || NestedStateNames().Any();

    // Construction is checked separately. The fit seed is provenance rather than learned state.
    private IEnumerable<string> NestedStateNames() => DeclaredState.LiveStates()
        .Select(state => state.Name)
        .Where(name => name is not (ModelStateEnvelope.ConstructionEntry or nameof(UsedSeed)));

    // Per-instance RNG streams and construction sequence counters differ across independent copies
    // even when learned nested state is identical.
    private IEnumerable<string> NestedLearnedStateNames() => NestedStateNames()
        .Where(name => name is not ("NeuralNetworkBase._constructionSequence"
            or "NeuralNetworkBase._modelRandom"
            or "NeuralNetworkBase._drawnSeed"
            or "NeuralNetworkBase.LayerRandomSeeds"));

    internal bool HasSameNestedState(Stream first, Stream second)
    {
        foreach (var name in NestedLearnedStateNames())
        {
            var left = ModelStateEnvelope.FindEntry(first, name);
            var right = ModelStateEnvelope.FindEntry(second, name);
            if (left is null ? right is not null : right is null || !left.SequenceEqual(right)) return false;
        }
        return true;
    }

    bool INestedWeightOwner.SavesWeightsOf(object nested)
    {
        if (DeclaredState.LiveStates().Any(state => Holds(state.Object, nested))) return true;
        if (nested is not NeuralNetworkBase<T> network) return false;

        // Layer aliases alone do not save learned non-layer state, such as scene prototypes.
        if (network.NestedStateNames().Any()) return false;
        var saved = new HashSet<object>(TensorReferenceComparer<object>.Instance);
        foreach (var layer in Layers) AddWithSubLayers(layer, saved);
        foreach (var layer in GetExtraTrainableLayers()) if (layer is not null) AddWithSubLayers(layer, saved);
        foreach (var tensor in GetExtraTrainableTensors()) saved.Add(tensor);

        var own = network.Layers.Concat<object?>(network.GetExtraTrainableLayers()).Concat(network.GetExtraTrainableTensors())
            .Where(part => part is not null).ToList();
        return own.Count > 0 && own.All(part => part is not null && saved.Contains(part));

        static bool Holds(object? state, object model)
            => ReferenceEquals(state, model)
                || (state is IList list and not (Tensor<T> or Vector<T> or Matrix<T>) && list.Cast<object?>().Any(item => ReferenceEquals(item, model)));

        static void AddWithSubLayers(object layer, HashSet<object> found)
        {
            if (!found.Add(layer) || layer is not LayerBase<T> composite) return;
            foreach (var part in composite.GetSubLayers()) AddWithSubLayers(part, found);
        }
    }

    /// <summary>
    /// Runs after a load gave a network this one was built with other weights. Override it to drop or renew values that were
    /// computed with that network, such as the embeddings of the class names.
    /// </summary>
    private protected virtual void OnNestedWeightsLoaded()
    {
        InvalidateLayerWeightCaches();
    }
}
