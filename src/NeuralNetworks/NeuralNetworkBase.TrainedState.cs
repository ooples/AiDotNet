using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Models;

namespace AiDotNet.NeuralNetworks;

public abstract partial class NeuralNetworkBase<T>
{
    /// <summary>
    /// Every layer this network owns: <see cref="Layers"/>, then those its members, attached heads and extra branches
    /// hold. A layer can come up more than once; the layers inside a layer are left to the caller.
    /// </summary>
    internal IEnumerable<ILayer<T>> TrainedStateLayers()
    {
        EnsureParametersReady();
        foreach (var layer in Layers)
        {
            if (layer is not null) yield return layer;
        }

        foreach (var group in CaptureAdditionalLayerGroups())
        {
            foreach (var layer in group.Get())
            {
                if (layer is not null) yield return layer;
            }
        }
    }

    /// <summary>The trainable tensors the network holds outside its layers.</summary>
    internal IEnumerable<Tensor<T>> TrainedStateTensors()
    {
        foreach (var tensor in GetExtraTrainableTensors())
        {
            if (tensor is { Length: > 0 }) yield return tensor;
        }
    }

    /// <summary>The components registered with the network, such as a nested model.</summary>
    internal IReadOnlyList<IParameterSource<T>> TrainedStateComponents()
    {
        _ = ParameterComponents;
        return _parameterRegistry.CurrentComponents;
    }

    /// <summary>The state the network declares beside its parameters.</summary>
    internal ModelStateRegistry<T> TrainedStateDeclarations => DeclaredState;

    /// <summary>
    /// What a network class from outside this library writes in its own <see cref="SerializeNetworkSpecificData"/>, or null
    /// when it has none. Such a class need not declare its state, so this is the only place a changed value shows up.
    /// </summary>
    internal byte[]? SaveUndeclaredState()
    {
        var writes = GetType().GetMethod(nameof(SerializeNetworkSpecificData),
            BindingFlags.Instance | BindingFlags.NonPublic, null, new[] { typeof(BinaryWriter) }, null);
        if (writes?.DeclaringType is not { } owner || !LayerCloning.IsDeclaredOutsideAiDotNet(owner)) return null;

        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        SerializeNetworkSpecificData(writer);
        writer.Flush();
        return stream.ToArray();
    }

    /// <summary>Puts back what <see cref="SaveUndeclaredState"/> returned, if it changed since.</summary>
    internal void RestoreUndeclaredState(byte[] kept)
    {
        if (SaveUndeclaredState() is { } current && current.AsSpan().SequenceEqual(kept)) return;
        using var stream = new MemoryStream(kept, writable: false);
        using var reader = new BinaryReader(stream);
        DeserializeNetworkSpecificData(reader);
    }

    /// <summary>Makes the weights writable, or says why they are not.</summary>
    internal void BeginTrainedStateRestore()
    {
        if (!SupportsParameterMutation && !SupportsTraining)
        {
            GuardParameterMutation();
            return;
        }

        EnsureStreamedWeightsWritable();
    }

    /// <summary>Drops the compiled plans and every cached form of the weights that were just written in place.</summary>
    internal void EndTrainedStateRestore() => InvalidateCachesAfterParameterWrite();
}
