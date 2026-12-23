using System;
using System.Collections.Generic;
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

    /// <summary>Makes the weights writable, or says why they are not.</summary>
    internal void BeginTrainedStateRestore() => GuardParameterMutation();

    /// <summary>Drops the compiled plans and every cached form of the weights that were just written in place.</summary>
    internal void EndTrainedStateRestore() => InvalidateCachesAfterParameterWrite();
}
