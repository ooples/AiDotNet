using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.NeuralNetworks;

// Training only the last layer of a network that starts from published or otherwise pretrained weights. It works through
// the parameter selection every training path already asks for, so no network needs code of its own.
public abstract partial class NeuralNetworkBase<T>
{
    private TrainedLayerScope _trainedLayers = TrainedLayerScope.AllLayers;

    /// <summary>Whether training changes the last layer only.</summary>
    internal bool TrainsLastLayerOnly => _trainedLayers == TrainedLayerScope.LastLayer;

    /// <summary>Chooses which layers training changes, from the next step on.</summary>
    /// <param name="scope">The layers to train.</param>
    /// <exception cref="NotSupportedException">
    /// The network keeps weights outside its list of layers, so its last layer is not known, or it trains by a rule of its
    /// own, which may change any of its weights.
    /// </exception>
    internal void SetTrainedLayers(TrainedLayerScope scope)
    {
        if (scope == TrainedLayerScope.LastLayer
            && (GetExtraTrainableLayers().Any(layer => layer is not null) || GetExtraTrainableTensors().Any()))
        {
            throw new NotSupportedException(
                $"{GetType().Name} keeps weights outside its list of layers, so it is not known which layer is its last. " +
                $"Train it with {nameof(TrainedLayerScope)}.{nameof(TrainedLayerScope.AllLayers)}.");
        }

        if (scope == TrainedLayerScope.LastLayer && (MayTrainAnotherObjective || HasOwnTrainStep && !OwnTrainStepKeepsSelection))
        {
            throw new NotSupportedException(
                $"{GetType().Name} trains by a rule of its own, which cannot be limited to its last layer. " +
                $"Train it with {nameof(TrainedLayerScope)}.{nameof(TrainedLayerScope.AllLayers)}.");
        }

        if (scope != _trainedLayers)
        {
            _trainedLayers = scope;
            // A compiled plan updates the weights it was built for.
            Training.CompiledTapeTrainingStep<T>.Invalidate(this);
            RestartFusedSessions(disabled: FusedTrainingDisabledByConfiguration);
        }

        _keepsPublishedLayers = scope == TrainedLayerScope.LastLayer;
        KeepUntrainedLayersInInference();
    }

    /// <summary>
    /// Whether the step a model reports with <see cref="TrainTakesOwnStep"/> only prepares its batch and then takes the
    /// standard step, which updates the selected weights only.
    /// </summary>
    private protected virtual bool OwnTrainStepKeepsSelection => false;

    /// <summary>Marks the layers that are not trained, also those a lazy network built since the last call.</summary>
    private void KeepUntrainedLayersInInference()
    {
        var last = TrainsLastLayerOnly ? LastLayerWithParameters() : null;
        foreach (var layer in _layers)
            (layer as LayerBase<T>)?.KeepInInference(last is not null && !ReferenceEquals(layer, last));
    }

    /// <summary>The last layer with weights, or the last one at all while no layer has any, or null without layers.</summary>
    internal ILayer<T>? LastLayer => LastLayerWithParameters() ?? _layers.LastOrDefault();

    private ILayer<T>? LastLayerWithParameters()
    {
        for (int i = _layers.Count - 1; i >= 0; i--)
        {
            // Counting creates the weights of a layer whose shape is known, but which has seen no input yet.
            if (_layers[i] is LayerBase<T> { IsShapeResolved: true, ParameterCount: 0 }) continue;
            if (ParametersOf(_layers[i]).Count > 0) return _layers[i];
        }

        return null;
    }

    private static HashSet<Tensor<T>> ParametersOf(ILayer<T> layer)
    {
        var parameters = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        Training.TapeTrainingStep<T>.CollectLayerParameters(layer, [], parameters);
        return parameters;
    }

    /// <summary>The network's own selection, narrowed to the last layer when only that is trained.</summary>
    private IReadOnlyList<Tensor<T>> SelectTrainedParameters(IReadOnlyList<Tensor<T>> parameters)
    {
        var selected = SelectTrainableParametersForTraining(parameters);
        if (!TrainsLastLayerOnly || LastLayerWithParameters() is not { } last) return selected;
        var trained = ParametersOf(last);
        return selected.Where(trained.Contains).ToList();
    }
}
