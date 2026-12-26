using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet;

// Which layers a build trains: OptimizationAlgorithmOptions.TrainedLayers.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Tells the network which layers this build trains. Without a choice it is every layer, also when an earlier build of
    /// the same network trained only the last.
    /// </summary>
    /// <param name="model">The model to train, or null while AutoML has yet to choose it.</param>
    /// <param name="optimizer">The optimizer whose options hold the choice.</param>
    /// <exception cref="NotSupportedException">This training cannot leave layers as they are.</exception>
    private void ApplyTrainedLayers(IFullModel<T, TInput, TOutput>? model, IOptimizer<T, TInput, TOutput>? optimizer)
    {
        if (model is null) return;
        var options = optimizer?.GetOptions();
        var scope = options?.TrainedLayers ?? TrainedLayerScope.AllLayers;
        var network = model as NeuralNetworks.NeuralNetworkBase<T>;
        if (scope == TrainedLayerScope.AllLayers)
        {
            if (network is { TrainsLastLayerOnly: true }) network.SetTrainedLayers(scope);
            return;
        }

        string setting = $"{nameof(options.TrainedLayers)} = {nameof(TrainedLayerScope)}.{scope}";
        if (network is null)
            throw new NotSupportedException($"{setting} needs a neural network, and {ModelName(model)} is none.");
        if (UnwrapOptimizer(optimizer) is not Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput>)
            throw new NotSupportedException($"{setting} needs an optimizer that follows gradients, and {optimizer?.GetType().Name} is none.");
        if (_knowledgeDistillationOptions is not null)
            throw new NotSupportedException($"{setting} cannot be combined with {nameof(ConfigureKnowledgeDistillation)}, which trains every layer.");
        network.SetTrainedLayers(scope);
    }

    /// <summary>
    /// Chooses the trained layers again right before training. Layers that are sized by their first input get that input
    /// first, because an unsized last layer cannot be told from one without weights.
    /// </summary>
    private void ApplyTrainedLayersBeforeTraining(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, TInput trainingInputs)
    {
        if (optimizer.GetOptions()?.TrainedLayers == TrainedLayerScope.LastLayer
            && model is NeuralNetworks.NeuralNetworkBase<T>)
        {
            model.Predict(InputHelper<T, TInput>.GetBatch(trainingInputs, [0]));
        }

        ApplyTrainedLayers(model, optimizer);
    }
}
