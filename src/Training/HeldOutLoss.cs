using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>The training loss of predictions on data the model does not train on.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class HeldOutLoss<T>
{
    /// <summary>
    /// Scores the same shapes training does, so class-index targets and one-hot targets both work and a batch of rows is
    /// a mean of its rows' losses.
    /// </summary>
    /// <param name="loss">The loss training minimizes.</param>
    /// <param name="network">The network that made the predictions, or null for another model.</param>
    /// <param name="predicted">The predictions.</param>
    /// <param name="target">The targets.</param>
    public static T Of(ILossFunction<T> loss, NeuralNetworkBase<T>? network, Tensor<T> predicted, Tensor<T> target)
    {
        if (network is not null) target = network.AlignTargetToOutputShape(predicted, target);

        // A loss that keeps no device result between calls has results that belong to this call alone, and they are
        // freed. Any other may cache one, so it runs with every scope suspended and nothing it keeps is freed.
        if (loss is LossFunctionBase<T> { KeepsResultsBetweenCalls: false })
        {
            using var scope = TensorScope.Begin();
            return loss.ComputeTapeLoss(predicted, target).Data.Span[0];
        }

        using (TensorScope.Suspend())
            return loss.ComputeTapeLoss(predicted, target).Data.Span[0];
    }
}
