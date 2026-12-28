using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Optimizers;

/// <summary>
/// The RMSProp of the networks Google trained with TensorFlow 1's <c>tf.train.RMSPropOptimizer</c> (MobileNetV2 and V3,
/// EfficientNet).
/// </summary>
internal static class TensorFlowRmsProp
{
    /// <summary>
    /// Builds the declared recipe of <paramref name="model"/> with that optimizer's formula: the mean of the squared
    /// gradients starts at 1 and the epsilon sits inside the root.
    /// </summary>
    /// <remarks>
    /// Started at 0, the first steps divide by a near-zero root and move every weight by about three times the rate, which the
    /// papers' rates do not survive. The weight decay is an L2 term in the loss, added before the gradients are computed, so a
    /// clip bounds the decay too: TensorFlow's order, not the PyTorch default.
    /// </remarks>
    internal static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateFor<T>(IFullModel<T, Tensor<T>, Tensor<T>> model, bool allowOtherRecipes = false)
    {
        var optimizer = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(model)
            ?? throw new InvalidOperationException($"{model.GetType().Name} declares no paper recipe.");
        if (optimizer.GetOptions() is not RootMeanSquarePropagationOptimizerOptions<T, Tensor<T>, Tensor<T>> options)
        {
            // A derived network can select a different optimizer through a variant.
            if (allowOtherRecipes) return optimizer;
            throw new InvalidOperationException($"{model.GetType().Name} does not declare RMSProp.");
        }
        options.InitialMeanSquare = 1.0;
        options.EpsilonInsideRoot = true;
        options.RegularizationOrder = RegularizationOrder.RegularizeThenClip;
        return optimizer;
    }
}
