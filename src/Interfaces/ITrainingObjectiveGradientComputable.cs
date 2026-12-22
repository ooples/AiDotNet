using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;

namespace AiDotNet.Interfaces;

/// <summary>
/// A model whose training objective is not the prediction loss that
/// <see cref="IGradientComputable{T, TInput, TOutput}.ComputeGradients"/> differentiates.
/// </summary>
/// <typeparam name="T">The model's numeric type.</typeparam>
/// <remarks>
/// <c>ComputeGradients</c> is the deterministic gradient of <c>loss(Predict(input), target)</c>. A variational
/// autoencoder trains on more than that: a reparameterized posterior sample decoded, plus a KL term that reaches the
/// log-variance weights the prediction never reads. A trainer that steps such a model from per-sample gradients asks
/// for this gradient instead, so it optimizes what the model's own <c>Train</c> optimizes.
/// </remarks>
internal interface ITrainingObjectiveGradientComputable<T>
{
    /// <summary>
    /// Returns the gradient of the model's training objective at its current parameters, flattened in the order
    /// <c>GetParameters</c> uses. Parameters are not updated; a stochastic objective draws from the model's generator.
    /// </summary>
    /// <param name="input">The training input.</param>
    /// <param name="target">The training target.</param>
    /// <param name="lossFunction">The reconstruction loss inside the objective.</param>
    Vector<T> ComputeTrainingObjectiveGradients(Tensor<T> input, Tensor<T> target, ILossFunction<T> lossFunction);
}
