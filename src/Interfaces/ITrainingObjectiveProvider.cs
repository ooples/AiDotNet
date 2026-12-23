using AiDotNet.Enums;
using AiDotNet.Tensors;

namespace AiDotNet.Interfaces;

/// <summary>
/// Describes and evaluates the mathematical objective optimized by a model whose
/// training contract is not ordinary supervised prediction against a supplied target.
/// </summary>
/// <typeparam name="T">The model's numeric type.</typeparam>
/// <remarks>
/// The contract is deliberately model-agnostic. Test generation, trainers, and
/// diagnostics can ask the model for its real target and scalar objective without
/// model-name allowlists or a second catalogue of paper-specific loss formulas.
/// Implementations must be deterministic and must not update parameters.
/// </remarks>
internal interface ITrainingObjectiveProvider<T>
{
    /// <summary>Gets the kind of objective optimized by the model.</summary>
    TrainingObjectiveKind TrainingObjectiveKind { get; }

    /// <summary>
    /// Resolves the target consumed by the model's real training algorithm.
    /// </summary>
    /// <param name="input">The training input.</param>
    /// <param name="proposedTarget">
    /// A caller-supplied supervised target. Unsupervised learners may replace it with
    /// the input or another target derived from the input.
    /// </param>
    /// <returns>The target to train on. Callers keep it for every later step, so call this outside any step
    /// <c>TensorArena</c>: a target built from engine ops there is a buffer the arena reissues.</returns>
    Tensor<T> ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget);

    /// <summary>
    /// Evaluates the scalar objective whose improvement constitutes successful training.
    /// </summary>
    /// <param name="input">The objective input.</param>
    /// <param name="target">The target returned by <see cref="ResolveTrainingTarget"/>.</param>
    T EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target);
}

/// <summary>
/// Declares whether a model's training inputs, in its current configuration, are inputs to <c>Predict</c>.
/// </summary>
/// <remarks>
/// Some training stages consume samples that are not what inference takes (a video model trained on frame pairs
/// <c>[N, 2, C, H, W]</c> whose <c>Predict</c> takes single frames). Prediction-based statistics on such data are
/// undefined, so the optimizer scores the model through <see cref="ITrainingObjectiveProvider{T}.EvaluateTrainingObjective"/>
/// instead. A model implementing this must also implement <see cref="ITrainingObjectiveProvider{T}"/>.
/// </remarks>
internal interface ITrainingInputContract
{
    /// <summary>Whether the samples Train consumes can be passed to <c>Predict</c>.</summary>
    bool TrainsOnPredictInputs { get; }
}

/// <summary>
/// Maps a training target onto what <c>Predict</c> returns, for a model whose training targets carry more than its
/// prediction (a panoptic target: the semantic planes the prediction scores, then instance planes only training reads).
/// </summary>
/// <remarks>
/// The optimizer's prediction statistics compare <c>Predict</c> with the mapped target; without the mapping the two
/// lengths differ and the statistics would be empty.
/// </remarks>
internal interface IPredictionTargetProjection<T>
{
    /// <summary>The part of <paramref name="target"/> that a prediction is scored against; the target itself when it
    /// already has the prediction's layout.</summary>
    /// <param name="target">A training target.</param>
    Tensor<T> PredictionTarget(Tensor<T> target);
}

/// <summary>Scores samples whose loss depends on tensor geometry lost during flattening.</summary>
internal interface ITensorSampleLoss<T>
{
    T Score(Tensor<T> predicted, Tensor<T> target);
}
