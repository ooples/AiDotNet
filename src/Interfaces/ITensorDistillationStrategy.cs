using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Interfaces;

/// <summary>
/// Extends <see cref="IDistillationStrategy{T}"/> with device-resident <see cref="Tensor{T}"/> loss evaluation
/// so reverse-mode autodiff, compiled training plans, and local-credit trainers can optimize student models
/// directly on the active engine without host matrix conversions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public interface ITensorDistillationStrategy<T> : IDistillationStrategy<T>
{
    /// <summary>
    /// Gets a value indicating whether this strategy evaluates distillation loss directly over <see cref="Tensor{T}"/> batches.
    /// </summary>
    bool SupportsTensorExecution { get; }

    /// <summary>
    /// Gets a value indicating whether <see cref="ComputeLossTensor"/> can be captured inside a static compiled training plan.
    /// </summary>
    bool SupportsCompiledTrainingPlan { get; }

    /// <summary>
    /// Computes the batch-averaged scalar distillation loss tensor directly from student and teacher logit tensors.
    /// </summary>
    /// <param name="studentBatchOutput">Student output logits of shape <c>[..., numClasses]</c>.</param>
    /// <param name="teacherBatchOutput">Teacher output logits of shape <c>[..., numClasses]</c>.</param>
    /// <param name="trueLabelsBatch">
    /// Optional ground-truth labels tensor (either dense/one-hot <c>[..., numClasses]</c> or integer class indices of length <c>rows</c>).
    /// </param>
    /// <param name="trueLabelIndices">Optional integer class/token indices tensor of length <c>rows</c>.</param>
    /// <returns>A scalar <see cref="Tensor{T}"/> containing the batch-averaged distillation loss.</returns>
    Tensor<T> ComputeLossTensor(
        Tensor<T> studentBatchOutput,
        Tensor<T> teacherBatchOutput,
        Tensor<T>? trueLabelsBatch = null,
        Tensor<int>? trueLabelIndices = null);
}
