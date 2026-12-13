namespace AiDotNet.Interfaces;

/// <summary>
/// A per-sample task loss a distillation strategy falls back on where imitating the teacher is not useful.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>ADVISOR (Weihs et al. 2021) mixes the imitation loss with the task's own loss per sample. In supervised
/// learning the task loss is the hard-label cross-entropy; in reinforcement learning or trading it can be the negative
/// expected reward. Implement this interface to plug in another task loss.</para>
/// <para><b>For Beginners:</b> This is "what the student should learn when copying the teacher is not possible", one
/// number per sample.</para>
/// </remarks>
public interface IDistillationTaskLoss<T>
{
    /// <summary>
    /// Computes one loss per row on the gradient tape.
    /// </summary>
    /// <param name="studentLogits">The student's outputs, <c>[rows, outputs]</c>.</param>
    /// <param name="taskTargets">The task's targets, <c>[rows, outputs]</c>.</param>
    /// <returns>The per-row losses, <c>[rows]</c>.</returns>
    Tensor<T> ComputePerSample(Tensor<T> studentLogits, Tensor<T> taskTargets);
}
