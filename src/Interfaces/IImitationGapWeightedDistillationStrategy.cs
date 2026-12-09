namespace AiDotNet.Interfaces;

/// <summary>
/// A distillation strategy that weights imitation per sample by how inferable the teacher's call is from the student's
/// features, and falls back on a task loss where it is not (ADVISOR, Weihs et al. 2021).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>The plain <see cref="IDistillationStrategy{T}"/> surface has no student features, so on it every sample counts
/// as inferable. The members here take the features that make the per-sample weights possible.</para>
/// <para><b>For Beginners:</b> Copy the teacher where the student can see why the teacher acted; learn from the task
/// itself where it cannot.</para>
/// </remarks>
public interface IImitationGapWeightedDistillationStrategy<T> : ITensorDistillationStrategy<T>
{
    /// <summary>Gets the probe that estimates the imitation gap.</summary>
    IImitationGapProbe<T> Probe { get; }

    /// <summary>Gets the task loss used where imitation is down-weighted.</summary>
    IDistillationTaskLoss<T> TaskLoss { get; }

    /// <summary>
    /// Computes the per-sample imitation weights in <c>[0, 1]</c>, with no gradient recorded.
    /// </summary>
    /// <param name="studentFeatures">The features the student sees, <c>[rows, features]</c>.</param>
    /// <param name="teacherLogits">The teacher's outputs, <c>[rows, classes]</c>.</param>
    /// <returns>The weight of each row, <c>[rows]</c>.</returns>
    Tensor<T> ComputeImitationWeights(Tensor<T> studentFeatures, Tensor<T> teacherLogits);

    /// <summary>
    /// Runs one optimizer step of the probe toward the teacher.
    /// </summary>
    /// <param name="studentFeatures">The features the student sees, <c>[rows, features]</c>.</param>
    /// <param name="teacherLogits">The teacher's outputs, <c>[rows, classes]</c>.</param>
    /// <returns>The probe's imitation loss before the step.</returns>
    T FitProbe(Tensor<T> studentFeatures, Tensor<T> teacherLogits);

    /// <summary>
    /// Computes the weighted loss <c>mean_i[w_i * imitation_i + (1 - w_i) * task_i]</c> on the gradient tape.
    /// </summary>
    /// <param name="studentLogits">The student's outputs, <c>[rows, classes]</c>.</param>
    /// <param name="teacherLogits">The teacher's outputs, <c>[rows, classes]</c>.</param>
    /// <param name="studentFeatures">The features the student sees, <c>[rows, features]</c>.</param>
    /// <param name="taskTargets">The task loss's targets, <c>[rows, classes]</c>; null leaves the task term out
    /// (the caller then adds its own task loss weighted by one minus <see cref="ComputeImitationWeights"/>).</param>
    /// <returns>The scalar loss.</returns>
    Tensor<T> ComputeWeightedLoss(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T> studentFeatures,
        Tensor<T>? taskTargets = null);
}
