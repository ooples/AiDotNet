namespace AiDotNet.Interfaces;

/// <summary>
/// An auxiliary model that estimates, per sample, how far the teacher's call is from anything the student's features
/// can reproduce: the imitation gap of ADVISOR (Weihs et al., NeurIPS 2021, arXiv 2007.12173).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>The probe is trained only to imitate the teacher from the student's features. Where it still disagrees with
/// the teacher after training, the teacher's call depended on something the student cannot see, so imitation there is
/// unreliable.</para>
/// <para><b>For Beginners:</b> The probe is a "practice student". If even a student trained only to copy the teacher
/// cannot copy a particular call, that call is not learnable from the student's view.</para>
/// </remarks>
public interface IImitationGapProbe<T>
{
    /// <summary>
    /// Runs one optimizer step that fits the probe to the teacher's distribution.
    /// </summary>
    /// <param name="studentFeatures">The features the student sees, <c>[rows, features]</c>.</param>
    /// <param name="teacherLogits">The teacher's outputs, <c>[rows, classes]</c>.</param>
    /// <returns>The probe's imitation loss before the step.</returns>
    T Fit(Tensor<T> studentFeatures, Tensor<T> teacherLogits);

    /// <summary>
    /// Estimates the per-sample imitation gap <c>KL(teacher || probe)</c>, with no gradient recorded.
    /// </summary>
    /// <param name="studentFeatures">The features the student sees, <c>[rows, features]</c>.</param>
    /// <param name="teacherLogits">The teacher's outputs, <c>[rows, classes]</c>.</param>
    /// <returns>The non-negative gap of each row, <c>[rows]</c>.</returns>
    Tensor<T> EstimateGap(Tensor<T> studentFeatures, Tensor<T> teacherLogits);
}
