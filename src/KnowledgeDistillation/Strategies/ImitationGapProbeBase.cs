using AiDotNet.KnowledgeDistillation.Privileged;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// Base class for imitation-gap probes: an auxiliary policy trained only to imitate the teacher from the student's
/// features, whose remaining disagreement <c>KL(teacher || probe)</c> estimates the imitation gap (ADVISOR, Weihs et al.
/// 2021).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>Subclasses supply the probe's forward pass and its own optimizer step; the base fixes the imitation objective
/// (cross-entropy to the teacher's distribution, whose gradient equals that of the KL) and the gap estimate.</para>
/// <para><b>For Beginners:</b> Derive from this to try another probe architecture; the "how much does it disagree with
/// the teacher" part stays the same.</para>
/// </remarks>
public abstract class ImitationGapProbeBase<T> : IImitationGapProbe<T>
{
    /// <summary>The numeric operations for <typeparamref name="T"/>.</summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Gets the engine every forward pass runs on.</summary>
    protected static IEngine Engine => AiDotNetEngine.Current;

    /// <inheritdoc />
    public T Fit(Tensor<T> studentFeatures, Tensor<T> teacherLogits)
    {
        var (features, teacher) = Validate(studentFeatures, teacherLogits);
        Tensor<T> target;
        using (new NoGradScope<T>())
        {
            target = Engine.TensorSoftmax(teacher, 1);
        }

        return Step(features, teacher.Shape[1], () =>
            PrivilegedDistillationOps<T>.Mean(
                PrivilegedDistillationOps<T>.SoftmaxCrossEntropyPerRow(Forward(features, teacher.Shape[1]), target)));
    }

    /// <inheritdoc />
    public Tensor<T> EstimateGap(Tensor<T> studentFeatures, Tensor<T> teacherLogits)
    {
        var (features, teacher) = Validate(studentFeatures, teacherLogits);
        using var _ = new NoGradScope<T>();
        var gap = PrivilegedDistillationOps<T>.KlPerRow(teacher, Forward(features, teacher.Shape[1]), 1.0);

        // KL is non-negative; clamp the rounding residue of a perfect match.
        return Engine.TensorClamp(gap, NumOps.Zero, NumOps.MaxValue);
    }

    /// <summary>
    /// Runs the probe on <c>[rows, features]</c> and returns <c>[rows, classes]</c> logits, recording on any open tape.
    /// </summary>
    /// <param name="studentFeatures">The student's features.</param>
    /// <param name="classes">The number of teacher classes, so a lazily built probe knows its output width.</param>
    protected abstract Tensor<T> Forward(Tensor<T> studentFeatures, int classes);

    /// <summary>Takes one optimizer step of the probe's parameters on <paramref name="loss"/>.</summary>
    /// <returns>The loss before the step.</returns>
    protected abstract T Step(Tensor<T> studentFeatures, int classes, Func<Tensor<T>> loss);

    private static (Tensor<T> Features, Tensor<T> Teacher) Validate(Tensor<T> studentFeatures, Tensor<T> teacherLogits)
    {
        var features = PrivilegedDistillationOps<T>.As2D(studentFeatures, 0, nameof(studentFeatures));
        var teacher = PrivilegedDistillationOps<T>.As2D(teacherLogits, 0, nameof(teacherLogits));
        if (features.Shape[0] != teacher.Shape[0])
            throw new ArgumentException(
                $"{features.Shape[0]} feature rows do not match {teacher.Shape[0]} teacher rows.", nameof(studentFeatures));
        return (features, teacher);
    }
}
