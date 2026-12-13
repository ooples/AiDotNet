namespace AiDotNet.Interfaces;

/// <summary>
/// A teacher trained on privileged information: inputs <c>x*</c> that exist while training but are never available to
/// the student (learning using privileged information, Vapnik and Vashist 2009; generalized distillation, Lopez-Paz et
/// al. 2016).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>The teacher is split into a part that reads only the student-observable inputs <c>x</c> and a part that also
/// reads <c>x*</c>. <see cref="ITeacherModel{TInput, TOutput}.GetLogits"/> takes only <c>x</c>, so it returns the
/// observable part: the best the teacher can say without the privileged inputs.
/// <see cref="GetPrivilegedLogits"/> returns the full call, which needs both.</para>
/// <para><b>For Beginners:</b> Think of a trading teacher that can see tomorrow's price. It can make perfect calls, but
/// a student that only sees today's data cannot copy every one of them. This interface lets the student ask for both
/// the "oracle" call and the call the teacher would make from today's data alone.</para>
/// </remarks>
public interface IPrivilegedTeacherModel<T> : ITeacherModel<Tensor<T>, Tensor<T>>
{
    /// <summary>Gets the number of student-observable features per sample (the width of <c>x</c>).</summary>
    int ObservableInputSize { get; }

    /// <summary>Gets the number of privileged features per sample (the width of <c>x*</c>).</summary>
    int PrivilegedInputSize { get; }

    /// <summary>
    /// Gets the teacher's full outputs from the observable inputs and the privileged inputs, as <c>[rows, outputs]</c>.
    /// </summary>
    /// <param name="observable">The student-observable inputs, <c>[rows, ObservableInputSize]</c>.</param>
    /// <param name="privileged">The privileged inputs, <c>[rows, PrivilegedInputSize]</c>.</param>
    Tensor<T> GetPrivilegedLogits(Tensor<T> observable, Tensor<T> privileged);

    /// <summary>
    /// Gets the outputs of the teacher's observable part alone, as <c>[rows, outputs]</c>: soft targets that use no
    /// privileged information.
    /// </summary>
    /// <param name="observable">The student-observable inputs, <c>[rows, ObservableInputSize]</c>.</param>
    Tensor<T> GetObservableLogits(Tensor<T> observable);

    /// <summary>
    /// Runs one optimizer step of the teacher on a batch of observable inputs, privileged inputs and targets.
    /// </summary>
    /// <param name="observable">The student-observable inputs, <c>[rows, ObservableInputSize]</c>.</param>
    /// <param name="privileged">The privileged inputs, <c>[rows, PrivilegedInputSize]</c>.</param>
    /// <param name="targets">The training targets, <c>[rows, outputs]</c>.</param>
    /// <returns>The batch's training loss before the step.</returns>
    T TrainStep(Tensor<T> observable, Tensor<T> privileged, Tensor<T> targets);
}
