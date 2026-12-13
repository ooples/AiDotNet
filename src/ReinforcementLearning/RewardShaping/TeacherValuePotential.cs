namespace AiDotNet.ReinforcementLearning.RewardShaping;

/// <summary>
/// Uses a teacher's single-output value estimate as the potential <c>Phi(s)</c> of potential-based reward shaping.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>When the teacher is an <see cref="IPrivilegedTeacherModel{T}"/> and privileged features are supplied, the
/// potential is the teacher's full (privileged) value; otherwise it is the value from the observations alone. Shaping
/// stays policy-invariant either way, provided the privileged features are part of the environment's state, because
/// potential-based shaping is invariant for any function of the state.</para>
/// <para><b>For Beginners:</b> The teacher's "how good is this situation" score becomes the potential.</para>
/// </remarks>
internal class TeacherValuePotential<T> : IStatePotential<T>
{
    private readonly ITeacherModel<Tensor<T>, Tensor<T>> _teacher;

    /// <summary>
    /// Creates the potential.
    /// </summary>
    /// <param name="teacher">A teacher with exactly one output, its value estimate.</param>
    public TeacherValuePotential(ITeacherModel<Tensor<T>, Tensor<T>> teacher)
    {
        _teacher = teacher ?? throw new ArgumentNullException(nameof(teacher));
        if (teacher.OutputDimension != 1)
            throw new ArgumentException(
                $"A value potential needs a teacher with one output, not {teacher.OutputDimension}.", nameof(teacher));
    }

    /// <inheritdoc />
    public Tensor<T> Evaluate(Tensor<T> observations, Tensor<T>? privileged = null)
    {
        if (observations is null) throw new ArgumentNullException(nameof(observations));
        Tensor<T> values;
        if (privileged is not null)
        {
            if (_teacher is not IPrivilegedTeacherModel<T> privilegedTeacher)
                throw new ArgumentException("Privileged features were given to a teacher that takes none.", nameof(privileged));
            values = privilegedTeacher.GetPrivilegedLogits(observations, privileged);
        }
        else
        {
            values = _teacher.GetLogits(observations);
        }

        return AiDotNetEngine.Current.Reshape(values, new[] { values.Length });
    }
}
