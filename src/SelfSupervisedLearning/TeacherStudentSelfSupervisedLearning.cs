using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Base class of the methods in which a slowly following copy of the encoder, the teacher, gives the targets.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>After every step the teacher's weights move towards the student's: <c>teacher = m * teacher + (1 - m) * student</c>.</para>
/// <para><b>For Beginners:</b> The teacher is an average of the student's recent past, which makes its answers steadier.</para>
/// </remarks>
public abstract partial class TeacherStudentSSL<T> : SelfSupervisedLearningMethodBase<T>
{
    /// <summary>The teacher's encoder.</summary>
    [FrozenParameter]
    protected readonly IMomentumEncoder<T> TeacherEncoder;

    /// <summary>The teacher's projector.</summary>
    [FrozenParameter]
    protected readonly IProjectorHead<T> TeacherProjector;

    /// <summary>The momentum at the start of training.</summary>
    protected readonly double BaseMomentum;

    /// <summary>The momentum at the end of training, reached along a cosine.</summary>
    protected readonly double FinalMomentum;

    /// <summary>Creates the student and its teacher, a copy of it.</summary>
    /// <param name="encoder">The student's encoder.</param>
    /// <param name="projector">The student's projector.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    /// <param name="baseMomentum">The momentum at the start.</param>
    /// <param name="finalMomentum">The momentum at the end.</param>
    /// <param name="teacherProjector">The teacher's projector; null for a copy of the student's. Its tensors must be the first ones of
    /// the student's.</param>
    protected TeacherStudentSSL(INeuralNetwork<T> encoder, IProjectorHead<T> projector, SelfSupervisedLearningConfig<T>? config,
        double baseMomentum, double finalMomentum, IProjectorHead<T>? teacherProjector = null)
        : base(encoder, projector, config)
    {
        Guard.NotNull(projector);
        if (!(finalMomentum >= 0 && finalMomentum <= 1))
            throw new ArgumentOutOfRangeException(nameof(finalMomentum), finalMomentum, "The momentum must be from 0 to 1.");
        TeacherEncoder = new MomentumEncoder<T>((INeuralNetwork<T>)encoder.DeepCopy(), baseMomentum);
        TeacherProjector = teacherProjector ?? projector.Clone();
        BaseMomentum = baseMomentum;
        FinalMomentum = finalMomentum;
    }

    /// <inheritdoc />
    public override bool UsesMomentumEncoder => true;

    /// <inheritdoc />
    public override bool RequiresMemoryBank => false;

    /// <summary>Gets the teacher's momentum at the current step.</summary>
    public double TeacherMomentum => BaseMomentum == FinalMomentum
        ? BaseMomentum
        : SelfSupervisedLearningRecipe.Cosine(BaseMomentum, FinalMomentum, Progress);

    private protected override void OnEncoderInitialized(Tensor<T> view)
    {
        TeacherEncoder.Encoder.Predict(view);
        TeacherEncoder.CopyFromMainEncoder(_encoder);
    }

    /// <summary>Encodes and projects a view with the teacher, without gradients.</summary>
    /// <param name="view">The view.</param>
    protected virtual Tensor<T> ForwardTeacher(Tensor<T> view)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return TeacherProjector.Project(TeacherEncoder.Encode(view));
    }

    /// <summary>Moves the teacher towards the student.</summary>
    protected virtual void UpdateTeacher()
    {
        TeacherEncoder.SetMomentum(TeacherMomentum);
        TeacherEncoder.UpdateFromMainEncoder(_encoder);
        ProjectorParameterTransfer<T>.Update(Projector, TeacherProjector, TeacherMomentum, leadingProjectorOnly: true);
    }

    /// <inheritdoc />
    protected override void AfterOptimizerStep() => UpdateTeacher();

    internal INeuralNetwork<T> TeacherNetwork => TeacherEncoder.Encoder;

    internal IProjectorHead<T> TeacherHead => TeacherProjector;

    private protected override IEnumerable<Tensor<T>> GetStateTensors()
        => base.GetStateTensors().Concat(TeacherProjector.GetBuffers());
}
