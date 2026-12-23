using System;
using AiDotNet.Attributes;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// EdgeSAM's prompt-in-the-loop distillation (Zhou et al., 2023) of a SAM-family student from a SAM-family teacher:
/// both decode the same box or point prompt from their own image embeddings, the student matches the teacher's masks
/// (binary cross-entropy and Dice), and each further pass adds points where the two masks disagree.
/// </summary>
/// <remarks>
/// <para>This version decodes one kind of prompt once per step: set <c>UseBoxPrompts</c> or <c>UsePointPrompts</c> to
/// false and <c>DecodeIterations</c> to 1. Training with other settings, the defaults included, throws a
/// <see cref="NotSupportedException"/>.</para>
/// <para>
/// Configure it as <c>KnowledgeDistillationOptions.Strategy</c> with a SAM-family <c>TeacherModel</c> (SAM, MobileSAM,
/// EdgeSAM, SlimSAM, EfficientSAM or MedSAM) and a SAM-family student, and pass ground-truth masks as the training
/// targets: the first prompt of each image is the box around its mask or a point inside it. The image encoder and
/// mask decoder learn; the prompt encoder is frozen, as in the paper. The losses are computed in the prompt loop, so
/// this strategy adds nothing on the student's plain output. For the same reason it must be the top-level strategy:
/// <see cref="HybridDistillationStrategy{T}"/> rejects it as a child, where no prompt loop would run.
/// </para>
/// <para><b>For Beginners:</b> rather than copying the teacher's answers everywhere, the student is quizzed with the
/// same prompts as the teacher and re-quizzed where it got the answer wrong.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[ResearchPaper("EdgeSAM: Prompt-In-the-Loop Distillation for On-Device Deployment of SAM", "https://arxiv.org/abs/2312.06660",
    Year = 2023, Authors = "Chong Zhou, Xiangtai Li, Chen Change Loy, Bo Dai")]
public sealed class PromptInTheLoopDistillationStrategy<T> : DistillationStrategyBase<T>
{
    /// <summary>Creates the strategy.</summary>
    /// <param name="options">The settings; null for the paper's.</param>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public PromptInTheLoopDistillationStrategy(PromptInTheLoopDistillationOptions? options = null)
    {
        Options = options ?? new PromptInTheLoopDistillationOptions();
        Options.Validate();
    }

    /// <summary>The settings.</summary>
    public PromptInTheLoopDistillationOptions Options { get; }

    /// <inheritdoc />
    public override bool SupportsTensorExecution => true;

    /// <inheritdoc />
    public override bool SupportsCompiledTrainingPlan => false;

    /// <summary>Zero: the prompt loop computes the losses, so the student's plain output carries none.</summary>
    public override Tensor<T> ComputeLossTensor(
        Tensor<T> studentBatchOutput, Tensor<T> teacherBatchOutput, Tensor<T>? trueLabelsBatch = null, Tensor<int>? trueLabelIndices = null)
        => new Tensor<T>(new[] { 1 });

    /// <summary>Zero: the prompt loop computes the losses, so the student's plain output carries none.</summary>
    public override T ComputeLoss(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
        => NumOps.Zero;

    /// <summary>Zero: the prompt loop computes the losses, so the student's plain output carries none.</summary>
    public override Matrix<T> ComputeGradient(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
    {
        if (studentBatchOutput is null) throw new ArgumentNullException(nameof(studentBatchOutput));
        return new Matrix<T>(studentBatchOutput.Rows, studentBatchOutput.Columns);
    }
}
