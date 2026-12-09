using AiDotNet.Attributes;

namespace AiDotNet.KnowledgeDistillation.Teachers;

/// <summary>
/// A privileged-information value teacher: the trunk-plus-capped-residual architecture of
/// <see cref="PrivilegedResidualTeacherModel{T}"/> with one output trained by squared error, for use as a state value
/// (for example as the potential of <see cref="AiDotNet.ReinforcementLearning.RewardShaping.TeacherValuePotential{T}"/>).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Instead of choosing an action, this teacher scores how good a situation is. With the
/// privileged inputs it can score it knowing the future.</para>
/// </remarks>
[ModelDomain(ModelDomain.ReinforcementLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A new learning paradigm: Learning using privileged information",
    "https://doi.org/10.1016/j.neunet.2009.06.042",
    Year = 2009,
    Authors = "Vladimir Vapnik, Akshay Vashist")]
[ComponentType(ComponentType.DistillationStrategy)]
[PipelineStage(PipelineStage.Training)]
public class PrivilegedResidualValueTeacherModel<T> : PrivilegedResidualTeacherModel<T>
{
    /// <summary>
    /// Creates the value teacher.
    /// </summary>
    /// <param name="observableInputSize">The width of the student-observable inputs <c>x</c>.</param>
    /// <param name="privilegedInputSize">The width of the privileged inputs <c>x*</c>.</param>
    /// <param name="trunkHiddenWidths">The trunk's hidden widths; null gives one layer of 32.</param>
    /// <param name="residualHiddenWidth">The residual's hidden width.</param>
    /// <param name="residualOutputBound">The cap on the residual's output; PositiveInfinity for none.</param>
    /// <param name="observableLossWeight">The weight of the trunk's own loss.</param>
    /// <param name="learningRate">The Adam learning rate.</param>
    /// <param name="seed">The initialization seed; null draws a secure random one.</param>
    public PrivilegedResidualValueTeacherModel(
        int observableInputSize,
        int privilegedInputSize,
        int[]? trunkHiddenWidths = null,
        int residualHiddenWidth = 16,
        double residualOutputBound = double.PositiveInfinity,
        double observableLossWeight = 1.0,
        double learningRate = 1e-3,
        int? seed = null)
        : base(observableInputSize, privilegedInputSize, 1, trunkHiddenWidths, residualHiddenWidth, residualOutputBound,
            observableLossWeight, learningRate, seed)
    {
    }

    /// <summary>Squared error per row, <c>[rows]</c>.</summary>
    protected override Tensor<T> PerSampleTaskLoss(Tensor<T> outputs, Tensor<T> targets)
        => Engine.ReduceSum(Engine.TensorSquare(Engine.TensorSubtract(outputs, targets)), new[] { 1 }, keepDims: false);
}
