using AiDotNet.Attributes;
using AiDotNet.KnowledgeDistillation.Privileged;

namespace AiDotNet.KnowledgeDistillation.Teachers;

/// <summary>
/// A privileged-information classification teacher: an MLP trunk on the student-observable inputs <c>x</c> plus a
/// one-hidden-layer residual on <c>(x, x*)</c> whose width and output bound cap how much the privileged inputs can add.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>See <see cref="PrivilegedTeacherModelBase{T}"/> for the objective. The residual's capacity is capped twice:
/// by its hidden width, which limits what function of <c>x*</c> it can represent, and by the output bound, which limits
/// how far it can move any logit.</para>
/// <para><b>For Beginners:</b> Train it with <see cref="PrivilegedTeacherModelBase{T}.TrainStep"/> on batches of
/// (what the student sees, the secret information, the right answer). Afterwards,
/// <see cref="PrivilegedTeacherModelBase{T}.GetPrivilegedLogits"/> gives the oracle's call and
/// <see cref="PrivilegedTeacherModelBase{T}.GetObservableLogits"/> the call from the student's view alone.</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Compression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A new learning paradigm: Learning using privileged information",
    "https://doi.org/10.1016/j.neunet.2009.06.042",
    Year = 2009,
    Authors = "Vladimir Vapnik, Akshay Vashist")]
[ResearchPaper("Unifying distillation and privileged information",
    "https://arxiv.org/abs/1511.03643",
    Year = 2016,
    Authors = "David Lopez-Paz, Leon Bottou, Bernhard Schoelkopf, Vladimir Vapnik")]
[ComponentType(ComponentType.DistillationStrategy)]
[PipelineStage(PipelineStage.Training)]
public class PrivilegedResidualTeacherModel<T> : PrivilegedTeacherModelBase<T>
{
    private readonly TapeMultilayerPerceptron<T> _trunk;
    private readonly TapeMultilayerPerceptron<T> _residual;
    private readonly List<Tensor<T>> _parameters;
    private readonly int _observableInputSize;
    private readonly int _privilegedInputSize;
    private readonly int _outputDimension;

    /// <summary>
    /// Creates the teacher.
    /// </summary>
    /// <param name="observableInputSize">The width of the student-observable inputs <c>x</c>.</param>
    /// <param name="privilegedInputSize">The width of the privileged inputs <c>x*</c>.</param>
    /// <param name="outputDimension">The number of outputs (classes).</param>
    /// <param name="trunkHiddenWidths">The trunk's hidden widths; null gives one layer of 32.</param>
    /// <param name="residualHiddenWidth">The residual's hidden width, its capacity cap on representation.</param>
    /// <param name="residualOutputBound">The cap on each residual output; PositiveInfinity for none.</param>
    /// <param name="observableLossWeight">The weight of the trunk's own task loss.</param>
    /// <param name="learningRate">The Adam learning rate.</param>
    /// <param name="seed">The initialization seed; null draws a secure random one.</param>
    public PrivilegedResidualTeacherModel(
        int observableInputSize,
        int privilegedInputSize,
        int outputDimension,
        int[]? trunkHiddenWidths = null,
        int residualHiddenWidth = 16,
        double residualOutputBound = 4.0,
        double observableLossWeight = 1.0,
        double learningRate = 1e-3,
        int? seed = null)
        : base(residualOutputBound, observableLossWeight, learningRate)
    {
        if (observableInputSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(observableInputSize), observableInputSize, "Must be positive.");
        if (privilegedInputSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(privilegedInputSize), privilegedInputSize, "Must be positive.");
        if (outputDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(outputDimension), outputDimension, "Must be positive.");
        if (residualHiddenWidth <= 0)
            throw new ArgumentOutOfRangeException(nameof(residualHiddenWidth), residualHiddenWidth, "Must be positive.");

        _observableInputSize = observableInputSize;
        _privilegedInputSize = privilegedInputSize;
        _outputDimension = outputDimension;
        var random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        _trunk = new TapeMultilayerPerceptron<T>(observableInputSize, trunkHiddenWidths ?? new[] { 32 }, outputDimension,
            learningRate, random);
        _residual = new TapeMultilayerPerceptron<T>(observableInputSize + privilegedInputSize, new[] { residualHiddenWidth },
            outputDimension, learningRate, random);
        _parameters = new List<Tensor<T>>(_trunk.Parameters);
        _parameters.AddRange(_residual.Parameters);
        ResidualHiddenWidth = residualHiddenWidth;
    }

    /// <inheritdoc />
    public override int ObservableInputSize => _observableInputSize;

    /// <inheritdoc />
    public override int PrivilegedInputSize => _privilegedInputSize;

    /// <inheritdoc />
    public override int OutputDimension => _outputDimension;

    /// <summary>Gets the residual's hidden width.</summary>
    public int ResidualHiddenWidth { get; }

    /// <inheritdoc />
    protected override IReadOnlyList<Tensor<T>> TrainableParameters => _parameters;

    /// <inheritdoc />
    protected override Tensor<T> ObservableForward(Tensor<T> observable) => _trunk.Forward(observable);

    /// <inheritdoc />
    protected override Tensor<T> ResidualForward(Tensor<T> observable, Tensor<T> privileged)
        => _residual.Forward(Engine.TensorConcatenate(new[] { observable, privileged }, 1));
}
