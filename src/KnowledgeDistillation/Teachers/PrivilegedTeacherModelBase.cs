using AiDotNet.KnowledgeDistillation.Privileged;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.KnowledgeDistillation.Teachers;

/// <summary>
/// Base class for privileged-information teachers built as a student-observable trunk plus a capped privileged
/// residual: <c>f(x, x*) = g(x) + B * tanh(r(x, x*) / B)</c>.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>The decomposition follows SVM+ (Vapnik and Vashist 2009), where a decision function on <c>x</c> is paired with
/// a correcting function on <c>x*</c>, and serves generalized distillation (Lopez-Paz et al. 2016, arXiv 1511.03643),
/// where a teacher trained with <c>x*</c> supplies soft targets to a student that sees only <c>x</c>.</para>
/// <para>Training minimizes <c>mean L(sg(g(x)) + B tanh(r / B), y) + lambda * mean L(g(x), y)</c>, where <c>sg</c>
/// stops the gradient. The trunk <c>g</c> is therefore trained only on what <c>x</c> predicts, so its outputs are the
/// teacher's own observable-only soft targets; the residual learns what <c>x*</c> adds on top, and the bound <c>B</c>
/// caps how far the privileged inputs may move any output.</para>
/// <para><b>For Beginners:</b> The teacher has two halves. One looks only at what the student sees. The other looks at
/// the secret information too, but can only nudge the answer by a limited amount. The first half's answer is something
/// the student can realistically learn; the full answer is the oracle's.</para>
/// </remarks>
public abstract class PrivilegedTeacherModelBase<T> : TeacherModelBase<Tensor<T>, Tensor<T>, T>, IPrivilegedTeacherModel<T>
{
    private readonly AdamOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>Gets the engine every forward pass runs on.</summary>
    protected static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Initializes the base.
    /// </summary>
    /// <param name="residualOutputBound">The cap <c>B</c> on each residual output; <see cref="double.PositiveInfinity"/>
    /// leaves the residual unbounded.</param>
    /// <param name="observableLossWeight">The weight <c>lambda</c> of the trunk's own task loss; must be positive, since
    /// the trunk is trained by nothing else.</param>
    /// <param name="learningRate">The Adam learning rate.</param>
    protected PrivilegedTeacherModelBase(double residualOutputBound, double observableLossWeight, double learningRate)
    {
        // A finite bound is applied as B * tanh(r / B), so its reciprocal must be finite too.
        if (double.IsNaN(residualOutputBound) || residualOutputBound <= 0.0
            || (!double.IsPositiveInfinity(residualOutputBound) && double.IsInfinity(1.0 / residualOutputBound)))
            throw new ArgumentOutOfRangeException(nameof(residualOutputBound), residualOutputBound,
                "The residual bound must be a positive number whose reciprocal is finite, or PositiveInfinity for no cap.");
        if (double.IsNaN(observableLossWeight) || double.IsInfinity(observableLossWeight) || observableLossWeight <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(observableLossWeight), observableLossWeight,
                "The observable loss weight must be positive and finite.");
        if (double.IsNaN(learningRate) || double.IsInfinity(learningRate) || learningRate <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), learningRate,
                "The learning rate must be positive and finite.");

        ResidualOutputBound = residualOutputBound;
        ObservableLossWeight = observableLossWeight;
        _optimizer = TapeMultilayerPerceptron<T>.CreateOptimizer(learningRate);
    }

    /// <inheritdoc />
    public abstract int ObservableInputSize { get; }

    /// <inheritdoc />
    public abstract int PrivilegedInputSize { get; }

    /// <summary>Gets the cap <c>B</c> on each residual output (the privileged part's capacity cap on the outputs).</summary>
    public double ResidualOutputBound { get; }

    /// <summary>Gets the weight of the trunk's own task loss.</summary>
    public double ObservableLossWeight { get; }

    /// <summary>Gets every trainable tensor of the trunk and the residual.</summary>
    protected abstract IReadOnlyList<Tensor<T>> TrainableParameters { get; }

    /// <summary>
    /// Returns the observable-only outputs: the teacher's answer from <c>x</c> alone.
    /// </summary>
    /// <param name="input">The observable inputs, <c>[rows, ObservableInputSize]</c>.</param>
    public override Tensor<T> GetLogits(Tensor<T> input) => GetObservableLogits(input);

    /// <inheritdoc />
    public Tensor<T> GetObservableLogits(Tensor<T> observable)
    {
        var x = ValidateRows(observable, ObservableInputSize, nameof(observable));
        using var _ = new NoGradScope<T>();
        return ObservableForward(x);
    }

    /// <inheritdoc />
    public Tensor<T> GetPrivilegedLogits(Tensor<T> observable, Tensor<T> privileged)
    {
        var x = ValidateRows(observable, ObservableInputSize, nameof(observable));
        var xStar = ValidateRows(privileged, PrivilegedInputSize, nameof(privileged));
        RequireSameRows(x, xStar);
        using var _ = new NoGradScope<T>();
        return Engine.TensorAdd(ObservableForward(x), CapResidual(ResidualForward(x, xStar)));
    }

    /// <summary>
    /// Returns the capped privileged residual alone, <c>B * tanh(r(x, x*) / B)</c>.
    /// </summary>
    public Tensor<T> GetPrivilegedResidual(Tensor<T> observable, Tensor<T> privileged)
    {
        var x = ValidateRows(observable, ObservableInputSize, nameof(observable));
        var xStar = ValidateRows(privileged, PrivilegedInputSize, nameof(privileged));
        RequireSameRows(x, xStar);
        using var _ = new NoGradScope<T>();
        return CapResidual(ResidualForward(x, xStar));
    }

    /// <inheritdoc />
    public T TrainStep(Tensor<T> observable, Tensor<T> privileged, Tensor<T> targets)
    {
        var x = ValidateRows(observable, ObservableInputSize, nameof(observable));
        var xStar = ValidateRows(privileged, PrivilegedInputSize, nameof(privileged));
        var y = ValidateRows(targets, OutputDimension, nameof(targets));
        RequireSameRows(x, xStar);
        RequireSameRows(x, y);
        RequireFinite(x, nameof(observable));
        RequireFinite(xStar, nameof(privileged));
        RequireFinite(y, nameof(targets));
        int rows = x.Shape[0];
        T invRows = NumOps.FromDouble(1.0 / rows);

        return TapeMultilayerPerceptron<T>.Step(_optimizer, TrainableParameters, () =>
        {
            var trunk = ObservableForward(x);
            var full = Engine.TensorAdd(Engine.StopGradient(trunk), CapResidual(ResidualForward(x, xStar)));
            var fullLoss = Engine.ReduceSum(PerSampleTaskLoss(full, y), new[] { 0 }, keepDims: false);
            var trunkLoss = Engine.ReduceSum(PerSampleTaskLoss(trunk, y), new[] { 0 }, keepDims: false);
            return Engine.TensorMultiplyScalar(
                Engine.TensorAddScaled(fullLoss, trunkLoss, NumOps.One, NumOps.FromDouble(ObservableLossWeight)),
                invRows);
        });
    }

    /// <summary>Runs the student-observable trunk <c>g(x)</c> on <c>[rows, ObservableInputSize]</c> inputs.</summary>
    protected abstract Tensor<T> ObservableForward(Tensor<T> observable);

    /// <summary>Runs the uncapped privileged residual <c>r(x, x*)</c>.</summary>
    protected abstract Tensor<T> ResidualForward(Tensor<T> observable, Tensor<T> privileged);

    /// <summary>
    /// The per-sample task loss the teacher trains on, <c>[rows]</c>. The default is softmax cross-entropy against
    /// target distributions (one-hot labels or soft targets).
    /// </summary>
    protected virtual Tensor<T> PerSampleTaskLoss(Tensor<T> outputs, Tensor<T> targets)
        => PrivilegedDistillationOps<T>.SoftmaxCrossEntropyPerRow(outputs, targets);

    private Tensor<T> CapResidual(Tensor<T> residual)
    {
        if (double.IsPositiveInfinity(ResidualOutputBound))
            return residual;
        return Engine.TensorMultiplyScalar(
            Engine.TensorTanh(Engine.TensorMultiplyScalar(residual, NumOps.FromDouble(1.0 / ResidualOutputBound))),
            NumOps.FromDouble(ResidualOutputBound));
    }

    private static Tensor<T> ValidateRows(Tensor<T> tensor, int width, string name)
        => PrivilegedDistillationOps<T>.As2D(tensor, width, name);

    // Checked on the host before the step, so a non-finite batch never reaches the optimizer.
    private void RequireFinite(Tensor<T> tensor, string name)
    {
        if (!TensorReductionHelper.AllFinite(Engine, tensor))
            throw new InvalidOperationException(
                $"The training objective is non-finite: {name} holds a NaN or infinite value; check the batch's inputs and targets for non-finite values.");
    }

    private static void RequireSameRows(Tensor<T> a, Tensor<T> b)
    {
        if (a.Shape[0] != b.Shape[0])
            throw new ArgumentException($"Row counts differ: {a.Shape[0]} and {b.Shape[0]}.");
    }
}
