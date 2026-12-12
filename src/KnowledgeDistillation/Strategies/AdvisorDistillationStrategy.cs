using AiDotNet.Attributes;
using AiDotNet.KnowledgeDistillation.Privileged;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// ADVISOR distillation (Weihs et al., "Bridging the Imitation Gap by Adaptive Insubordination", NeurIPS 2021, arXiv
/// 2007.12173): imitation weighted per sample by how inferable the teacher's call is from the student's features, with
/// the task loss taking over where it is not.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>For each sample, an auxiliary probe trained only to imitate the teacher from the student's features gives the
/// imitation gap <c>d_i = KL(pi_teacher || pi_probe)</c>. The weight is <c>w_i = exp(-alpha * d_i)</c>, set to zero when
/// the probe's agreement <c>exp(-d_i)</c> falls below <see cref="WeightBound"/>, and the loss is
/// <c>mean_i [w_i * tau^2 * KL(pi_teacher^tau || pi_student^tau) + (1 - w_i) * task_i]</c>. With a one-hot teacher
/// <c>d_i</c> is the probe's cross-entropy on the teacher's action, exactly the reference implementation's weight
/// (<c>exp(alpha * log pi_aux(a_teacher))</c>, zeroed below <c>log(bound)</c>). The weights are constants of the
/// student's loss, as in the reference (<c>.detach()</c>).</para>
/// <para>Defaults follow the authors' code: <c>alpha = 20</c> and <c>bound = 0</c> (the 2D-Lighthouse ADVISOR runs and
/// the ObjectNav mixin), imitation at temperature 1, and no extra hard-label blend (<see
/// cref="IDistillationStrategy{T}.Alpha"/> = 0).</para>
/// <para>The plain <see cref="IDistillationStrategy{T}"/> members receive no student features, so they cannot estimate
/// the gap: every sample counts as inferable (<c>w_i = 1</c>) and the loss reduces to temperature-scaled distillation.
/// Use <see cref="ComputeWeightedLoss"/> (or <see cref="PrivilegedDistillationTrainer{T}"/>) for ADVISOR weighting.</para>
/// <para><b>For Beginners:</b> Where a "practice student" can copy the teacher from the student's view, the student
/// copies the teacher. Where it cannot (the teacher used information the student never sees), the student learns from
/// the task instead, so it is never pushed toward calls it cannot understand.</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.ReinforcementLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Compression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Bridging the Imitation Gap by Adaptive Insubordination",
    "https://arxiv.org/abs/2007.12173",
    Year = 2021,
    Authors = "Luca Weihs, Unnat Jain, Iou-Jen Liu, Jordi Salvador, Svetlana Lazebnik, Aniruddha Kembhavi, Alexander Schwing")]
[ComponentType(ComponentType.DistillationStrategy)]
[PipelineStage(PipelineStage.Training)]
public class AdvisorDistillationStrategy<T> : DistillationStrategyBase<T>, IImitationGapWeightedDistillationStrategy<T>
{
    /// <summary>
    /// Creates the strategy.
    /// </summary>
    /// <param name="imitationAlpha">The sharpness <c>alpha</c> of <c>w = exp(-alpha * gap)</c>.</param>
    /// <param name="weightBound">The probe agreement <c>exp(-gap)</c> below which the weight is zero; 0 disables it.</param>
    /// <param name="temperature">The imitation temperature <c>tau</c>.</param>
    /// <param name="alpha">An extra constant hard-label blend on top of ADVISOR (0 for the paper's loss).</param>
    /// <param name="probe">The imitation-gap probe; null creates an <see cref="MlpImitationGapProbe{T}"/>.</param>
    /// <param name="taskLoss">The fallback task loss; null uses <see cref="HardLabelTaskLoss{T}"/>.</param>
    public AdvisorDistillationStrategy(
        double imitationAlpha = 20.0,
        double weightBound = 0.0,
        double temperature = 1.0,
        double alpha = 0.0,
        IImitationGapProbe<T>? probe = null,
        IDistillationTaskLoss<T>? taskLoss = null)
        : base(temperature, alpha)
    {
        if (double.IsNaN(imitationAlpha) || double.IsInfinity(imitationAlpha) || imitationAlpha < 0.0)
            throw new ArgumentOutOfRangeException(nameof(imitationAlpha), imitationAlpha, "Must be non-negative and finite.");
        if (double.IsNaN(weightBound) || weightBound < 0.0 || weightBound >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(weightBound), weightBound, "Must be in [0, 1).");

        ImitationAlpha = imitationAlpha;
        WeightBound = weightBound;
        Probe = probe ?? new MlpImitationGapProbe<T>();
        TaskLoss = taskLoss ?? new HardLabelTaskLoss<T>();
    }

    /// <summary>Gets the sharpness <c>alpha</c> of the imitation weight <c>exp(-alpha * gap)</c>.</summary>
    public double ImitationAlpha { get; }

    /// <summary>Gets the probe agreement below which a sample's imitation weight is zero (0 disables the bound).</summary>
    public double WeightBound { get; }

    /// <inheritdoc />
    public IImitationGapProbe<T> Probe { get; }

    /// <inheritdoc />
    public IDistillationTaskLoss<T> TaskLoss { get; }

    /// <summary>Gets the imitation weights of the last weighted loss, <c>[rows]</c>, or null before the first.</summary>
    public Tensor<T>? LastImitationWeights { get; private set; }

    /// <inheritdoc />
    public override bool SupportsTensorExecution => true;

    // The probe is stateful and the weights depend on features no compiled plan rebinds.
    /// <inheritdoc />
    public override bool SupportsCompiledTrainingPlan => false;

    /// <inheritdoc />
    public Tensor<T> ComputeImitationWeights(Tensor<T> studentFeatures, Tensor<T> teacherLogits)
    {
        var gap = Probe.EstimateGap(studentFeatures, teacherLogits);
        using var _ = new NoGradScope<T>();
        var weights = Engine.TensorExp(Engine.TensorMultiplyScalar(gap, NumOps.FromDouble(-ImitationAlpha)));
        if (WeightBound > 0.0)
        {
            // Zero where exp(-gap) < bound, i.e. gap > -log(bound).
            var keep = Engine.TensorSubtract(
                Ones(gap.Shape.ToArray()),
                Engine.TensorGreaterThan(gap, NumOps.FromDouble(-Math.Log(WeightBound))));
            weights = Engine.TensorMultiply(weights, keep);
        }

        return weights;
    }

    /// <inheritdoc />
    public T FitProbe(Tensor<T> studentFeatures, Tensor<T> teacherLogits) => Probe.Fit(studentFeatures, teacherLogits);

    /// <inheritdoc />
    public Tensor<T> ComputeWeightedLoss(
        Tensor<T> studentLogits,
        Tensor<T> teacherLogits,
        Tensor<T> studentFeatures,
        Tensor<T>? taskTargets = null)
    {
        if (studentFeatures is null) throw new ArgumentNullException(nameof(studentFeatures));
        var (rows, cols) = ResolveLogitPairShape(studentLogits, teacherLogits);
        RequireCategorical(cols);
        Tensor<T>? targets = null;
        if (taskTargets is not null)
        {
            targets = As2D(taskTargets, rows, cols);
            // The task targets feed the task loss; they are hard labels only for the hard-label loss, so they cannot
            // also drive the hard-label blend for another task loss (rewards are not a class distribution).
            if (Alpha > 0.0 && TaskLoss is not HardLabelTaskLoss<T>)
                throw new InvalidOperationException(
                    $"A hard-label blend (Alpha = {Alpha}) needs hard labels, but the targets here feed "
                    + $"{TaskLoss.GetType().Name}. Use Alpha = 0 with this task loss.");
        }

        var weights = ComputeImitationWeights(studentFeatures, As2D(teacherLogits, rows, cols));
        PrivilegedDistillationOps<T>.RequirePerRow(weights, rows, nameof(studentFeatures));
        var student = As2D(studentLogits, rows, cols);
        var loss = WeightedLoss(student, As2D(teacherLogits, rows, cols), weights, targets);
        loss = BlendWithHardLabels(loss, student, targets, null);

        // Published only once the loss is built, so a failed call leaves the last successful weights readable. An eager
        // step builds the weights in its arena, which reissues their buffer once the step closes, so they are copied to
        // GC-owned storage. A traced step must not read them on the host; there the compiled plan owns the buffer and
        // rewrites it on every replay, so the traced tensor itself stays valid.
        if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
        {
            LastImitationWeights = weights;
        }
        else
        {
            var copy = new Tensor<T>(new T[rows], new[] { rows });
            weights.AsSpan().CopyTo(copy.AsWritableSpan());
            LastImitationWeights = copy;
        }

        return loss;
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeLossTensor(
        Tensor<T> studentBatchOutput,
        Tensor<T> teacherBatchOutput,
        Tensor<T>? trueLabelsBatch = null,
        Tensor<int>? trueLabelIndices = null)
    {
        var (rows, cols) = ResolveLogitPairShape(studentBatchOutput, teacherBatchOutput);
        RequireCategorical(cols);
        var student = As2D(studentBatchOutput, rows, cols);
        Tensor<T>? targets = null;
        if (trueLabelIndices is not null && trueLabelIndices.Length > 0)
        {
            if (trueLabelIndices.Length != rows)
                throw new ArgumentException($"{trueLabelIndices.Length} label indices for {rows} rows.", nameof(trueLabelIndices));
            var indices = trueLabelIndices.ToArray();
            targets = OneHot(indices, cols, nameof(trueLabelIndices));
        }
        else if (trueLabelsBatch is not null && trueLabelsBatch.Length > 0)
        {
            if (trueLabelsBatch.Length == rows * cols)
            {
                targets = As2D(trueLabelsBatch, rows, cols);
            }
            else if (trueLabelsBatch.Length == rows)
            {
                // One class index per row, as the base strategy contract allows.
                var indices = Engine.Reshape(trueLabelsBatch, new[] { rows }).Cast<int>().ToArray();
                targets = OneHot(indices, cols, nameof(trueLabelsBatch));
            }
            else
            {
                throw new ArgumentException(
                    $"Labels of {trueLabelsBatch.Length} values match neither {rows}x{cols} dense targets nor {rows} class indices.",
                    nameof(trueLabelsBatch));
            }
        }

        // No student features: every sample counts as inferable (see the class remarks).
        var ones = Ones(new[] { rows });

        var loss = WeightedLoss(student, As2D(teacherBatchOutput, rows, cols), ones, targets);
        return BlendWithHardLabels(loss, student, targets, null);
    }

    /// <inheritdoc />
    public override T ComputeLoss(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
        => EvaluateTensorLoss(studentBatchOutput, teacherBatchOutput, trueLabelsBatch, (s, t, y) => ComputeLossTensor(s, t, y));

    /// <inheritdoc />
    public override Matrix<T> ComputeGradient(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
        => DifferentiateTensorLoss(studentBatchOutput, teacherBatchOutput, trueLabelsBatch, (s, t, y) => ComputeLossTensor(s, t, y));

    private Tensor<T> Ones(int[] shape) => Tensor<T>.CreateDefault(shape, NumOps.One);

    // A one-class softmax is always 1, so both terms would be zero and train nothing.
    private static void RequireCategorical(int cols)
    {
        if (cols < 2)
            throw new ArgumentException(
                $"ADVISOR distills a categorical policy and needs at least two outputs; got {cols}. "
                + "Use a value teacher for reward shaping instead.");
    }

    private static Tensor<T> OneHot(int[] indices, int cols, string name)
    {
        for (int r = 0; r < indices.Length; r++)
        {
            if ((uint)indices[r] >= (uint)cols)
                throw new ArgumentOutOfRangeException(name, $"Label index {indices[r]} at row {r} is outside [0, {cols}).");
        }

        return Engine.TensorOneHot<T>(new Tensor<int>(indices, new[] { indices.Length }), cols);
    }

    // mean_i [w_i * tau^2 * KL_i + (1 - w_i) * task_i]; the teacher and the weights are constants.
    private Tensor<T> WeightedLoss(Tensor<T> student, Tensor<T> teacher, Tensor<T> weights, Tensor<T>? targets)
    {
        Tensor<T> teacherConst;
        Tensor<T> weightConst;
        using (new NoGradScope<T>())
        {
            teacherConst = Engine.StopGradient(teacher);
            weightConst = Engine.StopGradient(weights);
        }

        double tau = Temperature;
        var imitation = Engine.TensorMultiplyScalar(
            PrivilegedDistillationOps<T>.KlPerRow(teacherConst, student, tau), NumOps.FromDouble(tau * tau));
        var perRow = Engine.TensorMultiply(weightConst, imitation);
        if (targets is not null)
        {
            Tensor<T> fallbackWeight;
            using (new NoGradScope<T>())
            {
                fallbackWeight = Engine.TensorSubtract(Ones(weightConst.Shape.ToArray()), weightConst);
            }

            var task = TaskLoss.ComputePerSample(student, targets);
            PrivilegedDistillationOps<T>.RequirePerRow(task, student.Shape[0], nameof(TaskLoss));
            perRow = Engine.TensorAdd(perRow, Engine.TensorMultiply(fallbackWeight, task));
        }

        return PrivilegedDistillationOps<T>.Mean(perRow);
    }
}
