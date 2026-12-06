using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// Temporally Adaptive Interpolated Distillation (TAID): the student is trained toward an intermediate distribution
/// that moves from (a detached copy of) itself toward the teacher on an adaptive, monotonically non-decreasing schedule.
/// </summary>
/// <typeparam name="T">The numeric type for calculations (for example, <see cref="float"/> or <see cref="double"/>).</typeparam>
/// <remarks>
/// <para>
/// Distilling directly against a much larger teacher can fail when the student cannot yet represent the teacher's sharp
/// distribution (mode averaging and mode collapse). TAID (Shing et al., ICLR 2025) instead matches the intermediate
/// distribution obtained by interpolating <b>logits</b>:
/// <c>p_t = softmax(((1 - t) * stopgrad(z_S) + t * z_T) / T)</c>, with objective <c>J = KL(p_t || q_S)</c>.
/// At <c>t = 0</c> the target is the student itself (no signal); at <c>t = 1</c> it is ordinary forward-KL distillation.
/// </para>
/// <para>
/// The interpolation factor follows the paper's Algorithm 1. After each training step with objective value <c>J_n</c>:
/// <c>delta_n = (J_{n-1} - J_n) / (J_{n-1} + eps)</c>, <c>m_n = beta * m_{n-1} + (1 - beta) * delta_n</c>,
/// <c>t_{n+1} = min(t_end, max(t_linear, t_n + alpha_t * sigmoid(m_n) * (1 - t_n)))</c>, where
/// <c>t_linear = t_start + (t_end - t_start) * n / N</c> is a linear floor that is active only when the total step count
/// <c>N</c> is supplied. The paper starts from <c>J_0 = infinity</c>, so the first relative progress is taken as its limit,
/// <c>delta_1 = 1</c>. The schedule advances only on training steps (losses computed while a gradient tape records);
/// evaluation calls (<see cref="ComputeLoss"/>, <see cref="ComputeGradient"/>, no-grad loss evaluation) leave it unchanged.
/// </para>
/// <para>
/// <b>Reported value and gradient.</b> Because the student-side endpoint is detached, the training gradient is
/// <c>T * (q_S - p_t)</c> per row (the gradient of <c>T^2 * KL(p_t || q_S)</c> with <c>p_t</c> held fixed). The full
/// vocabulary loss reports the scalar whose exact derivative is that gradient,
/// <c>T^2 / (1 - t) * [(1 - t) * LSE(z_S / T) + t * LSE(z_T / T) - LSE(u / T)]</c> with <c>u = (1 - t) z_S + t z_T</c>
/// (a Jensen gap of the convex log-sum-exp): it is non-negative, zero exactly when the student matches the teacher up
/// to a constant shift, equals <c>T^2 * KL(p_T || q_S)</c> at <c>t = 1</c>, and lets finite differences of the reported
/// loss verify the gradient. The schedule itself is driven by the paper's objective <c>T^2 * KL(p_t || q_S)</c>.
/// </para>
/// <para>
/// <b>Sparse Top-K variant.</b> With <c>topK &gt; 0</c> the soft term is the exact <c>(K + 1)</c>-outcome KL over the
/// teacher's top-K classes plus one remainder bucket, evaluated by the shared sparse tail-bucket kernel: the targets are
/// the interpolated probabilities <c>p_t</c> gathered at the teacher's top-K indices <b>without renormalization</b>,
/// and the tail bucket carries <c>(1 - M_t) * log(1 - M_S)</c> where <c>M_t</c> and <c>M_S</c> are the top-K masses of
/// the target and the student. Renormalizing the top-K targets would assign the tail zero mass and drive every
/// non-top-K student logit toward negative infinity. In this variant the reported value is the bucketed KL against the
/// (detached) target.
/// </para>
/// <para><b>References:</b></para>
/// <list type="bullet">
/// <item><description>Makoto Shing, Kou Misaki, Han Bao, Sho Yokoi, Takuya Akiba, "TAID: Temporally Adaptive Interpolated
/// Distillation for Efficient Knowledge Transfer in Language Models", ICLR 2025, arXiv:2501.16937.</description></item>
/// </list>
/// <example>
/// <code>
/// var strategy = new TaidAdaptiveDistillationStrategy&lt;float&gt;(
///     temperature: 1.0,
///     initialInterpolation: 0.4,
///     maxInterpolation: 1.0,
///     interpolationStepRate: 5e-4,
///     progressMomentum: 0.99,
///     totalSteps: 10000);
/// var studentLogits = new Matrix&lt;float&gt;(new float[,] { { 0.2f, 1.1f, -0.4f } });
/// var teacherLogits = new Matrix&lt;float&gt;(new float[,] { { -0.5f, 2.4f, -0.9f } });
/// float loss = strategy.ComputeLoss(studentLogits, teacherLogits);
/// </code>
/// </example>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Compression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("TAID: Temporally Adaptive Interpolated Distillation for Efficient Knowledge Transfer in Language Models",
    "https://arxiv.org/abs/2501.16937",
    Year = 2025,
    Authors = "Makoto Shing, Kou Misaki, Han Bao, Sho Yokoi, Takuya Akiba")]
[ComponentType(ComponentType.DistillationStrategy)]
[PipelineStage(PipelineStage.Training)]
public class TaidAdaptiveDistillationStrategy<T> : DistillationStrategyBase<T>
{
    // Below this distance from t = 1 the target is the teacher itself: ordinary forward KL, whose closed form the
    // (1 - t)-scaled Jensen gap reaches continuously but evaluates with cancellation.
    private const double TeacherEndpointTolerance = 1e-6;
    private const double ProgressEpsilon = 1e-8;

    private readonly double _initialInterpolation;
    private readonly double _maxInterpolation;
    private readonly double _interpolationStepRate;
    private readonly double _progressMomentum;
    private readonly int _totalSteps;
    private readonly int _topK;

    private double _currentInterpolation;
    private double _momentum;
    private double? _previousObjective;
    private int _completedSteps;

    /// <summary>Gets the starting interpolation factor <c>t_start</c>.</summary>
    public double InitialInterpolation => _initialInterpolation;

    /// <summary>Gets the final interpolation factor <c>t_end</c> the schedule never exceeds.</summary>
    public double MaxInterpolation => _maxInterpolation;

    /// <summary>
    /// Gets the number of teacher classes kept by the sparse Top-K tail-bucket variant (<c>0</c> = full vocabulary).
    /// </summary>
    public int TopK => _topK;

    /// <summary>
    /// Gets the current interpolation factor <c>t_n</c> in <c>[InitialInterpolation, MaxInterpolation]</c>; it never
    /// decreases during training.
    /// </summary>
    public double CurrentInterpolation => _currentInterpolation;

    /// <summary>The paper's step coefficient <c>alpha</c> scaling <c>sigmoid(m_n) * (1 - t_n)</c>.</summary>
    internal double InterpolationStepRate => _interpolationStepRate;

    /// <summary>The paper's momentum <c>beta</c> on the relative objective progress.</summary>
    internal double ProgressMomentum => _progressMomentum;

    /// <summary>The planned number of training steps <c>N</c> for the linear floor (<c>0</c> = no floor).</summary>
    internal int TotalSteps => _totalSteps;

    /// <summary>The momentum-averaged relative progress <c>m_n</c>.</summary>
    internal double Momentum => _momentum;

    /// <summary>The number of schedule updates performed.</summary>
    internal int CompletedSteps => _completedSteps;

    /// <inheritdoc />
    public override bool SupportsTensorExecution => GetType() == typeof(TaidAdaptiveDistillationStrategy<T>);

    /// <inheritdoc />
    /// <remarks>The interpolation factor changes on the host after every training step, so each step runs on the eager tape.</remarks>
    public override bool SupportsCompiledTrainingPlan => false;

    /// <summary>
    /// Initializes a new instance of the <see cref="TaidAdaptiveDistillationStrategy{T}"/> class.
    /// </summary>
    /// <param name="temperature">Softmax temperature <c>T</c> applied to both interpolated and student logits (default 1, as in the paper).</param>
    /// <param name="alpha">Weight of the hard-label cross-entropy when labels are supplied (default 0: pure TAID objective).</param>
    /// <param name="initialInterpolation"><c>t_start</c> in <c>[0, 1]</c> (default 0.4; the paper uses 0.2 to 0.4).</param>
    /// <param name="maxInterpolation"><c>t_end</c> in <c>[t_start, 1]</c> (default 1).</param>
    /// <param name="interpolationStepRate">The step coefficient <c>alpha</c> in <c>(0, 1]</c> (default <c>5e-4</c>, the paper's value).</param>
    /// <param name="progressMomentum">The momentum <c>beta</c> in <c>[0, 1)</c> (default 0.99, the paper's value).</param>
    /// <param name="totalSteps">The planned number of training steps <c>N</c> for the linear floor <c>t_linear</c>; 0 disables the floor.</param>
    /// <param name="topK">Teacher classes kept by the sparse Top-K tail-bucket variant; 0 (default) uses the full vocabulary.</param>
    public TaidAdaptiveDistillationStrategy(
        double temperature = 1.0,
        double alpha = 0.0,
        double initialInterpolation = 0.4,
        double maxInterpolation = 1.0,
        double interpolationStepRate = 5e-4,
        double progressMomentum = 0.99,
        int totalSteps = 0,
        int topK = 0)
        : base(temperature, alpha)
    {
        if (double.IsNaN(initialInterpolation) || initialInterpolation < 0.0 || initialInterpolation > 1.0)
            throw new ArgumentOutOfRangeException(nameof(initialInterpolation), initialInterpolation, "InitialInterpolation must be in [0, 1].");
        if (double.IsNaN(maxInterpolation) || maxInterpolation < initialInterpolation || maxInterpolation > 1.0)
            throw new ArgumentOutOfRangeException(nameof(maxInterpolation), maxInterpolation, "MaxInterpolation must be in [InitialInterpolation, 1].");
        if (double.IsNaN(interpolationStepRate) || interpolationStepRate <= 0.0 || interpolationStepRate > 1.0)
            throw new ArgumentOutOfRangeException(nameof(interpolationStepRate), interpolationStepRate, "InterpolationStepRate must be in (0, 1].");
        if (double.IsNaN(progressMomentum) || progressMomentum < 0.0 || progressMomentum >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(progressMomentum), progressMomentum, "ProgressMomentum must be in [0, 1).");
        if (totalSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(totalSteps), totalSteps, "TotalSteps cannot be negative.");
        if (topK < 0)
            throw new ArgumentOutOfRangeException(nameof(topK), topK, "TopK cannot be negative.");

        _initialInterpolation = initialInterpolation;
        _maxInterpolation = maxInterpolation;
        _interpolationStepRate = interpolationStepRate;
        _progressMomentum = progressMomentum;
        _totalSteps = totalSteps;
        _topK = topK;
        _currentInterpolation = initialInterpolation;
    }

    /// <summary>Returns the schedule to its initial state (<c>t = t_start</c>, <c>m = 0</c>, <c>J_0 = infinity</c>).</summary>
    internal void ResetSchedule()
    {
        _currentInterpolation = _initialInterpolation;
        _momentum = 0.0;
        _previousObjective = null;
        _completedSteps = 0;
    }

    /// <inheritdoc />
    /// <remarks>
    /// When called on a recording gradient tape (a training step) the interpolation schedule advances once using this
    /// step's objective value; otherwise the schedule is left unchanged.
    /// </remarks>
    public override Tensor<T> ComputeLossTensor(
        Tensor<T> studentBatchOutput,
        Tensor<T> teacherBatchOutput,
        Tensor<T>? trueLabelsBatch = null,
        Tensor<int>? trueLabelIndices = null)
    {
        if (!SupportsTensorExecution)
            return base.ComputeLossTensor(studentBatchOutput, teacherBatchOutput, trueLabelsBatch, trueLabelIndices);

        bool training = !NoGradScope<T>.IsSuppressed && DifferentiableOps.IsRecording<T>();
        return ComputeTaidLoss(
            studentBatchOutput, teacherBatchOutput, trueLabelsBatch, trueLabelIndices, _currentInterpolation, advanceSchedule: training);
    }

    /// <inheritdoc />
    /// <remarks>Evaluates the loss at the current interpolation factor without advancing the schedule.</remarks>
    public override T ComputeLoss(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
        => EvaluateTensorLoss(
            studentBatchOutput, teacherBatchOutput, trueLabelsBatch,
            (s, t, y) => ComputeTaidLoss(s, t, y, null, _currentInterpolation, advanceSchedule: false));

    /// <inheritdoc />
    /// <remarks>The gradient the training tape applies at the current interpolation factor; the schedule is unchanged.</remarks>
    public override Matrix<T> ComputeGradient(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
        => DifferentiateTensorLoss(
            studentBatchOutput, teacherBatchOutput, trueLabelsBatch,
            (s, t, y) => ComputeTaidLoss(s, t, y, null, _currentInterpolation, advanceSchedule: false));

    internal Tensor<T> ComputeTaidLoss(
        Tensor<T> studentBatchOutput,
        Tensor<T> teacherBatchOutput,
        Tensor<T>? trueLabelsBatch,
        Tensor<int>? trueLabelIndices,
        double t,
        bool advanceSchedule)
    {
        var (rows, cols) = ResolveLogitPairShape(studentBatchOutput, teacherBatchOutput);
        var engine = Engine;
        var student2D = As2D(studentBatchOutput, rows, cols);
        double temperature = Temperature;
        T invTemperature = NumOps.FromDouble(1.0 / temperature);
        bool atTeacher = t >= 1.0 - TeacherEndpointTolerance;

        // Interpolated logits u = (1 - t) * stopgrad(z_S) + t * z_T; the target p_t = softmax(u / T) is a constant.
        Tensor<T> teacher2D;
        Tensor<T> interpolated;
        using (new NoGradScope<T>())
        {
            teacher2D = As2D(teacherBatchOutput, rows, cols);
            interpolated = atTeacher
                ? teacher2D
                : engine.TensorAddScaled(student2D, teacher2D, NumOps.FromDouble(1.0 - t), NumOps.FromDouble(t));
        }

        int k = _topK > 0 && _topK < cols ? _topK : 0;
        Tensor<T> soft;
        double? objective = null;
        if (k > 0)
        {
            Tensor<T> targetTop;
            Tensor<int> topIndices;
            using (new NoGradScope<T>())
            {
                _ = engine.TensorTopK(teacher2D, k, 1, out topIndices);
                var target = engine.TensorSoftmax(engine.TensorMultiplyScalar(interpolated, invTemperature), 1);
                targetTop = GatherRows(engine, target, topIndices, rows, cols, k);
            }

            // Un-renormalized interpolated probabilities at the teacher's top-K classes; the shared kernel adds the exact
            // remainder bucket (1 - M_t) * log(1 - M_S).
            soft = DistillationTensorEngineBridge<T>.SparseTopKTailDistillationLoss(
                engine, student2D, targetTop, topIndices, temperature: temperature, alpha: 0.0);
            if (advanceSchedule)
                objective = ReadScalar(soft);
        }
        else if (atTeacher)
        {
            soft = DistillationTensorEngineBridge<T>.DistillationKlCrossEntropy(
                engine, student2D, teacher2D, temperature: temperature, alpha: 0.0);
            if (advanceSchedule)
                objective = ReadScalar(soft);
        }
        else
        {
            soft = InterpolatedJensenGap(engine, student2D, teacher2D, invTemperature, t, rows);
            if (advanceSchedule)
            {
                using (new NoGradScope<T>())
                {
                    objective = ReadScalar(InterpolatedKl(engine, student2D, interpolated, invTemperature, rows));
                }
            }
        }

        if (objective is double value)
            AdvanceSchedule(value);

        return BlendWithHardLabels(soft, student2D, trueLabelsBatch, trueLabelIndices);
    }

    // T^2 / (1 - t) * mean_rows[(1 - t) LSE(a) + t LSE(b) - LSE((1 - t) a + t b)], a = z_S / T, b = z_T / T. Its gradient
    // with respect to z_S is T * (softmax(a) - softmax(u / T)), the detached-target TAID gradient.
    private Tensor<T> InterpolatedJensenGap(IEngine engine, Tensor<T> student2D, Tensor<T> teacher2D, T invTemperature, double t, int rows)
    {
        double temperature = Temperature;
        var a = engine.TensorMultiplyScalar(student2D, invTemperature);
        Tensor<T> b;
        Tensor<T> lseB;
        using (new NoGradScope<T>())
        {
            b = engine.TensorMultiplyScalar(teacher2D, invTemperature);
            lseB = RowLogSumExp(engine, b);
        }

        var u = engine.TensorAddScaled(a, b, NumOps.FromDouble(1.0 - t), NumOps.FromDouble(t));
        var lseA = RowLogSumExp(engine, a);
        var lseU = RowLogSumExp(engine, u);

        // (LSE(a) - LSE(u)) + t / (1 - t) * (LSE(b) - LSE(u)): differences first, then the (1 - t) division.
        var rowGap = engine.TensorAdd(
            engine.TensorSubtract(lseA, lseU),
            engine.TensorMultiplyScalar(engine.TensorSubtract(lseB, lseU), NumOps.FromDouble(t / (1.0 - t))));
        var sum = engine.ReduceSum(rowGap, new[] { 0, 1 }, keepDims: false);
        return engine.TensorMultiplyScalar(sum, NumOps.FromDouble(temperature * temperature / rows));
    }

    // T^2 * mean_rows KL(softmax(u / T) || softmax(z_S / T)): the paper's objective J, used for the schedule.
    private Tensor<T> InterpolatedKl(IEngine engine, Tensor<T> student2D, Tensor<T> interpolated, T invTemperature, int rows)
    {
        double temperature = Temperature;
        var logTarget = engine.TensorLogSoftmax(engine.TensorMultiplyScalar(interpolated, invTemperature), 1);
        var logStudent = engine.TensorLogSoftmax(engine.TensorMultiplyScalar(student2D, invTemperature), 1);
        var perClass = engine.TensorMultiply(engine.TensorExp(logTarget), engine.TensorSubtract(logTarget, logStudent));
        var sum = engine.ReduceSum(perClass, new[] { 0, 1 }, keepDims: false);
        return engine.TensorMultiplyScalar(sum, NumOps.FromDouble(temperature * temperature / rows));
    }

    // Row log-sum-exp as [rows, 1]: x_0 - log_softmax(x)_0, which is stable and whose gradient is softmax(x).
    private static Tensor<T> RowLogSumExp(IEngine engine, Tensor<T> x2D)
    {
        var first = engine.TensorNarrow(x2D, 1, 0, 1);
        var firstLogProb = engine.TensorNarrow(engine.TensorLogSoftmax(x2D, 1), 1, 0, 1);
        return engine.TensorSubtract(first, firstLogProb);
    }

    internal static Tensor<T> GatherRows(IEngine engine, Tensor<T> source2D, Tensor<int> indices2D, int rows, int cols, int k)
    {
        var flat = DistillationTensorEngineBridge<T>.BuildFlatTopIndices(engine, indices2D, rows, cols, k);
        return engine.Reshape(engine.TensorGather(engine.Reshape(source2D, new[] { rows * cols }), flat, 0), new[] { rows, k });
    }

    private double ReadScalar(Tensor<T> scalar) => scalar.Length > 0 ? NumOps.ToDouble(scalar.GetFlat(0)) : 0.0;

    // Algorithm 1 of the paper; t never decreases because alpha * sigmoid(m) * (1 - t) >= 0 for t <= 1.
    private void AdvanceSchedule(double objective)
    {
        if (double.IsNaN(objective) || double.IsInfinity(objective))
            return;

        double delta = _previousObjective is double previous
            ? (previous - objective) / (previous + ProgressEpsilon)
            : 1.0;
        _previousObjective = objective;
        _momentum = _progressMomentum * _momentum + (1.0 - _progressMomentum) * delta;
        _completedSteps++;

        double sigmoid = 1.0 / (1.0 + Math.Exp(-_momentum));
        double adaptive = _currentInterpolation + _interpolationStepRate * sigmoid * (1.0 - _currentInterpolation);
        double linear = _totalSteps > 0
            ? _initialInterpolation + (_maxInterpolation - _initialInterpolation) * Math.Min(1.0, (double)_completedSteps / _totalSteps)
            : _initialInterpolation;
        _currentInterpolation = Math.Min(_maxInterpolation, Math.Max(_currentInterpolation, Math.Max(linear, adaptive)));
    }
}
