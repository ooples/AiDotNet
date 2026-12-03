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
/// Token-level speculative distillation with a contrastive skew-KL objective: the student's proposal at each position
/// is verified against the teacher's top-K candidates, every position is pulled toward the teacher with a skew forward
/// KL, and positions whose token the student proposed (and the teacher accepted) are additionally pushed away from
/// mass the teacher does not support with a skew reverse KL.
/// </summary>
/// <typeparam name="T">The numeric type for calculations (for example, <see cref="float"/> or <see cref="double"/>).</typeparam>
/// <remarks>
/// <para>
/// <b>Speculative verification (SKD, Xu et al., ICLR 2025).</b> In speculative knowledge distillation the student
/// proposes tokens and the teacher keeps a proposal only if it lies among the teacher's top-K tokens; a rejected
/// proposal is replaced by a token from the teacher. A distillation strategy sees the logits of each position rather
/// than the sampling loop, so this strategy applies the verification rule to the student's greedy proposal
/// <c>argmax(z_S)</c> at every row: a row is <i>accepted</i> (its token is student-generated) when that proposal is in
/// the teacher's top-<c>acceptanceTopK</c> set, and otherwise it is <i>rejected</i> (its token is teacher-generated).
/// </para>
/// <para>
/// <b>Contrastive skew-KL (DistiLLM-2, Ko et al., ICML 2025).</b> With teacher <c>p = softmax(z_T / T)</c>, student
/// <c>q = softmax(z_S / T)</c> and skew <c>a</c> in <c>(0, 1)</c>, the skew forward KL is
/// <c>SKL = KL(p || a p + (1 - a) q)</c> and the skew reverse KL is <c>SRKL = KL(q || (1 - a) p + a q)</c>. DistiLLM-2
/// applies SKL to teacher-supported tokens (a pulling-up effect) and SRKL to student-generated tokens (a pushing-down
/// effect), weighted <c>(1 - beta)</c> and <c>beta</c>. Here every row contributes <c>(1 - beta) * SKL</c> (the
/// teacher supervises every position, as the per-position divergence of SKD), and accepted rows add
/// <c>beta * SRKL</c>; the soft loss is <c>T^2 * mean_rows[(1 - beta) SKL + beta * accepted * SRKL]</c>. Gradients
/// flow through the student inside both mixtures, as in the papers. SRKL is bounded: since <c>(1 - a) p + a q &gt;= a q</c>,
/// <c>SRKL &lt;= -log(a)</c>, so the reverse term can never diverge where the teacher assigns no mass.
/// </para>
/// <para>
/// <b>Sparse Top-K forward term.</b> With <c>topK &gt; 0</c> the SKL term is the exact <c>(K + 1)</c>-outcome KL over
/// the teacher's top-K classes plus one remainder bucket, evaluated by the shared sparse tail-bucket kernel against the
/// mixture <c>a p + (1 - a) q</c>: the targets are the teacher probabilities at its top-K indices <b>without
/// renormalization</b>, and the tail bucket carries <c>(1 - M_T) * log(1 - M_mix)</c>. Renormalizing the top-K targets
/// would assign the tail zero mass and starve every non-top-K class.
/// </para>
/// <para>
/// The acceptance decision is piecewise constant in the student logits and carries no gradient; when hard labels are
/// supplied the result is blended as <c>Alpha * CE + (1 - Alpha) * soft</c>.
/// </para>
/// <para><b>References:</b></para>
/// <list type="bullet">
/// <item><description>Wenda Xu et al., "Speculative Knowledge Distillation: Bridging the Teacher-Student Gap Through
/// Interleaved Sampling", ICLR 2025, arXiv:2410.11325.</description></item>
/// <item><description>Jongwoo Ko, Tianyi Chen, Sungnyun Kim, Tianyu Ding, Luming Liang, Ilya Zharkov, Se-Young Yun,
/// "DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs", ICML 2025, arXiv:2503.07067.</description></item>
/// </list>
/// <example>
/// <code>
/// var strategy = new SpeculativeContrastiveDistillationStrategy&lt;float&gt;(
///     temperature: 1.0,
///     acceptanceTopK: 25,
///     skew: 0.1,
///     reverseWeight: 0.5);
/// var studentLogits = new Matrix&lt;float&gt;(new float[,] { { 2.1f, -0.5f, 0.1f, -0.2f } });
/// var teacherLogits = new Matrix&lt;float&gt;(new float[,] { { -1.2f, 2.5f, 1.0f, -0.4f } });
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
[ResearchPaper("Speculative Knowledge Distillation: Bridging the Teacher-Student Gap Through Interleaved Sampling",
    "https://arxiv.org/abs/2410.11325",
    Year = 2025,
    Authors = "Wenda Xu, Rujun Han, Zifeng Wang, Long T. Le, Dhruv Madeka, Lei Li, William Yang Wang, Rishabh Agarwal, Chen-Yu Lee, Tomas Pfister")]
[ResearchPaper("DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs",
    "https://arxiv.org/abs/2503.07067",
    Year = 2025,
    Authors = "Jongwoo Ko, Tianyi Chen, Sungnyun Kim, Tianyu Ding, Luming Liang, Ilya Zharkov, Se-Young Yun")]
[ComponentType(ComponentType.DistillationStrategy)]
[PipelineStage(PipelineStage.Training)]
public class SpeculativeContrastiveDistillationStrategy<T> : DistillationStrategyBase<T>
{
    // Floor for the skew mixtures before their log (see ComputeLoss).
    private const double MixtureFloor = 1e-30;

    private readonly int _acceptanceTopK;
    private readonly double _skew;
    private readonly double _reverseWeight;
    private readonly int _topK;
    private Tensor<T>? _lastAccepted;

    /// <summary>Gets the size of the teacher's candidate set a student proposal must fall in to be accepted.</summary>
    public int AcceptanceTopK => _acceptanceTopK;

    /// <summary>Gets the skew <c>a</c> of both skew divergences.</summary>
    public double Skew => _skew;

    /// <summary>Gets the weight <c>beta</c> of the skew reverse KL (the skew forward KL has weight <c>1 - beta</c>).</summary>
    public double ReverseWeight => _reverseWeight;

    /// <summary>Gets the number of teacher classes kept by the sparse Top-K forward term (<c>0</c> = full vocabulary).</summary>
    public int TopK => _topK;

    /// <summary>The fraction of rows accepted in the most recent loss evaluation (<c>NaN</c> before any).</summary>
    internal double LastAcceptanceRate
    {
        get
        {
            var accepted = _lastAccepted;
            if (accepted is null || accepted.Length == 0) return double.NaN;
            return NumOps.ToDouble(Engine.TensorSum(accepted)) / accepted.Length;
        }
    }

    /// <inheritdoc />
    public override bool SupportsTensorExecution => GetType() == typeof(SpeculativeContrastiveDistillationStrategy<T>);

    /// <inheritdoc />
    /// <remarks>The acceptance mask is recomputed from each step's logits on the eager tape.</remarks>
    public override bool SupportsCompiledTrainingPlan => false;

    /// <summary>
    /// Initializes a new instance of the <see cref="SpeculativeContrastiveDistillationStrategy{T}"/> class.
    /// </summary>
    /// <param name="temperature">Softmax temperature <c>T</c> for both distributions (default 1).</param>
    /// <param name="alpha">Weight of the hard-label cross-entropy when labels are supplied (default 0).</param>
    /// <param name="acceptanceTopK">Teacher candidate-set size for accepting a student proposal (default 25, the SKD paper's value).</param>
    /// <param name="skew">Skew <c>a</c> in <c>(0, 1)</c> of both skew divergences (default 0.1, within DistiLLM-2's recommended 0.1 to 0.3).</param>
    /// <param name="reverseWeight">Weight <c>beta</c> in <c>[0, 1]</c> of the skew reverse KL (default 0.5, DistiLLM-2's equal weighting).</param>
    /// <param name="topK">Teacher classes kept by the sparse Top-K tail-bucket forward term; 0 (default) uses the full vocabulary.</param>
    public SpeculativeContrastiveDistillationStrategy(
        double temperature = 1.0,
        double alpha = 0.0,
        int acceptanceTopK = 25,
        double skew = 0.1,
        double reverseWeight = 0.5,
        int topK = 0)
        : base(temperature, alpha)
    {
        if (acceptanceTopK < 1)
            throw new ArgumentOutOfRangeException(nameof(acceptanceTopK), acceptanceTopK, "AcceptanceTopK must be at least 1.");
        if (double.IsNaN(skew) || skew <= 0.0 || skew >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(skew), skew, "Skew must be in (0, 1).");
        if (double.IsNaN(reverseWeight) || reverseWeight < 0.0 || reverseWeight > 1.0)
            throw new ArgumentOutOfRangeException(nameof(reverseWeight), reverseWeight, "ReverseWeight must be in [0, 1].");
        if (topK < 0)
            throw new ArgumentOutOfRangeException(nameof(topK), topK, "TopK cannot be negative.");

        _acceptanceTopK = acceptanceTopK;
        _skew = skew;
        _reverseWeight = reverseWeight;
        _topK = topK;
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeLossTensor(
        Tensor<T> studentBatchOutput,
        Tensor<T> teacherBatchOutput,
        Tensor<T>? trueLabelsBatch = null,
        Tensor<int>? trueLabelIndices = null)
    {
        if (!SupportsTensorExecution)
            return base.ComputeLossTensor(studentBatchOutput, teacherBatchOutput, trueLabelsBatch, trueLabelIndices);

        return ComputeSpeculativeLoss(studentBatchOutput, teacherBatchOutput, trueLabelsBatch, trueLabelIndices);
    }

    /// <inheritdoc />
    public override T ComputeLoss(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
        => EvaluateTensorLoss(
            studentBatchOutput, teacherBatchOutput, trueLabelsBatch,
            (s, t, y) => ComputeSpeculativeLoss(s, t, y, null));

    /// <inheritdoc />
    public override Matrix<T> ComputeGradient(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
        => DifferentiateTensorLoss(
            studentBatchOutput, teacherBatchOutput, trueLabelsBatch,
            (s, t, y) => ComputeSpeculativeLoss(s, t, y, null));

    private Tensor<T> ComputeSpeculativeLoss(
        Tensor<T> studentBatchOutput,
        Tensor<T> teacherBatchOutput,
        Tensor<T>? trueLabelsBatch,
        Tensor<int>? trueLabelIndices)
    {
        var (rows, cols) = ResolveLogitPairShape(studentBatchOutput, teacherBatchOutput);
        var engine = Engine;
        var student2D = As2D(studentBatchOutput, rows, cols);
        double temperature = Temperature;
        T invTemperature = NumOps.FromDouble(1.0 / temperature);
        T a = NumOps.FromDouble(_skew);
        T oneMinusA = NumOps.FromDouble(1.0 - _skew);

        var logQ = engine.TensorLogSoftmax(engine.TensorMultiplyScalar(student2D, invTemperature), 1);
        var q = engine.TensorExp(logQ);

        Tensor<T> teacher2D;
        Tensor<T> p;
        Tensor<T> accepted;
        using (new NoGradScope<T>())
        {
            teacher2D = As2D(teacherBatchOutput, rows, cols);
            p = engine.TensorSoftmax(engine.TensorMultiplyScalar(teacher2D, invTemperature), 1);
            accepted = AcceptedRows(engine, student2D, teacher2D, rows, cols);
            _lastAccepted = accepted;
        }

        // Skew forward KL against the mixture a p + (1 - a) q, through the shared distillation kernels: their log-softmax
        // of log(mixture) is the mixture itself (it sums to one), so the kernels' student input is log(mixture) at T = 1.
        // Floor the mixture before the log: for a class where both p and q underflow to 0 (padded or masked slots in
        // float), log(0) = -inf and 0 * -inf = NaN would poison the whole batch. 1e-30 is above float's smallest
        // normal and below any class with real mass.
        var logForwardMixture = engine.TensorLog(engine.TensorClamp(engine.TensorAddScaled(p, q, a, oneMinusA), NumOps.FromDouble(MixtureFloor), NumOps.One));
        int k = _topK > 0 && _topK < cols ? _topK : 0;
        Tensor<T> forward;
        if (k > 0)
        {
            Tensor<T> teacherTop;
            Tensor<int> topIndices;
            using (new NoGradScope<T>())
            {
                _ = engine.TensorTopK(teacher2D, k, 1, out topIndices);
                teacherTop = TaidAdaptiveDistillationStrategy<T>.GatherRows(engine, p, topIndices, rows, cols, k);
            }

            forward = DistillationTensorEngineBridge<T>.SparseTopKTailDistillationLoss(
                engine, logForwardMixture, teacherTop, topIndices, temperature: 1.0, alpha: 0.0);
        }
        else
        {
            // softmax(z_T / T) = p, so the scaled teacher logits are the kernel's teacher input at T = 1.
            Tensor<T> scaledTeacher;
            using (new NoGradScope<T>())
            {
                scaledTeacher = engine.TensorMultiplyScalar(teacher2D, invTemperature);
            }

            forward = DistillationTensorEngineBridge<T>.DistillationKlCrossEntropy(
                engine, logForwardMixture, scaledTeacher, temperature: 1.0, alpha: 0.0);
        }

        Tensor<T> soft = engine.TensorMultiplyScalar(forward, NumOps.FromDouble(1.0 - _reverseWeight));
        if (_reverseWeight > 0.0)
        {
            // Skew reverse KL(q || (1 - a) p + a q) on accepted (student-generated) rows; bounded by -log(a).
            var logReverseMixture = engine.TensorLog(engine.TensorClamp(engine.TensorAddScaled(p, q, oneMinusA, a), NumOps.FromDouble(MixtureFloor), NumOps.One));
            var reverseRows = engine.ReduceSum(
                engine.TensorMultiply(q, engine.TensorSubtract(logQ, logReverseMixture)), new[] { 1 }, keepDims: true);
            var reverseSum = engine.ReduceSum(engine.TensorMultiply(reverseRows, accepted), new[] { 0, 1 }, keepDims: false);
            soft = engine.TensorAdd(soft, engine.TensorMultiplyScalar(reverseSum, NumOps.FromDouble(_reverseWeight / rows)));
        }

        soft = engine.TensorMultiplyScalar(soft, NumOps.FromDouble(temperature * temperature));
        return BlendWithHardLabels(soft, student2D, trueLabelsBatch, trueLabelIndices);
    }

    // 1 where the student's greedy proposal lies in the teacher's top-AcceptanceTopK classes, else 0, as [rows, 1].
    private Tensor<T> AcceptedRows(IEngine engine, Tensor<T> student2D, Tensor<T> teacher2D, int rows, int cols)
    {
        int candidates = Math.Min(_acceptanceTopK, cols);
        if (candidates >= cols)
            return Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.One);

        _ = engine.TensorTopK(teacher2D, candidates, 1, out var candidateIndices);
        _ = engine.TensorTopK(student2D, 1, 1, out var proposal);
        var candidateMask = engine.TensorScatter(
            new Tensor<T>(new[] { rows, cols }),
            candidateIndices,
            Tensor<T>.CreateDefault(new[] { rows, candidates }, NumOps.One),
            1);
        return TaidAdaptiveDistillationStrategy<T>.GatherRows(engine, candidateMask, proposal, rows, cols, 1);
    }
}
