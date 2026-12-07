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
/// Sparse Top-K knowledge distillation with an exact <c>(K + 1)</c>-th remainder tail bucket that prevents
/// pathological tail starvation on large-vocabulary language, speech, and multimodal models.
/// </summary>
/// <typeparam name="T">The numeric type for calculations (for example, <see cref="float"/> or <see cref="double"/>).</typeparam>
/// <remarks>
/// <para>
/// When distilling over a large vocabulary <c>V</c> (such as <c>32K–256K</c> tokens) from only the teacher's
/// top-<c>K</c> logits per token, naively renormalizing the teacher's top-<c>K</c> probabilities to sum to <c>1</c>
/// (<c>q_T(tail) = 0</c>) while normalizing the student over all <c>V</c> classes forces <c>V - K</c> tail logits
/// toward <c>-infinity</c>, severely degrading <c>T = 1</c> perplexity whenever a held-out token falls outside the
/// teacher's top-<c>K</c> set.
/// </para>
/// <para>
/// This strategy evaluates the exact coarse-grained <c>(K + 1)</c>-outcome Kullback-Leibler divergence over
/// <c>{top_1, ..., top_K, Tail}</c> using vectorized <see cref="IEngine"/> log-domain tensor operations, preserving
/// the teacher's un-renormalized full-vocabulary top-<c>K</c> probabilities <c>q_{T,j} = softmax_V(z_T / T)[idx_j]</c>
/// together with the exact remainder tail mass <c>q_{T,tail} = 1 - sum_{j=1}^K q_{T,j}</c> matched against the
/// log-sum-exp of unselected student log-probabilities. By the data-processing inequality,
/// <c>KL_{K+1}(q_T || p_S) &gt;= 0</c> with <c>KL_{K+1} = 0</c> at <c>z_S = z_T + c</c>.
/// </para>
/// <example>
/// <code>
/// // One token, three classes. Keep the teacher's top two classes and group the third in the tail.
/// var studentLogits = new Matrix&lt;float&gt;(new float[,] { { 0.5f, 1.2f, -0.3f } });
/// var teacherLogits = new Matrix&lt;float&gt;(new float[,] { { 0.1f, 2.0f, -0.8f } });
/// var trueLabels = new Matrix&lt;float&gt;(new float[,] { { 0f, 1f, 0f } });
/// var strategy = new SparseTopKTailBucketDistillationStrategy&lt;float&gt;(topK: 2, temperature: 2.0, alpha: 0.5);
/// float loss = strategy.ComputeLoss(studentLogits, teacherLogits, trueLabels);
/// Matrix&lt;float&gt; grad = strategy.ComputeGradient(studentLogits, teacherLogits, trueLabels);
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
[ResearchPaper("Distilling the Knowledge in a Neural Network",
    "https://arxiv.org/abs/1503.02531",
    Year = 2015,
    Authors = "Geoffrey Hinton, Oriol Vinyals, Jeff Dean")]
[ComponentType(ComponentType.DistillationStrategy)]
[PipelineStage(PipelineStage.Training)]
public class SparseTopKTailBucketDistillationStrategy<T> : DistillationStrategyBase<T>
{
    private static readonly bool NeedsDoublePrecision = typeof(T) != typeof(float) && typeof(T) != typeof(double);
    private readonly int _topK;
    private double _pullOffConfidenceThreshold = 0.50;
    private double _contrastiveSkewAlpha = 0.10;
    private double _contrastivePenaltyBeta = 0.25;

    /// <summary>
    /// Gets the maximum number of top teacher classes retained explicitly before aggregating the remainder into the tail bucket.
    /// </summary>
    public int TopK => _topK;

    /// <summary>
    /// Gets or sets whether pull-off-safe capacity-gap gating is enabled. When enabled alongside ground-truth labels,
    /// teacher KL pressure is smoothly attenuated on tokens where the student already predicts the gold class with
    /// confidence above <see cref="PullOffConfidenceThreshold"/>, preventing extreme-gap teacher pull-off interference.
    /// </summary>
    public bool UsePullOffSafeGating { get; set; }

    /// <summary>
    /// Gets or sets the student gold-class confidence threshold <c>τ ∈ (0, 1)</c> above which pull-off-safe gating
    /// attenuates teacher KL pressure (default <c>0.50</c>).
    /// </summary>
    public double PullOffConfidenceThreshold
    {
        get => _pullOffConfidenceThreshold;
        set
        {
            if (double.IsNaN(value) || double.IsInfinity(value) || value <= 0.0 || value >= 1.0)
                throw new ArgumentOutOfRangeException(nameof(value), value, "PullOffConfidenceThreshold must be strictly in (0, 1).");
            _pullOffConfidenceThreshold = value;
        }
    }

    /// <summary>
    /// Gets or sets whether DistiLLM-2 contrastive skew-KL suppression is enabled, penalizing overconfident student
    /// probability excess above the skew-interpolated target <c>(1 - α) p_T + α p_S</c>.
    /// </summary>
    public bool UseContrastiveSkewKL { get; set; }

    /// <summary>
    /// Gets or sets the skew interpolation weight <c>α ∈ (0, 1)</c> for contrastive skew-KL (default <c>0.10</c>).
    /// </summary>
    public double ContrastiveSkewAlpha
    {
        get => _contrastiveSkewAlpha;
        set
        {
            if (double.IsNaN(value) || double.IsInfinity(value) || value <= 0.0 || value >= 1.0)
                throw new ArgumentOutOfRangeException(nameof(value), value, "ContrastiveSkewAlpha must be strictly in (0, 1).");
            _contrastiveSkewAlpha = value;
        }
    }

    /// <summary>
    /// Gets or sets the non-negative weight <c>β</c> on the contrastive skew excess penalty (default <c>0.25</c>).
    /// </summary>
    public double ContrastivePenaltyBeta
    {
        get => _contrastivePenaltyBeta;
        set
        {
            if (double.IsNaN(value) || double.IsInfinity(value) || value < 0.0)
                throw new ArgumentOutOfRangeException(nameof(value), value, "ContrastivePenaltyBeta must be finite and non-negative.");
            _contrastivePenaltyBeta = value;
        }
    }

    /// <summary>
    /// Gets or sets a value indicating whether training performs host-synchronizing value range and uniqueness scans on
    /// pre-extracted sparse targets every step. Defaults to <c>false</c> so GPU and compiled training loops execute with zero
    /// device-to-host synchronization; shape and rank invariants are always checked. Setting it turns compiled training
    /// plans off, since a replayed plan cannot run the scans. Targets passed directly to
    /// <see cref="ComputeLossFromSparseTargetsTensor"/> come from the caller and are always scanned.
    /// </summary>
    public bool ValidateSparseTargetsEachStep { get; set; }

    /// <inheritdoc />
    /// <remarks>
    /// Only this type's own tensor objective is known to match its matrix <c>ComputeLoss</c>/<c>ComputeGradient</c>. A
    /// derived strategy that overrides those would otherwise be trained against this type's objective instead, so a
    /// subclass opts in by overriding this property once its tensor path matches its matrix overrides.
    /// </remarks>
    public override bool SupportsTensorExecution => GetType() == typeof(SparseTopKTailBucketDistillationStrategy<T>);

    /// <inheritdoc />
    /// <remarks>Off while <see cref="ValidateSparseTargetsEachStep"/> is set: a replayed plan cannot run the host checks.</remarks>
    public override bool SupportsCompiledTrainingPlan => SupportsTensorExecution && !ValidateSparseTargetsEachStep;

    /// <summary>
    /// Initializes a new instance of the <see cref="SparseTopKTailBucketDistillationStrategy{T}"/> class.
    /// </summary>
    /// <param name="topK">Number of top teacher classes per sample to retain explicitly (must be positive).</param>
    /// <param name="temperature">Softmax temperature <c>T &gt; 0</c> (default <c>2.0</c>).</param>
    /// <param name="alpha">Blend weight in <c>[0, 1]</c> on hard-label cross-entropy when labels are supplied (default <c>0.5</c>).</param>
    public SparseTopKTailBucketDistillationStrategy(
        int topK = 64,
        double temperature = 2.0,
        double alpha = 0.5)
        : base(temperature, alpha)
    {
        if (topK <= 0)
            throw new ArgumentOutOfRangeException(nameof(topK), topK, "TopK must be at least 1.");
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
        {
            return base.ComputeLossTensor(studentBatchOutput, teacherBatchOutput, trueLabelsBatch, trueLabelIndices);
        }

        if (studentBatchOutput is null) throw new ArgumentNullException(nameof(studentBatchOutput));
        if (teacherBatchOutput is null) throw new ArgumentNullException(nameof(teacherBatchOutput));
        int studentCols = studentBatchOutput.Rank <= 1 ? studentBatchOutput.Length : studentBatchOutput.Shape[studentBatchOutput.Rank - 1];
        int teacherCols = teacherBatchOutput.Rank <= 1 ? teacherBatchOutput.Length : teacherBatchOutput.Shape[teacherBatchOutput.Rank - 1];
        if (teacherCols != studentCols || teacherBatchOutput.Length != studentBatchOutput.Length)
        {
            throw new ArgumentException(
                $"Teacher logits [{string.Join(",", teacherBatchOutput.Shape.ToArray())}] must have the student's vocabulary and rows "
                + $"[{string.Join(",", studentBatchOutput.Shape.ToArray())}].",
                nameof(teacherBatchOutput));
        }

        Tensor<T> topProbs;
        Tensor<int> topIndices;
        using (new NoGradScope<T>())
        {
            (topProbs, topIndices) = ExtractTopKTargetsTensor(teacherBatchOutput);
        }

        return ComputeLossFromSparseTargetsTensorCore(
            studentBatchOutput,
            topProbabilities: topProbs,
            topIndices: topIndices,
            trueLabelsBatch: trueLabelsBatch,
            trueLabelIndices: trueLabelIndices,
            precomputedFlatTopIndices: null,
            validateContents: false);
    }

    /// <summary>
    /// Extracts un-renormalized full-vocabulary teacher top-<c>K</c> probabilities and indices directly as device-resident tensors.
    /// </summary>
    /// <param name="teacherBatchOutput">Teacher logits of shape <c>[..., numClasses]</c>.</param>
    /// <returns>Tuple of <c>(TopProbabilities, TopIndices)</c> of shape <c>[..., effectiveK]</c>.</returns>
    public (Tensor<T> TopProbabilities, Tensor<int> TopIndices) ExtractTopKTargetsTensor(Tensor<T> teacherBatchOutput)
    {
        if (teacherBatchOutput is null) throw new ArgumentNullException(nameof(teacherBatchOutput));
        int cols = teacherBatchOutput.Rank <= 1
            ? teacherBatchOutput.Length
            : teacherBatchOutput.Shape[teacherBatchOutput.Rank - 1];
        if (teacherBatchOutput.Length == 0 || cols <= 0)
            throw new ArgumentException("Teacher output tensor must have positive dimensions.", nameof(teacherBatchOutput));

        int k = Math.Min(_topK, cols);
        return DistillationTensorEngineBridge<T>.TemperatureSoftmaxTopK(Engine, teacherBatchOutput, Temperature, k);
    }

    /// <summary>
    /// Top-<c>K</c> targets for a student whose classes are the first <paramref name="classLimit"/> of the teacher's
    /// (a teacher output padded past the shared class set). The probabilities are the teacher's full-width
    /// <c>softmax(z / T)</c>, so they keep their meaning; the indices are drawn from classes below
    /// <paramref name="classLimit"/> only, and the mass on the excluded classes stays outside the top-<c>K</c>, where the
    /// tail bucket (<c>1 - sum p</c>) carries it. A <paramref name="classLimit"/> at or past the teacher's width is the
    /// plain extraction.
    /// </summary>
    internal (Tensor<T> TopProbabilities, Tensor<int> TopIndices) ExtractTopKTargetsTensor(Tensor<T> teacherBatchOutput, int classLimit)
    {
        if (teacherBatchOutput is null) throw new ArgumentNullException(nameof(teacherBatchOutput));
        int axis = teacherBatchOutput.Rank <= 1 ? 0 : teacherBatchOutput.Rank - 1;
        int cols = teacherBatchOutput.Rank <= 1 ? teacherBatchOutput.Length : teacherBatchOutput.Shape[axis];
        if (classLimit <= 0 || classLimit >= cols) return ExtractTopKTargetsTensor(teacherBatchOutput);

        var scaled = Temperature == 1.0
            ? teacherBatchOutput
            : Engine.TensorMultiplyScalar(teacherBatchOutput, NumOps.FromDouble(1.0 / Temperature));
        // Mass of the kept classes under the full-width softmax, per row: [..., 1]. Summed directly rather than as
        // 1 - excluded, which cancels to zero when the excluded classes hold all but a sliver of the mass.
        var logProbs = Engine.TensorLogSoftmax(scaled, axis);
        var retained = Engine.TensorNarrow(logProbs, axis, 0, classLimit);
        var keptMass = Engine.ReduceSum(Engine.TensorExp(retained), new[] { axis }, keepDims: true);

        // Top-K of the kept classes (renormalised over them by the extraction), scaled back to full-width mass.
        var kept = Engine.TensorNarrow(teacherBatchOutput, axis, 0, classLimit);
        int k = Math.Min(_topK, classLimit);
        var (keptProbs, indices) = DistillationTensorEngineBridge<T>.TemperatureSoftmaxTopK(Engine, kept, Temperature, k);
        var probs = Engine.TensorMultiply(keptProbs, Engine.TensorBroadcastTo(keptMass, keptProbs.Shape.ToArray()));
        return (probs, indices);
    }

    /// <summary>
    /// Computes the batch-averaged <c>(K + 1)</c>-outcome tail-bucket sparse distillation loss directly from pre-extracted
    /// device-resident top-<c>K</c> teacher targets without host synchronization.
    /// </summary>
    public Tensor<T> ComputeLossFromSparseTargetsTensor(
        Tensor<T> studentBatchOutput,
        Tensor<T> topProbabilities,
        Tensor<int> topIndices,
        Tensor<T>? trueLabelsBatch = null,
        Tensor<int>? trueLabelIndices = null)
    {
        return ComputeLossFromSparseTargetsTensorCore(
            studentBatchOutput,
            topProbabilities,
            topIndices,
            trueLabelsBatch,
            trueLabelIndices,
            precomputedFlatTopIndices: null,
            validateContents: true);
    }

    internal Tensor<T> ComputeLossFromSparseTargetsTensorCore(
        Tensor<T> studentBatchOutput,
        Tensor<T> topProbabilities,
        Tensor<int> topIndices,
        Tensor<T>? trueLabelsBatch,
        Tensor<int>? trueLabelIndices,
        Tensor<int>? precomputedFlatTopIndices,
        bool validateContents)
    {
        if (studentBatchOutput is null) throw new ArgumentNullException(nameof(studentBatchOutput));
        if (topProbabilities is null) throw new ArgumentNullException(nameof(topProbabilities));
        if (topIndices is null) throw new ArgumentNullException(nameof(topIndices));

        int cols = studentBatchOutput.Rank <= 1
            ? studentBatchOutput.Length
            : studentBatchOutput.Shape[studentBatchOutput.Rank - 1];
        if (studentBatchOutput.Length == 0 || cols <= 0)
            throw new ArgumentException("Student output must have positive dimensions.", nameof(studentBatchOutput));
        int rows = studentBatchOutput.Length / cols;
        int k = topProbabilities.Rank <= 1
            ? topProbabilities.Length / rows
            : topProbabilities.Shape[topProbabilities.Rank - 1];
        if (k <= 0 || k > cols || topProbabilities.Length != rows * k || topIndices.Length != rows * k
            || (topIndices.Rank >= 2 && topIndices.Shape[topIndices.Rank - 1] != k))
        {
            throw new ArgumentException(
                $"Sparse Top-K targets must be {rows} rows of K in [1, {cols}] classes with matching topIndices; got probabilities "
                + $"[{string.Join(",", topProbabilities.Shape.ToArray())}] and indices [{string.Join(",", topIndices.Shape.ToArray())}].");
        }

        if (validateContents)
        {
            // A compiled plan replays without re-running host checks, so a requested check cannot be honored inside a
            // capture: ValidateSparseTargetsEachStep turns compiled plans off, and callers capturing their own plan
            // validate the targets before capture.
            if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
            {
                throw new InvalidOperationException(
                    "Sparse target contents cannot be validated inside a compiled-plan capture. Validate the targets before "
                    + "capturing, or call the loss outside the capture.");
            }

            using (new NoGradScope<T>())
            {
                var idx2D = topIndices.Rank == 2 && topIndices.Shape[0] == rows && topIndices.Shape[1] == k
                    ? topIndices
                    : topIndices.Reshape(new[] { rows, k });
                var probs2D = topProbabilities.Rank == 2 && topProbabilities.Shape[0] == rows && topProbabilities.Shape[1] == k
                    ? topProbabilities
                    : Engine.Reshape(topProbabilities, new[] { rows, k });
                ValidateSparseTargetContentsOnHost(rows, cols, k, idx2D, probs2D);
            }
        }

        bool hasLabels = (trueLabelsBatch is not null && trueLabelsBatch.Length > 0)
            || (trueLabelIndices is not null && trueLabelIndices.Length > 0);
        bool gated = UsePullOffSafeGating && hasLabels && Alpha < 1.0;
        var logits2D = Engine.Reshape(studentBatchOutput, new[] { rows, cols });
        var topIdx2D = topIndices.Rank == 2 && topIndices.Shape[0] == rows && topIndices.Shape[1] == k
            ? topIndices
            : topIndices.Reshape(new[] { rows, k });
        var qTop2D = Engine.Reshape(topProbabilities, new[] { rows, k });

        Tensor<T> result;
        if (!gated)
        {
            result = DistillationTensorEngineBridge<T>.SparseTopKTailDistillationLoss(
                Engine,
                studentBatchOutput,
                topProbabilities,
                topIndices,
                trueTargets: trueLabelsBatch,
                trueTargetIndices: trueLabelIndices,
                temperature: Temperature,
                alpha: Alpha,
                precomputedFlatTopIndices: precomputedFlatTopIndices,
                componentAccumulator: ComponentAccumulator);
        }
        else
        {
            // Pull-off-safe gating attenuates only the teacher term, row by row: Alpha * hard + (1 - Alpha) * mean_r(g_r s_r).
            // The hard cross-entropy (the bridge at alpha = 1, which also reports the ungated KL / CE components) is
            // never gated, and each row's soft KL is scaled by that row's own gate before the mean.
            var gate = PullOffGate(logits2D, trueLabelsBatch, trueLabelIndices, rows, cols);
            var gatedSoft = Engine.ReduceMean(
                Engine.TensorMultiply(SoftTermPerRow(logits2D, qTop2D, topIdx2D, rows, cols, k), gate),
                new[] { 0, 1 },
                keepDims: false);
            result = Engine.TensorMultiplyScalar(gatedSoft, NumOps.FromDouble(1.0 - Alpha));
            if (Alpha > 0.0 || ComponentAccumulator is not null)
            {
                var hard = DistillationTensorEngineBridge<T>.SparseTopKTailDistillationLoss(
                    Engine,
                    studentBatchOutput,
                    topProbabilities,
                    topIndices,
                    trueTargets: trueLabelsBatch,
                    trueTargetIndices: trueLabelIndices,
                    temperature: Temperature,
                    alpha: 1.0,
                    precomputedFlatTopIndices: precomputedFlatTopIndices,
                    componentAccumulator: ComponentAccumulator);
                if (Alpha > 0.0)
                {
                    result = Engine.TensorAdd(
                        Engine.Reshape(result, hard.Shape.ToArray()),
                        Engine.TensorMultiplyScalar(hard, NumOps.FromDouble(Alpha)));
                }
            }
        }

        if (UseContrastiveSkewKL && _contrastivePenaltyBeta > 0.0)
        {
            // DistiLLM-2 skew suppression: penalize the student's top-K probability in excess of the skewed target
            // (1 - a) q + a p. The student's top-K probabilities are read along the teacher's indices inside the graph,
            // so a compiled step reads each batch's own indices.
            var studentProbs2D = Engine.TensorSoftmax(
                Temperature == 1.0 ? logits2D : Engine.TensorMultiplyScalar(logits2D, NumOps.FromDouble(1.0 / Temperature)), 1);
            var gatheredStudent = Engine.TensorTakeAlongDim(studentProbs2D, topIdx2D, 1);
            var skewTarget = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(qTop2D, NumOps.FromDouble(1.0 - _contrastiveSkewAlpha)),
                Engine.TensorMultiplyScalar(gatheredStudent, NumOps.FromDouble(_contrastiveSkewAlpha)));
            var excess = Engine.TensorMax(Engine.TensorSubtract(gatheredStudent, skewTarget), NumOps.Zero);
            var penalty = Engine.ReduceMean(Engine.TensorMultiply(excess, excess), new[] { 0, 1 }, keepDims: false);
            result = Engine.TensorAdd(
                result,
                Engine.Reshape(Engine.TensorMultiplyScalar(penalty, NumOps.FromDouble(_contrastivePenaltyBeta)), result.Shape.ToArray()));
        }

        return result;
    }

    /// <summary>
    /// Each row's pull-off-safe gate, <c>[rows, 1]</c>: <c>1</c> while the student's probability of the gold class is at
    /// most <see cref="PullOffConfidenceThreshold"/>, falling linearly to <c>0.1</c> at full confidence. The gate is a
    /// detached weight: were it differentiated, the student could lower the loss just by growing more confident.
    /// </summary>
    /// <remarks>
    /// The gold probability is read inside the graph from the batch's own labels (class indices taken along the class
    /// axis, one class index per row compared with the class ids, or one-hot / soft label rows), so a compiled step
    /// gates each replayed batch with that batch's labels.
    /// </remarks>
    private Tensor<T> PullOffGate(Tensor<T> logits2D, Tensor<T>? trueLabelsBatch, Tensor<int>? trueLabelIndices, int rows, int cols)
    {
        using var noGrad = new NoGradScope<T>();
        var probs = Engine.TensorSoftmax(logits2D, 1);
        Tensor<T> gold;
        if (trueLabelIndices is not null && trueLabelIndices.Length > 0)
        {
            if (trueLabelIndices.Length != rows)
                throw new ArgumentException($"Expected {rows} class indices, got {trueLabelIndices.Length}.", nameof(trueLabelIndices));
            gold = Engine.TensorTakeAlongDim(probs, trueLabelIndices.Reshape(new[] { rows, 1 }), 1);
        }
        else if (trueLabelsBatch!.Length == rows && cols > 1)
        {
            // One class index per row (as floats): compared with the class ids, which selects the gold column.
            var ids = new int[cols];
            for (int c = 0; c < cols; c++) ids[c] = c;
            var classIds = new Tensor<int>(new[] { 1, cols }, new Vector<int>(ids)).Cast<T>();
            var oneHot = Engine.TensorEquals(
                Engine.TensorBroadcastTo(Engine.Reshape(trueLabelsBatch, new[] { rows, 1 }), new[] { rows, cols }),
                Engine.TensorBroadcastTo(classIds, new[] { rows, cols }));
            gold = Engine.ReduceSum(Engine.TensorMultiply(probs, oneHot), new[] { 1 }, keepDims: true);
        }
        else
        {
            if (trueLabelsBatch.Length != rows * cols)
                throw new ArgumentException(
                    $"Labels must be {rows} class indices or {rows} x {cols} label rows; got {trueLabelsBatch.Length} values.",
                    nameof(trueLabelsBatch));
            gold = Engine.ReduceSum(
                Engine.TensorMultiply(probs, Engine.Reshape(trueLabelsBatch, new[] { rows, cols })), new[] { 1 }, keepDims: true);
        }

        var overTau = Engine.TensorMax(Engine.TensorAddScalar(gold, NumOps.FromDouble(-_pullOffConfidenceThreshold)), NumOps.Zero);
        var slope = NumOps.FromDouble(-0.9 / (1.0 - _pullOffConfidenceThreshold));
        return Engine.TensorClamp(
            Engine.TensorAddScalar(Engine.TensorMultiplyScalar(overTau, slope), NumOps.One), NumOps.FromDouble(0.10), NumOps.One);
    }

    /// <summary>
    /// Each row's soft term, <c>[rows, 1]</c>: <c>T^2</c> times the KL from the teacher's top-K plus tail bucket to the
    /// student's, as the sparse loss computes it before its mean over rows (the mean of this is the loss at alpha 0).
    /// </summary>
    private Tensor<T> SoftTermPerRow(Tensor<T> logits2D, Tensor<T> qTop2D, Tensor<int> topIdx2D, int rows, int cols, int k)
    {
        var engine = Engine;
        var scaled = Temperature == 1.0 ? logits2D : engine.TensorMultiplyScalar(logits2D, NumOps.FromDouble(1.0 / Temperature));
        var lsm = engine.TensorLogSoftmax(scaled, 1);
        var stuTopLog = engine.TensorTakeAlongDim(lsm, topIdx2D, 1);
        var zeroTop = new Tensor<T>(new[] { rows, k });
        var oneTop = Tensor<T>.CreateDefault(new[] { rows, k }, NumOps.One);
        var qTopSafe = engine.TensorWhere(engine.TensorGreaterThan(qTop2D, zeroTop), qTop2D, oneTop);
        var kl = engine.ReduceSum(
            engine.TensorMultiply(qTop2D, engine.TensorSubtract(engine.TensorLog(qTopSafe), stuTopLog)), new[] { 1 }, keepDims: true);

        if (k < cols)
        {
            // The tail bucket: the teacher's remaining mass against the student's (a log-sum-exp over the classes outside
            // the top K, shifted by its detached maximum so no selected entry overflows).
            var zeroRow = new Tensor<T>(new[] { rows, 1 });
            var oneRow = Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.One);
            var rawTail = engine.TensorAddScalar(engine.TensorNegate(engine.ReduceSum(qTop2D, new[] { 1 }, keepDims: true)), NumOps.One);
            var tailPositive = engine.TensorGreaterThan(rawTail, zeroRow);
            var qTail = engine.TensorWhere(tailPositive, rawTail, zeroRow);
            var qTailSafe = engine.TensorWhere(tailPositive, qTail, oneRow);

            Tensor<T> tailMask;
            Tensor<T> maxTailLog;
            using (new NoGradScope<T>())
            {
                tailMask = engine.TensorScatter(
                    Tensor<T>.CreateDefault(new[] { rows, cols }, NumOps.One), topIdx2D, new Tensor<T>(new[] { rows, k }), 1);
                var minLsm = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(lsm), new[] { 1 }, keepDims: true));
                var belowMinK = engine.TensorBroadcastTo(engine.TensorAddScalar(minLsm, NumOps.FromDouble(-1.0)), new[] { rows, k });
                var rawMaxTailLog = engine.ReduceMax(engine.TensorScatter(lsm, topIdx2D, belowMinK, 1), new[] { 1 }, keepDims: true);
                double minFiniteTailShift = typeof(T) == typeof(float) ? -1e38 : -1e300;
                maxTailLog = engine.TensorMax(
                    rawMaxTailLog, Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.FromDouble(minFiniteTailShift)));
            }

            var shiftedTail = engine.TensorMultiply(
                engine.TensorSubtract(lsm, engine.TensorBroadcastTo(maxTailLog, new[] { rows, cols })), tailMask);
            var tailExp = engine.TensorMultiply(engine.TensorExp(shiftedTail), tailMask);
            var logTailStu = engine.TensorAdd(maxTailLog, engine.TensorLog(engine.ReduceSum(tailExp, new[] { 1 }, keepDims: true)));
            kl = engine.TensorAdd(kl, engine.TensorMultiply(qTail, engine.TensorSubtract(engine.TensorLog(qTailSafe), logTailStu)));
        }

        return engine.TensorMultiplyScalar(kl, NumOps.FromDouble(Temperature * Temperature));
    }

    /// <inheritdoc />
    public override T ComputeLoss(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
    {
        ValidateOutputDimensions(studentBatchOutput, teacherBatchOutput);
        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);

        var (topProbs, topIndices) = ExtractTopKTargetsTensor(Tensor<T>.FromMatrix(teacherBatchOutput));
        var lossTensor = ComputeLossFromSparseTargetsTensorCore(
            Tensor<T>.FromMatrix(studentBatchOutput),
            topProbs,
            topIndices,
            trueLabelsBatch is null ? null : Tensor<T>.FromMatrix(trueLabelsBatch),
            trueLabelIndices: null,
            precomputedFlatTopIndices: null,
            validateContents: false);
        return lossTensor.Length > 0 ? lossTensor.GetFlat(0) : NumOps.Zero;
    }

    /// <inheritdoc />
    public override Matrix<T> ComputeGradient(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
    {
        ValidateOutputDimensions(studentBatchOutput, teacherBatchOutput);
        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);

        var (topProbs, topIndices) = ExtractTopKTargetsTensor(Tensor<T>.FromMatrix(teacherBatchOutput));
        return ComputeGradientFromSparseTargetsCore(
            studentBatchOutput,
            topIndices,
            topProbs,
            trueLabelsBatch,
            validateContents: false);
    }

    /// <summary>
    /// Extracts the un-renormalized full-vocabulary teacher top-<c>K</c> indices and probabilities at <see cref="DistillationStrategyBase{T}.Temperature"/>.
    /// </summary>
    /// <param name="teacherBatchOutput">Teacher logits of shape <c>[batchSize, numClasses]</c>.</param>
    /// <param name="topIndices">Output top-<c>K</c> class indices tensor of shape <c>[batchSize, effectiveK]</c>.</param>
    /// <param name="topProbabilities">Output un-renormalized teacher probabilities of shape <c>[batchSize, effectiveK]</c>.</param>
    public void ExtractTopKTargets(Matrix<T> teacherBatchOutput, out Tensor<int> topIndices, out Matrix<T> topProbabilities)
    {
        if (teacherBatchOutput is null) throw new ArgumentNullException(nameof(teacherBatchOutput));
        int rows = teacherBatchOutput.Rows;
        int cols = teacherBatchOutput.Columns;
        if (rows <= 0 || cols <= 0)
            throw new ArgumentException("Teacher output matrix must have positive dimensions.", nameof(teacherBatchOutput));

        var (topProbsTensor, extractedIndices) = ExtractTopKTargetsTensor(Tensor<T>.FromMatrix(teacherBatchOutput));
        topIndices = extractedIndices;
        topProbabilities = topProbsTensor.ToMatrix();
    }

    /// <summary>
    /// Computes the batch-averaged <c>(K + 1)</c>-outcome tail-bucket sparse distillation loss directly from pre-extracted top-<c>K</c> teacher targets.
    /// </summary>
    public T ComputeLossFromSparseTargets(
        Matrix<T> studentBatchOutput,
        Tensor<int> topIndices,
        Matrix<T> topProbabilities,
        Matrix<T>? trueLabelsBatch = null)
    {
        if (studentBatchOutput is null) throw new ArgumentNullException(nameof(studentBatchOutput));
        if (topIndices is null) throw new ArgumentNullException(nameof(topIndices));
        if (topProbabilities is null) throw new ArgumentNullException(nameof(topProbabilities));

        int rows = studentBatchOutput.Rows;
        int cols = studentBatchOutput.Columns;
        if (rows <= 0 || cols <= 0)
            throw new ArgumentException("Student output must have positive dimensions.", nameof(studentBatchOutput));
        if (topIndices.Rank != 2 || topIndices.Shape[0] != rows || topProbabilities.Rows != rows)
            throw new ArgumentException("Sparse Top-K target batch size must match student batch size.");

        int k = topProbabilities.Columns;
        if (k <= 0 || k > cols || topIndices.Shape[1] != k)
            throw new ArgumentException("Sparse Top-K width must be in [1, numClasses] and match topIndices.");

        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);
        var topProbsTensor = Tensor<T>.FromMatrix(topProbabilities);
        ValidateSparseTargetContentsOnHost(rows, cols, k, topIndices, topProbsTensor);

        var lossTensor = ComputeLossFromSparseTargetsTensorCore(
            Tensor<T>.FromMatrix(studentBatchOutput),
            topProbsTensor,
            topIndices,
            trueLabelsBatch is null ? null : Tensor<T>.FromMatrix(trueLabelsBatch),
            trueLabelIndices: null,
            precomputedFlatTopIndices: null,
            validateContents: false);
        return lossTensor.Length > 0 ? lossTensor.GetFlat(0) : NumOps.Zero;
    }

    /// <summary>
    /// Computes the batch-averaged gradient w.r.t. <paramref name="studentBatchOutput"/> of <see cref="ComputeLossFromSparseTargets"/>.
    /// </summary>
    public Matrix<T> ComputeGradientFromSparseTargets(
        Matrix<T> studentBatchOutput,
        Tensor<int> topIndices,
        Matrix<T> topProbabilities,
        Matrix<T>? trueLabelsBatch = null)
    {
        if (studentBatchOutput is null) throw new ArgumentNullException(nameof(studentBatchOutput));
        if (topIndices is null) throw new ArgumentNullException(nameof(topIndices));
        if (topProbabilities is null) throw new ArgumentNullException(nameof(topProbabilities));

        int rows = studentBatchOutput.Rows;
        int cols = studentBatchOutput.Columns;
        if (rows <= 0 || cols <= 0)
            throw new ArgumentException("Student output must have positive dimensions.", nameof(studentBatchOutput));
        if (topIndices.Rank != 2 || topIndices.Shape[0] != rows || topProbabilities.Rows != rows)
            throw new ArgumentException("Sparse Top-K target batch size must match student batch size.");

        int k = topProbabilities.Columns;
        if (k <= 0 || k > cols || topIndices.Shape[1] != k)
            throw new ArgumentException("Sparse Top-K width must be in [1, numClasses] and match topIndices.");

        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);
        var topProbsTensor = Tensor<T>.FromMatrix(topProbabilities);
        return ComputeGradientFromSparseTargetsCore(
            studentBatchOutput,
            topIndices,
            topProbsTensor,
            trueLabelsBatch,
            validateContents: true);
    }

    // The objective's adjustments, for the wide-precision strategy the matrix gradient delegates to.
    private void CopyObjectiveOptionsTo(SparseTopKTailBucketDistillationStrategy<double> wide)
    {
        wide.UsePullOffSafeGating = UsePullOffSafeGating;
        wide.PullOffConfidenceThreshold = _pullOffConfidenceThreshold;
        wide.UseContrastiveSkewKL = UseContrastiveSkewKL;
        wide.ContrastiveSkewAlpha = _contrastiveSkewAlpha;
        wide.ContrastivePenaltyBeta = _contrastivePenaltyBeta;
    }

    private Matrix<T> ComputeGradientFromSparseTargetsCore(
        Matrix<T> studentBatchOutput,
        Tensor<int> topIndices,
        Tensor<T> topProbabilities,
        Matrix<T>? trueLabelsBatch,
        bool validateContents)
    {
        int rows = studentBatchOutput.Rows;
        int cols = studentBatchOutput.Columns;
        int k = topProbabilities.Shape[1];

        // Checked once, on the caller's own type, so the gradient accepts exactly the targets the loss accepts (a wider
        // type's tighter row-sum tolerance would reject a Half row the loss took).
        if (validateContents)
        {
            ValidateSparseTargetContentsOnHost(rows, cols, k, topIndices, topProbabilities);
        }

        if (NeedsDoublePrecision || DistillationHelper<T>.TemperatureNeedsWidePrecision(Temperature))
        {
            var wideStrategy = new SparseTopKTailBucketDistillationStrategy<double>(_topK, Temperature, Alpha);
            CopyObjectiveOptionsTo(wideStrategy);
            var wideGrad = wideStrategy.ComputeGradientFromSparseTargetsCore(
                Tensor<T>.FromMatrix(studentBatchOutput).Cast<double>().ToMatrix(),
                topIndices,
                topProbabilities.Cast<double>(),
                trueLabelsBatch is null ? null : Tensor<T>.FromMatrix(trueLabelsBatch).Cast<double>().ToMatrix(),
                validateContents: false);
            return Tensor<double>.FromMatrix(wideGrad).Cast<T>().ToMatrix();
        }

        if (UseContrastiveSkewKL || UsePullOffSafeGating)
        {
            // These adjust the objective beyond the closed form below: differentiate the tensor loss itself, so the matrix
            // gradient is exactly the gradient of what ComputeLoss reports.
            var student = Tensor<T>.FromMatrix(studentBatchOutput);
            var labels = trueLabelsBatch is null ? null : Tensor<T>.FromMatrix(trueLabelsBatch);
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>(
                new AiDotNet.Tensors.Engines.Autodiff.GradientTapeOptions { Persistent = false });
            var loss = ComputeLossFromSparseTargetsTensorCore(
                student, topProbabilities, topIndices, labels, trueLabelIndices: null, precomputedFlatTopIndices: null,
                validateContents: false);
            var grads = tape.ComputeGradients(loss, new[] { student });
            return grads.TryGetValue(student, out var gradient)
                ? Engine.Reshape(gradient, new[] { rows, cols }).ToMatrix()
                : new Matrix<T>(rows, cols);
        }

        var studentTensor = Tensor<T>.FromMatrix(studentBatchOutput);

        // A hard-only objective (labels with Alpha = 1) has no soft term; computing it anyway could only add NaN (0 * NaN)
        // from a temperature the soft path cannot use.
        if (trueLabelsBatch is not null && Alpha == 1.0)
        {
            var hardOnly = Engine.TensorSubtract(Engine.Softmax(studentTensor, 1), Tensor<T>.FromMatrix(trueLabelsBatch));
            return Engine.TensorDivideScalar(hardOnly, NumOps.FromDouble(rows)).ToMatrix();
        }
        var scaledStudent = Temperature == 1.0
            ? studentTensor
            : Engine.TensorDivideScalar(studentTensor, NumOps.FromDouble(Temperature));
        var lsm = Engine.TensorLogSoftmax(scaledStudent, 1);
        var stuSoft = Engine.TensorExp(lsm);

        var qTop = topProbabilities;
        var qTopFull = Engine.TensorScatter(new Tensor<T>(new[] { rows, cols }), topIndices, qTop, 1);
        var mTeacher = Engine.ReduceSum(qTop, [1], keepDims: true);

        Tensor<T> gradUnits;
        if (k == cols)
        {
            var scaledStu = Engine.TensorMultiply(stuSoft, Engine.TensorBroadcastTo(mTeacher, [rows, cols]));
            gradUnits = Engine.TensorSubtract(scaledStu, qTopFull);
        }
        else
        {
            var zeroRow = new Tensor<T>(new[] { rows, 1 });
            var qTail = Engine.TensorMax(Engine.TensorAddScalar(Engine.TensorNegate(mTeacher), NumOps.One), zeroRow);
            var totalMass = Engine.TensorAdd(mTeacher, qTail);

            var onesFull = Tensor<T>.CreateDefault(new[] { rows, cols }, NumOps.One);
            var zerosK = new Tensor<T>(new[] { rows, k });
            var tailMask = Engine.TensorScatter(onesFull, topIndices, zerosK, 1);

            var minLsm = Engine.TensorNegate(Engine.ReduceMax(Engine.TensorNegate(lsm), [1], keepDims: true));
            var belowMinK = Engine.TensorBroadcastTo(Engine.TensorAddScalar(minLsm, NumOps.FromDouble(-1.0)), [rows, k]);
            var lsmForMax = Engine.TensorScatter(lsm, topIndices, belowMinK, 1);
            var rawMaxTailLog = Engine.ReduceMax(lsmForMax, [1], keepDims: true);
            double minFiniteTailShift = typeof(T) == typeof(float) ? -1e38 : -1e300;
            var maxTailLog = Engine.TensorMax(
                rawMaxTailLog,
                Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.FromDouble(minFiniteTailShift)));

            var shifted = Engine.TensorSubtract(lsm, Engine.TensorBroadcastTo(maxTailLog, [rows, cols]));
            var shiftedTail = Engine.TensorMultiply(shifted, tailMask);
            var tailExp = Engine.TensorMultiply(Engine.TensorExp(shiftedTail), tailMask);
            var sumTailExp = Engine.ReduceSum(tailExp, [1], keepDims: true);
            var hasPositiveTailExp = Engine.TensorGreaterThan(sumTailExp, zeroRow);
            var safeSumTailExp = Engine.TensorWhere(
                hasPositiveTailExp,
                sumTailExp,
                Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.One));
            var normalizedCondTailProb = Engine.TensorDivide(tailExp, Engine.TensorBroadcastTo(safeSumTailExp, [rows, cols]));
            var uniformTailProb = Engine.TensorMultiplyScalar(tailMask, NumOps.FromDouble(1.0 / (cols - k)));
            var condTailProb = Engine.TensorWhere(
                Engine.TensorBroadcastTo(hasPositiveTailExp, [rows, cols]),
                normalizedCondTailProb,
                uniformTailProb);

            var tailTargetFull = Engine.TensorMultiply(Engine.TensorBroadcastTo(qTail, [rows, cols]), condTailProb);
            var totalTargetFull = Engine.TensorAdd(qTopFull, tailTargetFull);
            var scaledStu = Engine.TensorMultiply(stuSoft, Engine.TensorBroadcastTo(totalMass, [rows, cols]));
            gradUnits = Engine.TensorSubtract(scaledStu, totalTargetFull);
        }

        Tensor<T> softGrad = Temperature == 1.0
            ? gradUnits
            : Engine.TensorMultiplyScalar(gradUnits, NumOps.FromDouble(Temperature));

        Tensor<T> totalGrad;
        if (trueLabelsBatch is not null)
        {
            var labelsTensor = Tensor<T>.FromMatrix(trueLabelsBatch);
            var stuHard = Engine.Softmax(studentTensor, 1);
            var hardGrad = Engine.TensorSubtract(stuHard, labelsTensor);
            totalGrad = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(hardGrad, NumOps.FromDouble(Alpha)),
                Engine.TensorMultiplyScalar(softGrad, NumOps.FromDouble(1.0 - Alpha)));
        }
        else
        {
            totalGrad = softGrad;
        }

        return Engine.TensorDivideScalar(totalGrad, NumOps.FromDouble(rows)).ToMatrix();
    }

    private void ValidateSparseTargetContentsOnHost(
        int rows,
        int cols,
        int k,
        Tensor<int> topIndices,
        Tensor<T> topProbabilities)
    {
        int minIdx = Engine.TensorMinValue(topIndices);
        int maxIdx = Engine.TensorMaxValue(topIndices);
        if (minIdx < 0 || maxIdx >= cols)
        {
            throw new ArgumentOutOfRangeException(
                nameof(topIndices),
                $"Top-K class indices [{minIdx}, {maxIdx}] must lie within [0, {cols}).");
        }

        var flatIdx = DistillationTensorEngineBridge<T>.BuildFlatTopIndices(Engine, topIndices, rows, cols, k);
        var isTopCount = Engine.Reshape(
            Engine.TensorScatterAdd(
                new Tensor<float>(new[] { rows * cols }),
                flatIdx,
                Tensor<float>.CreateDefault(new[] { rows * k }, 1.0f),
                0),
            new[] { rows, cols });
        if (Engine.TensorMaxValue(isTopCount) > 1.5f)
        {
            throw new ArgumentException("Each row of topIndices must contain distinct class indices.", nameof(topIndices));
        }

        var qTopDouble = typeof(T) == typeof(double)
            ? (Tensor<double>)(object)topProbabilities
            : topProbabilities.Cast<double>();
        double qAbsSum = Engine.TensorSum(Engine.TensorAbs(qTopDouble));
        if (double.IsNaN(qAbsSum) || double.IsInfinity(qAbsSum))
        {
            throw new ArgumentException("Sparse Top-K probabilities must be finite values in [0, 1].", nameof(topProbabilities));
        }

        double minProb = Engine.TensorMinValue(qTopDouble);
        double maxProb = Engine.TensorMaxValue(qTopDouble);
        if (minProb < 0.0 || maxProb > 1.0)
        {
            throw new ArgumentException("Sparse Top-K probabilities must lie within [0, 1].", nameof(topProbabilities));
        }

        var rowSums = Engine.ReduceSum(qTopDouble, [1], keepDims: false);
        double maxRowSum = Engine.TensorMaxValue(rowSums);
        double rowSumTolerance = typeof(T) == typeof(double)
            ? Math.Max(1e-9, k * 1e-14)
            : Math.Max(1e-5, k * 1e-6);
        if (maxRowSum > 1.0 + rowSumTolerance)
        {
            throw new ArgumentException(
                $"Each row of topProbabilities must sum to at most 1 (max row sum was {maxRowSum:G9}).",
                nameof(topProbabilities));
        }

        if (k == cols)
        {
            double minRowSum = Engine.TensorMinValue(rowSums);
            if (minRowSum < 1.0 - rowSumTolerance)
            {
                throw new ArgumentException(
                    $"Each row of topProbabilities must sum to 1 when K covers all {cols} classes (min row sum was {minRowSum:G9}).",
                    nameof(topProbabilities));
            }
        }
    }
}
