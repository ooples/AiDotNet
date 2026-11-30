using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.CreditAssignment;

/// <summary>
/// <b>Layerwise distillation as local credit</b>: every hidden layer of the student is trained, with its input detached,
/// to reproduce one hidden state of a frozen <b>teacher</b> model through a learned linear map
/// <c>P_k : student width → teacher width</c>; the readout is trained by a blend of the hard-label loss and the
/// teacher's soft logits (Hinton et al., 2015). Combines local credit (no gradient crosses a layer boundary below the
/// readout) with knowledge transfer from an established open-weight model (layer-to-layer hint learning, Romero et al.
/// 2015, FitNets).
/// </summary>
/// <typeparam name="T">The numeric data type.</typeparam>
/// <remarks>
/// <para>
/// <b>Layer map.</b> The teacher supplies <c>L_t + 1</c> hidden states per step (index 0 = its embedding output,
/// index <c>j</c> = output of its block <c>j</c>). Student hidden layer <c>k</c> of <c>H</c> is matched to teacher
/// state <c>round(k · L_t / (H − 1))</c>, so the student embedding meets the teacher embedding and the last student
/// hidden layer meets the teacher's last block, whatever the two depths are.
/// </para>
/// <para>
/// <b>Target scale.</b> Each teacher state is divided by its per-token RMS before regression, so blocks whose residual
/// norm grows with depth do not dominate the sum. The local loss is the mean squared error
/// <c>mean((h_k P_k − t̂_j)²)</c>, weighted by <c>hiddenWeight</c>.
/// </para>
/// <para>
/// <b>Projections.</b> <c>P_k</c> are owned by the rule (they are not model parameters, so they never count toward the
/// student's size). They are created on first use (scaled Gaussian, seeded) and trained by plain SGD from their own
/// gradients each step.
/// </para>
/// <para>
/// <b>For Beginners:</b> a big trained model (the teacher) shows the small model what each of its layers "looks like"
/// on the same text, and each small-model layer practises imitating one teacher layer on its own. The final layer
/// also learns from the teacher's guesses about the next word, not just the single correct word.
/// </para>
/// </remarks>
public sealed class LayerwiseDistillationCreditRule<T> : ILocalObjectiveCreditRule<T>, IOutputPredictionOptionalRule
{
    bool IOutputPredictionOptionalRule.UsesOutputPrediction => _kdAlpha > 0 && _teacherLogits is not null;
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private readonly Func<Tensor<T>, IReadOnlyList<Tensor<T>>> _teacherHidden;
    private readonly Func<Tensor<T>, Tensor<T>>? _teacherLogits;
    private readonly double _hiddenWeight, _kdAlpha, _temperature, _projectionLr, _localTaskWeight;
    private readonly Random _random;
    private readonly List<Tensor<T>> _projections = new();
    private readonly Dictionary<int, Tensor<T>> _projectionOf = new();
    private Tensor<T>? _stepInput;
    private IReadOnlyList<Tensor<T>>? _stepTeacher;

    /// <summary>Creates the rule.</summary>
    /// <param name="teacherHidden">Frozen teacher: input → its <c>L_t + 1</c> hidden states, each <c>[batch, sequence, teacherWidth]</c>.</param>
    /// <param name="teacherLogits">Frozen teacher logits for the same input (<c>[batch, sequence, vocabulary]</c>), or null for hidden-state distillation only.</param>
    /// <param name="readoutLayerCount">Trailing student layers forming the readout (language model: norm + head = 2).</param>
    /// <param name="hiddenWeight">Weight of each hidden layer's regression loss.</param>
    /// <param name="kdAlpha">Weight of the soft-logit term at the readout (0 = hard labels only).</param>
    /// <param name="temperature">Softmax temperature of the soft-logit term (the term is scaled by T²).</param>
    /// <param name="projectionLearningRate">SGD step size of the per-layer projections.</param>
    /// <param name="seed">Seed for projection initialisation.</param>
    /// <param name="localTaskWeight">Weight of each hidden layer's own task loss through the shared readout
    /// (<c>loss(readout(h_k), target)</c>, as <see cref="TiedReadoutLocalErrorCreditRule{T}"/>). 0 (the default) trains
    /// every detached hidden layer by teacher regression alone, so no task signal reaches it; a positive weight makes
    /// the teacher a per-layer regulariser on top of local task credit.</param>
    public LayerwiseDistillationCreditRule(
        Func<Tensor<T>, IReadOnlyList<Tensor<T>>> teacherHidden,
        Func<Tensor<T>, Tensor<T>>? teacherLogits = null,
        int readoutLayerCount = 2,
        double hiddenWeight = 1.0,
        double kdAlpha = 0.5,
        double temperature = 2.0,
        double projectionLearningRate = 1e-3,
        int? seed = null,
        double localTaskWeight = 0.0)
    {
        _teacherHidden = teacherHidden ?? throw new ArgumentNullException(nameof(teacherHidden));
        if (readoutLayerCount < 1) throw new ArgumentOutOfRangeException(nameof(readoutLayerCount), "Must be at least 1.");
        if (double.IsNaN(hiddenWeight) || double.IsInfinity(hiddenWeight) || hiddenWeight < 0) throw new ArgumentOutOfRangeException(nameof(hiddenWeight), "Must be non-negative and finite.");
        if (double.IsNaN(kdAlpha) || kdAlpha < 0 || kdAlpha > 1) throw new ArgumentOutOfRangeException(nameof(kdAlpha), "Must be in [0, 1].");
        if (double.IsNaN(temperature) || double.IsInfinity(temperature) || temperature <= 0) throw new ArgumentOutOfRangeException(nameof(temperature), "Must be positive and finite.");
        if (double.IsNaN(projectionLearningRate) || double.IsInfinity(projectionLearningRate) || projectionLearningRate <= 0) throw new ArgumentOutOfRangeException(nameof(projectionLearningRate), "Must be positive and finite.");
        if (double.IsNaN(localTaskWeight) || double.IsInfinity(localTaskWeight) || localTaskWeight < 0) throw new ArgumentOutOfRangeException(nameof(localTaskWeight), "Must be non-negative and finite.");
        if (kdAlpha > 0 && teacherLogits is null) throw new ArgumentException("kdAlpha > 0 needs teacherLogits.", nameof(teacherLogits));
        _teacherLogits = teacherLogits;
        ReadoutLayerCount = readoutLayerCount;
        _hiddenWeight = hiddenWeight; _kdAlpha = kdAlpha; _temperature = temperature; _projectionLr = projectionLearningRate;
        _localTaskWeight = localTaskWeight;
        _random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed ?? 12345);
    }

    /// <inheritdoc />
    public string Name => "LayerwiseDistillation";

    /// <inheritdoc />
    public bool IsExactBackprop => false;

    /// <inheritdoc />
    public int ReadoutLayerCount { get; }

    /// <inheritdoc />
    public IReadOnlyList<Tensor<T>> AuxiliaryParameters => _projections;

    /// <inheritdoc />
    public void Initialize(ICreditAssignmentContext<T> context) { }

    /// <inheritdoc />
    public void ComputeTeachingSignals(ICreditAssignmentContext<T> context) =>
        throw new NotSupportedException($"{Name} is a local-objective rule; it is driven through {nameof(ILocalObjectiveCreditRule<T>)}.");

    private IReadOnlyList<Tensor<T>> TeacherStates(Tensor<T> input, IEngine engine)
    {
        if (!ReferenceEquals(input, _stepInput) || _stepTeacher is null)
        {
            // The teacher is frozen: its forward and the normalisation are constants of the student step. Outside the
            // tape, so the step does not keep every teacher activation alive until its backward (a SmolLM2-360M
            // teacher at batch 16x256 ran a 12 GB GPU out of memory), and as engine ops, so the states stay on the
            // device instead of a per-element host loop.
            using var noGrad = new NoGradScope<T>();
            var states = _teacherHidden(input);
            if (states is null || states.Count < 2)
                throw new InvalidOperationException("The teacher must return its embedding output plus at least one block output.");
            var normalized = new Tensor<T>[states.Count];
            for (int j = 0; j < states.Count; j++) normalized[j] = RmsNormalizeConst(states[j], engine);
            _stepTeacher = normalized;
            _stepInput = input;
        }
        return _stepTeacher;
    }

    /// <inheritdoc />
    public Tensor<T>? BuildLocalObjective(LocalObjectiveContext<T> context)
    {
        // Exact configuration sentinel (both weights are validated non-negative, so <= 0 means exactly 0): with no
        // regression and no task term there is no local objective, and the context is not read.
        if (_hiddenWeight <= 0 && _localTaskWeight <= 0) return null;
        var s = context.Step;
        // The last hidden layer feeds the readout undetached, so the output loss already gives it task credit.
        Tensor<T>? task = null;
        if (_localTaskWeight > 0 && context.HiddenIndex != s.HiddenLayerCount - 1)
        {
            task = s.ReadoutLoss(context.Output, s.Target);
            task = s.Engine.TensorMultiplyScalar(task, Ops.FromDouble(_localTaskWeight));
        }
        // Exact configuration sentinel (<= 0 means exactly 0, as above): only a zero regression weight skips the
        // teacher, so a small positive weight still trains the hidden layers.
        if (_hiddenWeight <= 0) return task;
        var teacher = TeacherStates(s.Input, s.Engine);
        int lt = teacher.Count - 1, h = s.HiddenLayerCount;
        int j = h <= 1 ? lt : (int)Math.Round((double)context.HiddenIndex * lt / (h - 1));
        var target = teacher[j];
        var output = context.Output;
        int es = output.Shape[output.Shape.Length - 1], et = target.Shape[target.Shape.Length - 1];
        if (!SameLeading(output, target))
            throw new InvalidOperationException(
                $"Teacher state {j} shape [{string.Join(",", target.Shape.ToArray())}] does not match student layer " +
                $"{context.NetworkLayerIndex} output [{string.Join(",", output.Shape.ToArray())}] in its leading dimensions.");
        var p = Projection(context.HiddenIndex, es, et);
        var diff = s.Engine.TensorSubtract(s.Engine.TensorMatMul(output, p), target);
        var axes = Enumerable.Range(0, diff.Shape.Length).ToArray();
        var mse = s.Engine.ReduceMean(s.Engine.TensorSquare(diff), axes, keepDims: false);
        // Scaling by an identity coefficient is exact, so every weight takes the same path.
        var regression = s.Engine.TensorMultiplyScalar(mse, Ops.FromDouble(_hiddenWeight));
        return task is null ? regression : s.Engine.TensorAdd(task, regression);
    }

    /// <inheritdoc />
    public Tensor<T>? BuildOutputObjective(LocalObjectiveStep<T> step, Tensor<T> prediction, Tensor<T> defaultLoss)
    {
        // Only an exact zero disables the configured soft-logit objective.
        if (_kdAlpha == 0 || _teacherLogits is null) return null;
        var e = step.Engine;
        Tensor<T> teacherLogits;
        using (new NoGradScope<T>())
        {
            // Frozen teacher (see TeacherStates): computed off the tape inside NoGradScope.
            teacherLogits = _teacherLogits(step.Input);
            if (!teacherLogits.Shape.ToArray().SequenceEqual(prediction.Shape.ToArray()))
                throw new InvalidOperationException(
                    $"Teacher logits [{string.Join(",", teacherLogits.Shape.ToArray())}] do not match student logits [{string.Join(",", prediction.Shape.ToArray())}].");
        }
        var softKl = KnowledgeDistillation.DistillationTensorEngineBridge<T>.DistillationKlCrossEntropy(
            e,
            prediction,
            teacherLogits,
            trueTargets: null,
            trueTargetIndices: null,
            temperature: _temperature,
            alpha: 0.0);
        // Preserve the soft cross-entropy scalar scale (-T^2 * mean(sum p_t * log p_s) = T^2 * KL + T^2 * H(p_t))
        // while keeping the fused KL objective for gradients.
        var teacherEntropy = KnowledgeDistillation.DistillationTensorEngineBridge<T>.ComputeDetachedTeacherScaledEntropy(
            e,
            teacherLogits,
            _temperature);
        if (!teacherEntropy.Shape.ToArray().SequenceEqual(softKl.Shape.ToArray()))
        {
            teacherEntropy = e.Reshape(teacherEntropy, softKl.Shape.ToArray());
        }
        var soft = e.TensorAdd(softKl, teacherEntropy);
        var hard = e.TensorMultiplyScalar(defaultLoss, Ops.FromDouble(1 - _kdAlpha));
        if (!soft.Shape.ToArray().SequenceEqual(hard.Shape.ToArray()))
        {
            soft = e.Reshape(soft, hard.Shape.ToArray());
        }
        return e.TensorAdd(hard, e.TensorMultiplyScalar(soft, Ops.FromDouble(_kdAlpha)));
    }

    /// <inheritdoc />
    public void ApplyAuxiliaryGradients(IReadOnlyDictionary<Tensor<T>, Tensor<T>> gradients)
    {
        // p -= lr * g as two engine ops: the per-element indexer loop read and wrote every element through the host,
        // which on a GPU engine downloads the gradient and re-uploads the projection each step.
        var engine = AiDotNetEngine.Current;
        var lr = Ops.FromDouble(_projectionLr);
        foreach (var p in _projections)
        {
            if (!gradients.TryGetValue(p, out var g) || g.Length != p.Length) continue;
            engine.TensorSubtractInPlace(p, engine.TensorMultiplyScalar(g, lr));
        }
        _stepInput = null; _stepTeacher = null;
    }

    private Tensor<T> Projection(int hiddenIndex, int es, int et)
    {
        if (_projectionOf.TryGetValue(hiddenIndex, out var existing) && existing.Shape[0] == es && existing.Shape[1] == et)
            return existing;
        var p = new Tensor<T>(new[] { es, et });
        double scale = 1.0 / Math.Sqrt(es);
        SeededNoiseTensors.FillStandardNormal(p, _random, scale);
        if (existing is not null) _projections.Remove(existing);
        _projectionOf[hiddenIndex] = p;
        _projections.Add(p);
        return p;
    }

    private static bool SameLeading(Tensor<T> a, Tensor<T> b)
    {
        if (a.Shape.Length != b.Shape.Length) return false;
        for (int i = 0; i < a.Shape.Length - 1; i++) if (a.Shape[i] != b.Shape[i]) return false;
        return true;
    }

    // x / sqrt(mean(x^2) + 1e-6) over the last axis. Called inside a NoGradScope, so the result is a constant.
    private static Tensor<T> RmsNormalizeConst(Tensor<T> t, IEngine engine)
    {
        var shape = t.Shape.ToArray();
        var meanSquare = engine.ReduceMean(engine.TensorSquare(t), new[] { shape.Length - 1 }, keepDims: true);
        var rms = engine.TensorSqrt(engine.TensorAddScalar(meanSquare, Ops.FromDouble(1e-6)));
        return engine.TensorDivide(t, engine.TensorBroadcastTo(rms, shape));
    }
}
