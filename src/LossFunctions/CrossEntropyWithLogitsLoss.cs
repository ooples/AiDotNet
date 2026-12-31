using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// Implements Cross-Entropy loss that accepts raw logits (not probabilities).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This loss function is equivalent to PyTorch's
/// <c>nn.CrossEntropyLoss</c>. It combines LogSoftmax and Negative Log-Likelihood
/// in a single numerically stable computation.
///
/// Unlike <see cref="CrossEntropyLoss{T}"/> which expects probability inputs
/// (after softmax), this version accepts raw logits (unbounded model outputs)
/// and applies the softmax internally. This is the correct choice when your
/// model's final layer outputs raw scores without softmax activation.
///
/// The formula uses the log-sum-exp trick for numerical stability:
///   loss = -logit[target_class] + log(sum(exp(logit_i)))
///
/// For soft targets (one-hot encoded):
///   loss = -sum(target_i * (logit_i - log(sum(exp(logit_j)))))
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.MultiClass)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, RequiresProbabilityInputs = false, TestInputFormat = LossTestInputFormat.RawLogits, ExpectedOutput = OutputType.Logits)]
public class CrossEntropyWithLogitsLoss<T> : LossFunctionBase<T>
{
    private readonly int? _classAxis;

    /// <summary>
    /// Initializes cross-entropy with automatic class-axis inference.
    /// </summary>
    public CrossEntropyWithLogitsLoss()
    {
    }

    /// <summary>
    /// Initializes cross-entropy with an explicit class axis.
    /// </summary>
    /// <param name="classAxis">
    /// The class dimension. Negative values are resolved from the end of the prediction shape,
    /// matching the usual tensor-axis convention.
    /// </param>
    /// <remarks>
    /// Use this overload when the model has a defined layout such as NCHW segmentation. Automatic
    /// inference remains the parameterless default for sequence and classification callers whose
    /// logits conventionally place classes on the final axis.
    /// </remarks>
    public CrossEntropyWithLogitsLoss(int classAxis)
    {
        _classAxis = classAxis;
    }

    /// <summary>Gets the explicitly configured class axis, or null when inference is enabled.</summary>
    public int? ClassAxis => _classAxis;

    /// <summary>
    /// Calculates the Cross-Entropy loss from raw logits using log-sum-exp for stability.
    /// </summary>
    /// <param name="predicted">Raw logits (unbounded model outputs, NOT probabilities).</param>
    /// <param name="actual">One-hot encoded target vector or soft target distribution.</param>
    /// <returns>The cross-entropy loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return CalculateLossDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        // LogSoftmax using log-sum-exp trick for numerical stability:
        // log_softmax_i = logit_i - log(sum(exp(logit_j)))
        // First find max for numerical stability
        var logits = predicted.AsTensor();
        T maxLogit = Engine.TensorMaxValue(logits);

        // Compute log(sum(exp(logit_i - max))) + max
        T sumExp = Engine.TensorSum(Engine.TensorExp(Engine.TensorSubtractScalar(logits, maxLogit)));
        T logSumExp = NumOps.Add(NumericalStabilityHelper.SafeLog(sumExp), maxLogit);

        // CE = -sum(actual_i * log_softmax_i) = -sum(actual_i * (logit_i - logSumExp))
        var logSoftmax = Engine.TensorSubtractScalar(logits, logSumExp);
        T loss = Engine.TensorSum(Engine.TensorMultiply(actual.AsTensor(), logSoftmax));

        return NumOps.Negate(loss);
    }


    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        // LogSoftmax + NLLLoss via Engine ops for tape tracking.
        // log_softmax = logits - log(sum(exp(logits))) along the class axis.
        // For sequence/classification logits this is usually the final axis
        // ([B, S, V] + [B, S]). For dense segmentation, PyTorch's standard
        // layout is channel-first ([B, C, H, W] + [B, H, W]), so infer the
        // class axis from the compact class-index target shape when present.
        int classAxis = ResolveClassAxis(predicted, target);

        // PyTorch's nn.CrossEntropyLoss accepts BOTH target formats and the
        // PR #1404 blanket CE→CEWithLogits swap brought models that pass
        // EITHER form into this code path:
        //   (a) soft / one-hot targets: target.Shape == predicted.Shape
        //       (e.g. predicted=[N,C], target=[N,C] one-hot or distribution)
        //   (b) class-index targets:    target.Shape == predicted.Shape[:-1]
        //       (e.g. predicted=[N,C], target=[N] integer class indices —
        //       this is what TinyBERTNER and similar NER / classification
        //       heads emit when they treat their gold labels as ID arrays
        //       rather than one-hot encodings).
        // The original implementation only handled (a). For (b) the broadcast
        // multiply on the next line throws ArgumentException because target's
        // shape doesn't broadcast onto logSoftmax's shape. Detect form (b)
        // by rank comparison and one-hot encode target along the class axis
        // before the multiply. The one-hot conversion is a non-tape op —
        // target is supervision, no gradient flows through it — so building
        // a fresh tensor here doesn't break gradient flow back through
        // predicted → logSoftmax → product.
        // Class-index targets over the LAST axis (language models, token classifiers): gather each row's target
        // log-probability instead of one-hot encoding the targets. The one-hot path built an [N, classes] tensor and
        // multiplied and reduced it every step -- for a 49 152-token vocabulary at N = 1024 that is 50M floats
        // allocated, multiplied and summed, ~20% of a Track B LM training step. TensorGatherClassValues gives 0 for
        // an ignored row (index outside [0, classes) after rounding, or NaN), so the sum matches the one-hot
        // numerator, and the supervised-row count below is the same "count the rows" rule, built from the
        // target alone as tensor ops (detached) so the compiled path re-evaluates it each step.
        bool isClassIndexTarget =
            target.Shape.Length == predicted.Shape.Length - 1 ||
            (target.Length != predicted.Length
             && predicted.Shape[classAxis] > 1
             && target.Length == predicted.Length / predicted.Shape[classAxis]);

        RecordReductionLayout(target.Shape.ToArray(), isClassIndexTarget, classAxis, predicted.Shape[classAxis]);

        if (isClassIndexTarget && predicted.Shape.Length >= 2
            && classAxis == predicted.Shape.Length - 1)
        {
            int classes = predicted.Shape[classAxis];
            int rows = predicted.Length / Math.Max(1, classes);
            if (target.Length != rows)
            {
                throw new ArgumentException(
                    $"Class-index targets must contain one label per logits row: expected {rows}, got {target.Length}.",
                    nameof(target));
            }

            if (CanUseDirectCpu()
                && rows > 0 && classes > 0
                && predicted is not SparseTensor<T>
                && target is not SparseTensor<T>
                && predicted.IsContiguous
                && target.IsContiguous
                && !predicted.HasPendingGpuData
                && !target.HasPendingGpuData)
            {
                return ComputeClassIndexLossDirectCpu(predicted.AsSpan(), target.AsSpan(), rows, classes);
            }
            var flatTarget = Engine.Reshape(target, [rows]);
            var picked = Engine.TensorGatherClassValues(
                Engine.Reshape(ComputeLogSoftmax(predicted, classAxis), [rows, classes]), flatTarget);
            var pickedTotal = Engine.ReduceSum(picked, new[] { 0 }, keepDims: false);
            var inRange = Engine.TensorMultiply(
                Engine.TensorGreaterThan(flatTarget, NumOps.FromDouble(-0.5)),
                Engine.TensorGreaterThan(Engine.ScalarMinusTensor(NumOps.FromDouble(classes - 0.5), flatTarget), NumOps.Zero));
            var rowCount = Engine.StopGradient(Engine.TensorClampMin(
                Engine.ReduceSum(inRange, new[] { 0 }, keepDims: false), NumOps.One));
            return Engine.TensorNegate(Engine.TensorDivide(pickedTotal, rowCount));
        }

        if (isClassIndexTarget)
        {
            var indicesTarget = target;
            if (indicesTarget.Shape.Length != predicted.Shape.Length - 1)
            {
                var compactShape = new int[predicted.Shape.Length - 1];
                int dst = 0;
                for (int axis = 0; axis < predicted.Shape.Length; axis++)
                {
                    if (axis == classAxis) continue;
                    compactShape[dst++] = predicted.Shape[axis];
                }
                indicesTarget = compactShape.Length == 0
                    ? new Tensor<T>(Array.Empty<int>(), new Vector<T>(new[] { target.Data.Span[0] }))
                    : Engine.Reshape(target, compactShape);
            }
            target = ClassIndicesToOneHot(indicesTarget, predicted.Shape[classAxis], classAxis, predicted.Shape.ToArray());
        }

        // Dense targets over the last axis: the engine's single softmax cross-entropy op is exactly the objective
        // composed below (log-softmax, target-weighted sum, mean over the supervised rows), and an engine can run it as
        // fused kernels -- on CUDA, three kernels instead of about forty per training step. Guard compiled CPU graph
        // capture (GraphMode / GraphCaptureCompatibility) to DirectGpuTensorEngine because CpuEngine's
        // SoftmaxCrossEntropy op captures a private CpuEngine+SoftmaxCrossEntropyState reference object that fails
        // compiled-tape closure replay validation on subsequent steps.
        if ((Engine is DirectGpuTensorEngine
                || (!GraphMode.IsActive && !AiDotNet.NeuralNetworks.GraphCaptureCompatibility.IsActive))
            && classAxis == predicted.Shape.Length - 1 && predicted.Shape.Length >= 2
            && target.Shape.ToArray().SequenceEqual(predicted.Shape.ToArray()))
        {
            return Engine.TensorSoftmaxCrossEntropy(predicted, target);
        }

        // CE per-sample = -Σ_class target_i * log_softmax_i  (sum over class axis only).
        // Match PyTorch's nn.CrossEntropyLoss(reduction='mean') and the scalar CalculateLoss
        // path above — those return the per-sample sum across classes, NOT a mean across
        // classes. Averaging over the class axis here would silently divide gradients by the
        // class count, making tape training disagree with the CPU code path (that's the
        // exact bug noted in PR review).
        // The log-softmax is built only on the paths that read it: the dense path above is one engine op, and a
        // log-softmax recorded ahead of it ran (and was differentiated) every step for nothing.
        var product = Engine.TensorMultiply(target, ComputeLogSoftmax(predicted, classAxis));
        var perSample = Engine.ReduceSum(product, new[] { classAxis }, keepDims: false);

        // Mean over remaining (batch/sample) axes if any. For 1D inputs (logits was a single
        // sample with no batch axis), perSample is rank-0 and there's nothing to average.
        if (perSample.Shape.Length == 0)
            return Engine.TensorNegate(perSample);

        var batchAxes = Enumerable.Range(0, perSample.Shape.Length).ToArray();

        // Average over SUPERVISED slots, not over every slot. An ignored target (an index outside
        // [0, numClasses), the -1 sentinel) one-hot encodes to an all-zero row, so it contributes
        // nothing to the numerator -- but counting it in the denominator silently shrinks the
        // gradient by the ignored fraction. PyTorch's reduction='mean' divides by the number of
        // non-ignored targets, which is the parity this class documents.
        //
        // COUNT THE ROWS, DO NOT SUM THEIR MASS. Summing mass counts correctly only while every
        // supervised row carries mass exactly 1 -- one-hot, or a normalized distribution. A weighted
        // or unnormalized soft target breaks that: scale a batch's targets by w and the numerator
        // scales by w too, but so does this denominator, so the tape loss comes out divided by w
        // while CalculateLoss (which does not divide at all) does not. Same inputs, two different
        // objectives, and nothing in the type says the targets have to be normalized.
        //
        // Sign of the absolute mass is the indicator instead: any row with target mass counts once,
        // whatever that mass is, and an ignored row -- an index outside [0, numClasses), the -1
        // sentinel, which one-hot encodes to an all-zero row -- counts zero. Absolute value first so
        // a row of signed weights cannot cancel to zero mass and be read as ignored. The target
        // carries no gradient, so sign's kink at zero costs nothing here.
        //
        // For one-hot targets this is exactly the previous value, so existing callers are unaffected.
        var targetMass = Engine.ReduceSum(Engine.TensorAbs(target), new[] { classAxis }, keepDims: false);
        var supervisedRows = Engine.TensorSign(targetMass);
        var supervised = Engine.ReduceSum(supervisedRows, batchAxes, keepDims: false);

        var total = Engine.ReduceSum(perSample, batchAxes, keepDims: false);

        // Divide by the supervised count as a TENSOR operation. Reading it back to the host and
        // baking a constant divisor works eagerly but not under the compiled fused training path,
        // which traces this expression once: a host-side read is not re-evaluated per step, and
        // that graph produced NaN while the identical eager computation was numerically clean
        // (loss 2.1966, 105 gradient tensors, none non-finite, max |grad| 0.60). Keeping the whole
        // reduction in tensor ops makes the loss valid under both execution models.
        //
        // Clamped at one so an all-ignored batch yields zero instead of dividing by zero; the
        // numerator is zero in that case regardless.
        //
        // The count depends only on the target, which carries no gradient, so it is detached: the backward then
        // never walks Abs/ReduceSum/Sign/ClampMin. Differentiating them was wasted work every step, and SignBackward
        // accumulates a host zero tensor whose upload aborted CUDA graph capture of every classifier's training step.
        var safeCount = Engine.StopGradient(Engine.TensorClampMin(supervised, NumOps.One));

        return Engine.TensorNegate(Engine.TensorDivide(total, safeCount));
    }

    private Tensor<T> ComputeLogSoftmax(Tensor<T> logits, int classAxis)
    {
        int rank = logits.Shape.Length;
        int normalizedAxis = classAxis < 0 ? rank + classAxis : classAxis;
        if (normalizedAxis < 0 || normalizedAxis >= rank)
            throw new ArgumentOutOfRangeException(nameof(classAxis), $"Class axis {classAxis} is outside logits rank {rank}.");

        // One fused, numerically stable log-softmax: its recorded backward is the exact softmax(x) - target
        // gradient. This replaced a second, primitive log-softmax (detached ReduceMax, exp, sum, log, a detached
        // forward correction): about ten extra ops per step, and its ReduceMax recorded a host-only argmax closure
        // that broke CUDA graph capture of every classifier's training step. The PyTorch step-1 equivalence check
        // (benchmarks/AiDotNet.PyTorchParity --verify-step1) covers the gradient on CPU and CUDA.
        return Engine.TensorLogSoftmax(logits, axis: normalizedAxis);
    }

    /// <summary>
    /// Converts a class-index tensor of shape <c>S</c> into a one-hot tensor
    /// of shape <c>[S ; numClasses]</c> by appending a class axis of length
    /// <paramref name="numClasses"/> and setting one entry per slot to
    /// <c>1</c>. Out-of-range indices (negative or ≥ numClasses) are
    /// silently dropped (their one-hot slot stays zero) so an ignore-index
    /// sentinel like -1 contributes zero gradient — same convention as
    /// PyTorch's <c>ignore_index</c> default. The result is NOT registered
    /// with the autodiff tape; the loss treats target as a constant
    /// supervision signal, so a fresh tensor here doesn't disturb gradient
    /// flow through the logits side of the multiply.
    /// </summary>
    /// <summary>
    /// Whether class-index targets of shape <c>logits.Shape[:-1]</c> are read over the last logits axis, as the fused
    /// LM-head kernels read them: always without an explicit class axis (the last axis is preferred when it matches),
    /// and with one only when it names the last axis.
    /// </summary>
    [NonSerialized] private readonly object _reductionLayoutLock = new();
    [NonSerialized] private ReductionLayout? _reductionLayout;

    /// <summary>
    /// Records how a target of <paramref name="targetShape"/> was scored -- class indices or dense rows along
    /// <paramref name="classAxis"/> of <paramref name="classes"/> classes -- so <see cref="CountMeanReductionElements(Tensor{T})"/>
    /// counts the rows the mean divided by. A compiled step replays the traced loss without calling it again; the layout
    /// is a function of the shapes, which a replay keeps.
    /// </summary>
    internal void RecordReductionLayout(int[] targetShape, bool classIndex, int classAxis, int classes)
    {
        var layout = new ReductionLayout((int[])targetShape.Clone(), classIndex, classAxis, classes);
        lock (_reductionLayoutLock)
            _reductionLayout = layout;
        // The objective being scored (a step's eager objective or a compiled plan's trace) keeps this layout, so its
        // distributed token count does not depend on what this instance scores later.
        MeanReductionCapture<T>.Record(this, layout);
    }

    private sealed record ReductionLayout(int[] TargetShape, bool ClassIndex, int ClassAxis, int Classes);

    /// <inheritdoc />
    internal override long? CountMeanReductionElements(Tensor<T> target, object? reductionLayout)
        => reductionLayout is ReductionLayout recorded ? CountWithLayout(target, recorded)
            : CountMeanReductionElements(target);

    /// <inheritdoc />
    /// <remarks>The supervised rows: a class index inside <c>[0, classes)</c> after rounding, or a dense row with target
    /// mass -- the count <see cref="ComputeTapeLoss"/> divides by (before it clamps an all-ignored batch to one).</remarks>
    [AiDotNet.Attributes.ScalarKernel("Host count of the supervised targets of one batch, once per step for gradient weighting")]
    internal override long? CountMeanReductionElements(Tensor<T> target)
    {
        ReductionLayout? layout;
        lock (_reductionLayoutLock) layout = _reductionLayout;
        if (layout is null) return null;   // this loss has scored nothing
        return CountWithLayout(target, layout);
    }

    [AiDotNet.Attributes.ScalarKernel("Host count of the supervised targets of one batch, once per step for gradient weighting")]
    private long? CountWithLayout(Tensor<T> target, ReductionLayout layout)
    {
        if (!layout.TargetShape.AsSpan().SequenceEqual(target.Shape.ToArray()))
        {
            // The scored target may be a reshape of the caller's (a [B, 1] batch of indices scored as [B]); the count
            // is the same over the same values when the rows are the same rows.
            long recorded = 1;
            foreach (int d in layout.TargetShape) recorded *= d;
            bool sameRows = recorded == target.Length
                && (layout.ClassIndex
                    || (layout.ClassAxis == layout.TargetShape.Length - 1 && target.Rank > 0
                        && target.Shape[target.Rank - 1] == layout.TargetShape[layout.ClassAxis]));
            if (!sameRows) return null;   // this loss did not score a target of this shape
        }
        var values = target.Contiguous().AsSpan();
        long count = 0;
        if (layout.ClassIndex)
        {
            double upper = layout.Classes - 0.5;
            for (int i = 0; i < values.Length; i++)
            {
                double v = NumOps.ToDouble(values[i]);
                if (v > -0.5 && v < upper) count++;
            }
            return count;
        }
        int rank = layout.TargetShape.Length;
        if (rank <= 1) return 1;   // one sample: the loss is that sample's, not a mean over rows
        int axis = layout.ClassAxis;
        int classes = layout.TargetShape[axis];
        int inner = 1;
        for (int a = axis + 1; a < rank; a++) inner *= layout.TargetShape[a];
        int outer = values.Length / (classes * inner);
        for (int o = 0; o < outer; o++)
            for (int i = 0; i < inner; i++)
            {
                int baseIndex = o * classes * inner + i;
                for (int c = 0; c < classes; c++)
                    if (NumOps.ToDouble(values[baseIndex + c * inner]) != 0.0) { count++; break; }
            }
        return count;
    }

    internal bool ReadsClassIndexTargetsOverLastAxis(int logitsRank) =>
        !_classAxis.HasValue || (_classAxis.Value < 0 ? logitsRank + _classAxis.Value : _classAxis.Value) == logitsRank - 1;

    private int ResolveClassAxis(Tensor<T> predicted, Tensor<T> target)
    {
        int rank = predicted.Shape.Length;
        if (rank == 0)
            throw new ArgumentException("Cross-entropy logits must have at least one dimension.", nameof(predicted));

        if (_classAxis.HasValue)
        {
            int explicitAxis = _classAxis.Value < 0 ? rank + _classAxis.Value : _classAxis.Value;
            if (explicitAxis < 0 || explicitAxis >= rank)
            {
                throw new ArgumentOutOfRangeException(
                    "classAxis",
                    _classAxis.Value,
                    $"Class axis {_classAxis.Value} is outside logits rank {rank}.");
            }
            return explicitAxis;
        }

        int defaultAxis = rank - 1;

        if (target.Shape.Length == rank - 1)
        {
            int matchedAxis = -1;
            for (int axis = 0; axis < rank; axis++)
            {
                if (!ShapeMatchesWithAxisRemoved(predicted.Shape.ToArray(), target.Shape.ToArray(), axis))
                    continue;

                if (axis == defaultAxis)
                    return axis;

                if (matchedAxis < 0)
                    matchedAxis = axis;
            }

            if (matchedAxis >= 0)
                return matchedAxis;
        }

        if (target.Shape.Length == rank && ShapesEqual(predicted.Shape.ToArray(), target.Shape.ToArray()))
            return InferSoftTargetClassAxis(target, defaultAxis);

        return defaultAxis;
    }

    private static bool ShapeMatchesWithAxisRemoved(int[] predictedShape, int[] targetShape, int removedAxis)
    {
        if (predictedShape.Length != targetShape.Length + 1)
            return false;

        int targetAxis = 0;
        for (int axis = 0; axis < predictedShape.Length; axis++)
        {
            if (axis == removedAxis)
                continue;

            if (predictedShape[axis] != targetShape[targetAxis])
                return false;

            targetAxis++;
        }

        return true;
    }

    private static bool ShapesEqual(int[] left, int[] right)
    {
        if (left.Length != right.Length)
            return false;

        for (int i = 0; i < left.Length; i++)
            if (left[i] != right[i])
                return false;

        return true;
    }

    private int InferSoftTargetClassAxis(Tensor<T> target, int defaultAxis)
    {
        int rank = target.Shape.Length;
        if (rank <= 2)
            return defaultAxis;

        int alternateAxis = rank == 3 ? 0 : 1;
        if (alternateAxis == defaultAxis || alternateAxis >= rank)
            return defaultAxis;

        T defaultScore = ProbabilityAxisScore(target, defaultAxis);
        T alternateScore = ProbabilityAxisScore(target, alternateAxis);
        T tolerance = NumOps.FromDouble(1e-6);

        return NumOps.LessThan(alternateScore, tolerance)
            && NumOps.LessThan(NumOps.Add(alternateScore, tolerance), defaultScore)
            ? alternateAxis
            : defaultAxis;
    }

    private T ProbabilityAxisScore(Tensor<T> target, int axis)
    {
        // _shape, not Shape.ToArray(): every read below is read-only, so the defensive copy was
        // pure allocation on a per-call scoring path (ADNPERF001).
        int[] shape = target._shape;
        int axisSize = shape[axis];
        int inner = 1;
        for (int i = axis + 1; i < shape.Length; i++)
            inner *= shape[i];

        int outer = target.Length / (axisSize * inner);
        if (outer * inner == 0)
            return NumOps.MaxValue; // no slices: never preferred over a scored axis

        // Mean over every slice along the axis of |Σ_axis target - 1|.
        // Suspend GraphMode when scoring an untraced supervision target so TensorMean does not cross a host
        // scalar boundary inside a training graph trace.
        T ComputeAxisDeviationMean(Tensor<T> source)
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var axisSums = Engine.ReduceSum(source, new[] { axis }, keepDims: false);
            var deviation = Engine.TensorAbs(Engine.TensorSubtractScalar(axisSums, NumOps.One));
            return Engine.TensorMean(deviation);
        }

        if (target.LazySource is null)
        {
            using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
                return ComputeAxisDeviationMean(target);
        }

        return ComputeAxisDeviationMean(target);
    }

    private Tensor<T> ClassIndicesToOneHot(Tensor<T> indices, int numClasses, int classAxis, int[] oneHotShape)
    {
        var indicesShape = indices.Shape.ToArray();
        if (!ShapeMatchesWithAxisRemoved(oneHotShape, indicesShape, classAxis))
        {
            throw new ArgumentException(
                $"Class-index target shape [{string.Join(", ", indicesShape)}] must equal logits " +
                $"shape [{string.Join(", ", oneHotShape)}] with class axis {classAxis} removed.",
                nameof(indices));
        }

        // Build the one-hot with the class axis last: compare each rounded index against
        // 0..numClasses-1, so indices outside [0, numClasses) (e.g. an ignore sentinel) stay all-zero.
        // Then move that axis into its logits position.
        var lastAxisShape = new int[indicesShape.Length + 1];
        Array.Copy(indicesShape, lastAxisShape, indicesShape.Length);
        lastAxisShape[indicesShape.Length] = numClasses;
        var columnShape = (int[])lastAxisShape.Clone();
        columnShape[indicesShape.Length] = 1;

        var roundedIndices = Engine.Reshape(Engine.TensorRound(indices), columnShape);
        var classIds = Engine.TensorArange<T>(0, numClasses, 1);
        var oneHotLast = Engine.TensorEquals(
            Engine.TensorBroadcastTo(roundedIndices, lastAxisShape),
            Engine.TensorBroadcastTo(classIds, lastAxisShape));
        int rank = lastAxisShape.Length;
        if (classAxis == rank - 1)
            return oneHotLast.Contiguous();
        var perm = new int[rank];
        int src = 0;
        for (int dst = 0; dst < rank; dst++)
            perm[dst] = dst == classAxis ? rank - 1 : src++;
        return Engine.TensorPermute(oneHotLast, perm).Contiguous();
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T CalculateLossDirectCpu(ReadOnlySpan<T> lSpan, ReadOnlySpan<T> aSpan)
    {
        int n = lSpan.Length;
        double eps = NumericalStabilityHelper.SmallEpsilon;
        if (typeof(T) == typeof(double))
        {
            ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lSpan));
            ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(aSpan));
            double maxLogit = lRef;
            for (int i = 1; i < n; i++)
            {
                double v = Unsafe.Add(ref lRef, i);
                if (v > maxLogit) maxLogit = v;
            }

            double sumExp = 0.0;
            for (int i = 0; i < n; i++) sumExp += Math.Exp(Unsafe.Add(ref lRef, i) - maxLogit);
            double logSumExp = Math.Log(sumExp > eps ? sumExp : eps) + maxLogit;

            double dot = 0.0;
            for (int i = 0; i < n; i++) dot += Unsafe.Add(ref aRef, i) * (Unsafe.Add(ref lRef, i) - logSumExp);
            double loss = -dot;
            return Unsafe.As<double, T>(ref loss);
        }
        else
        {
            ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lSpan));
            ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(aSpan));
            float maxLogit = lRef;
            for (int i = 1; i < n; i++)
            {
                float v = Unsafe.Add(ref lRef, i);
                if (v > maxLogit) maxLogit = v;
            }

            double sumExp = 0.0;
            for (int i = 0; i < n; i++) sumExp += Math.Exp(Unsafe.Add(ref lRef, i) - maxLogit);
            double logSumExp = Math.Log(sumExp > eps ? sumExp : eps) + maxLogit;

            double dot = 0.0;
            for (int i = 0; i < n; i++) dot += Unsafe.Add(ref aRef, i) * (Unsafe.Add(ref lRef, i) - logSumExp);
            float loss = (float)(-dot);
            return Unsafe.As<float, T>(ref loss);
        }
    }

    private static Tensor<T> ComputeClassIndexLossDirectCpu(ReadOnlySpan<T> lSpan, ReadOnlySpan<T> tSpan, int rows, int classes)
    {
        double upper = classes - 0.5;
        double pickedTotal = 0.0;
        int validRows = 0;

        if (typeof(T) == typeof(double))
        {
            ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lSpan));
            ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tSpan));
            for (int r = 0; r < rows; r++)
            {
                double tv = Unsafe.Add(ref tRef, r);
                if (!(tv > -0.5 && tv < upper)) continue;
                int cls = (int)Math.Round(tv);
                if ((uint)cls >= (uint)classes) continue;

                int rowOff = r * classes;
                double maxLogit = Unsafe.Add(ref lRef, rowOff);
                for (int c = 1; c < classes; c++)
                {
                    double v = Unsafe.Add(ref lRef, rowOff + c);
                    if (v > maxLogit) maxLogit = v;
                }

                double sumExp = 0.0;
                for (int c = 0; c < classes; c++) sumExp += Math.Exp(Unsafe.Add(ref lRef, rowOff + c) - maxLogit);
                pickedTotal += (Unsafe.Add(ref lRef, rowOff + cls) - maxLogit) - Math.Log(sumExp);
                validRows++;
            }

            double val = -(pickedTotal / Math.Max(1, validRows));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = val;
            return scalar;
        }
        else
        {
            ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lSpan));
            ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tSpan));
            for (int r = 0; r < rows; r++)
            {
                double tv = Unsafe.Add(ref tRef, r);
                if (!(tv > -0.5 && tv < upper)) continue;
                int cls = (int)Math.Round(tv);
                if ((uint)cls >= (uint)classes) continue;

                int rowOff = r * classes;
                float maxLogit = Unsafe.Add(ref lRef, rowOff);
                for (int c = 1; c < classes; c++)
                {
                    float v = Unsafe.Add(ref lRef, rowOff + c);
                    if (v > maxLogit) maxLogit = v;
                }

                double sumExp = 0.0;
                for (int c = 0; c < classes; c++) sumExp += Math.Exp(Unsafe.Add(ref lRef, rowOff + c) - maxLogit);
                pickedTotal += (Unsafe.Add(ref lRef, rowOff + cls) - maxLogit) - Math.Log(sumExp);
                validRows++;
            }

            float val = (float)(-(pickedTotal / Math.Max(1, validRows)));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = val;
            return scalar;
        }
    }
}
