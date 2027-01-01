using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// Base class for loss function implementations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
public abstract class LossFunctionBase<T> : ILossFunction<T>
{
    /// <summary>
    /// The number of elements of <paramref name="target"/> this loss's mean reduction divides by, or <c>null</c> when it
    /// averages over every target element. Distributed training weights each rank's gradient by this count over the
    /// global count, so a loss that leaves targets out of its mean (cross-entropy's ignored rows) must report it.
    /// </summary>
    internal virtual long? CountMeanReductionElements(Tensor<T> target) => null;

    /// <summary>
    /// <see cref="CountMeanReductionElements(Tensor{T})"/> for the layout this loss reported to
    /// <see cref="MeanReductionCapture{T}"/> when it scored an objective, rather than the layout it scored last.
    /// </summary>
    internal virtual long? CountMeanReductionElements(Tensor<T> target, object? reductionLayout)
        => CountMeanReductionElements(target);

    private static readonly int[][] CachedAllAxes =
    {
        Array.Empty<int>(),
        new[] { 0 },
        new[] { 0, 1 },
        new[] { 0, 1, 2 },
        new[] { 0, 1, 2, 3 },
        new[] { 0, 1, 2, 3, 4 },
        new[] { 0, 1, 2, 3, 4, 5 },
        new[] { 0, 1, 2, 3, 4, 5, 6 },
        new[] { 0, 1, 2, 3, 4, 5, 6, 7 }
    };

    /// <summary>
    /// Returns a read-only axis array <c>[0, 1, ..., rank - 1]</c> without allocating for common tensor ranks (0..8).
    /// </summary>
    internal static int[] GetAllAxes(int rank)
    {
        if ((uint)rank < (uint)CachedAllAxes.Length)
        {
            return CachedAllAxes[rank];
        }

        var axes = new int[rank];
        for (int i = 0; i < rank; i++)
        {
            axes[i] = i;
        }
        return axes;
    }

    /// <summary>
    /// Provides operations for the numeric type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Gets the global execution engine for vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Initializes a new instance of the LossFunctionBase class.
    /// </summary>
    protected LossFunctionBase()
    {
        NumOps = MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Calculates the loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The loss value.</returns>
    public abstract T CalculateLoss(Vector<T> predicted, Vector<T> actual);

    /// <summary>
    /// Computes the loss as a scalar tensor using tape-differentiable engine operations.
    /// Gradients flow through this computation automatically via the gradient tape.
    /// </summary>
    /// <param name="predicted">The predicted tensor from the forward pass.</param>
    /// <param name="target">The target tensor.</param>
    /// <returns>A rank-0 scalar tensor containing the loss value.</returns>
    /// <remarks>
    /// Implementations define their math here and nowhere else. There is no hand-written
    /// derivative to keep in step with it, because the tape differentiates this method.
    /// </remarks>
    public abstract Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target);

    /// <summary>
    /// Whether this loss keeps a GPU result from one <see cref="ComputeTapeLoss"/> call and reads it in a later one (a
    /// basis or scale built on the device by its first call). A <see cref="AiDotNet.Tensors.Engines.TensorScope"/>
    /// around the call frees every GPU result it creates, so a caller scopes it only when this is false. The library's
    /// own losses keep none (a table they reuse is built on the host); a loss defined elsewhere, a derived one included,
    /// has not been checked, and a library loss that runs a caller's network, layer, callback or nested loss overrides
    /// this to answer for them.
    /// </summary>
    internal virtual bool KeepsResultsBetweenCalls => GetType().Assembly != typeof(LossFunctionBase<T>).Assembly;

    /// <summary>Whether splitting a batch across processes changes the objective before gradients are averaged.</summary>
    internal virtual bool CouplesRows => this is PairwiseRankingLoss<T> or DiceLoss<T> or ChannelwiseDiceLoss<T>
        or JaccardLoss<T> or CosineSimilarityLoss<T> or RootMeanSquaredErrorLoss<T>;


    /// <summary>
    /// Whether <see cref="ComputeTapeLoss"/> reads the target's values on the host (decoding encoded labels into index
    /// arrays, say) rather than through engine ops. A compiled training plan replays only engine ops, so it would keep
    /// the target decoded when it was traced for the whole run; a model training with such a loss takes the eager step.
    /// The library's own losses answer for themselves; a loss defined elsewhere, a derived one included, has not been
    /// checked and takes the eager step, as with <see cref="KeepsResultsBetweenCalls"/>.
    /// </summary>
    internal virtual bool ReadsTargetOnHost => GetType().Assembly != typeof(LossFunctionBase<T>).Assembly;

    // The predicted rank and class count EnsureTargetMatchesPredicted last one-hot encoded class indices against,
    // or -1 before it has. A compiled plan replays the one-hot (engine ops) but not the host-side label check, so
    // the fused step re-runs the check through ValidateIndexTargetOutsidePlan before each replay.
    [NonSerialized] private int _indexTargetPredictedRank = -1;
    [NonSerialized] private int _indexTargetClasses;

    /// <summary>
    /// Re-checks class-index labels on the host, outside any compiled plan: a plan traced with valid labels would
    /// otherwise one-hot an invalid label of a later batch to an all-zero row and drop the sample without an error.
    /// Does nothing until this loss has one-hot encoded index labels, or for a target that is already one-hot.
    /// </summary>
    internal virtual void ValidateIndexTargetOutsidePlan(Tensor<T> target)
    {
        if (_indexTargetPredictedRank < 0 || target is null || target.Shape.Length != _indexTargetPredictedRank - 1)
            return;
        ValidateClassIndices(target, _indexTargetClasses);
    }

    /// <summary>
    /// The value of a scalar tape loss and its gradient for each of <paramref name="inputs"/>, for losses that take
    /// more than one embedding.
    /// </summary>
    private protected static (T Loss, Tensor<T>[] Gradients) DifferentiateTapeLoss(Func<Tensor<T>> loss, params Tensor<T>[] inputs)
    {
        // A self-contained tape, as in LossFunctionExtensions.ComputeLossAndGradient.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var tape = new GradientTape<T>(new GradientTapeOptions { SuppressArenaScope = true });
        var value = loss();
        var gradients = tape.ComputeGradients(value, inputs);
        return (value[0], inputs.Select(input => gradients.TryGetValue(input, out var gradient) && gradient is not null
            ? gradient
            : throw new InvalidOperationException("The loss does not depend on one of its embeddings.")).ToArray());
    }

    /// <summary>
    /// Calculates both loss and gradient on GPU in a single pass.
    /// Default implementation differentiates <see cref="ComputeTapeLoss"/> on the CPU and uploads
    /// the result; override to compute both in a single GPU kernel invocation.
    /// </summary>
    /// <param name="predicted">The predicted GPU tensor from the model.</param>
    /// <param name="actual">The actual (target) GPU tensor.</param>
    /// <returns>A tuple containing the loss value and gradient tensor.</returns>
    /// <remarks>
    /// <para>
    /// The loss value and the gradient are read from a <b>single</b> tape recording rather than from
    /// two independent computations. Previously this method called the forward and a separately
    /// hand-written derivative, so the pair could disagree with no way to detect it; taking both from
    /// one differentiated forward makes that class of mismatch unrepresentable.
    /// </para>
    /// <para>
    /// The tape is scoped to this call because a GPU caller supplies already-materialized tensors and
    /// has no surrounding tape to record onto. Callers that do own a training tape should record
    /// <see cref="ComputeTapeLoss"/> on it directly instead of coming through here.
    /// </para>
    /// </remarks>
    public virtual (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (actual is null) throw new ArgumentNullException(nameof(actual));

        // Each output has one target. Broadcasting [N, 1] against [N], in either direction, would instead pair
        // every output with every example. Leave class-index and structured losses alone.
        var wider = predicted._shape.Length > actual._shape.Length ? predicted._shape : actual._shape;
        if ((this is HingeLoss<T> or HuberLoss<T> or LogCoshLoss<T> or MeanAbsoluteErrorLoss<T>
            or PoissonLoss<T> or SquaredHingeLoss<T> or MeanSquaredErrorLoss<T>)
            && Math.Abs(predicted._shape.Length - actual._shape.Length) == 1
            && wider[wider.Length - 1] == 1
            && predicted.Length == actual.Length)
        {
            actual = Engine.Reshape(actual, predicted._shape);
        }

        // The upload below would reduce a double gradient to single precision, so it stays where it was computed.
        if (GpuTensorHelper.NarrowsToSinglePrecision<T>())
            return LossFunctionExtensions.ComputeLossAndGradient<T>(this, predicted, actual);

        var engine = AiDotNetEngine.Current as DirectGpuTensorEngine;
        var backend = engine?.GetBackend() ?? throw new InvalidOperationException("GPU backend not available");

        var (loss, gradientTensor) = LossFunctionExtensions.ComputeLossAndGradient<T>(this, predicted, actual);
        var gradientGpu = GpuTensorHelper.UploadToGpu<T>(backend, gradientTensor, GpuTensorRole.Gradient);

        return (loss, gradientGpu);
    }

    /// <summary>
    /// Validates that the predicted and actual vectors have the same length.
    /// </summary>
    /// <param name="predicted">The predicted values vector.</param>
    /// <param name="actual">The actual values vector.</param>
    /// <exception cref="ArgumentException">Thrown when vectors have different lengths.</exception>
    protected void ValidateVectorLengths(Vector<T> predicted, Vector<T> actual)
    {
        if (predicted.Length != actual.Length)
        {
            throw new ArgumentException("Predicted and actual vectors must have the same length.");
        }
    }

    /// <summary>
    /// When the target has fewer dimensions than the prediction (e.g., integer
    /// class indices <c>[B, S]</c> vs logits <c>[B, S, V]</c>), auto-converts
    /// to one-hot encoding so pointwise loss operations (multiply, subtract)
    /// work without shape mismatch. Returns the target unchanged when shapes
    /// already match. Fixes #1114 — affects all classification loss functions.
    /// </summary>
    /// <remarks>
    /// <para>Only use this in classification-specific loss functions (cross-entropy,
    /// focal, sparse categorical). Do NOT use for contrastive, Wasserstein, or
    /// other non-classification losses where targets have different semantics.</para>
    /// <para>Validates that target shape is a prefix of predicted shape (all dims
    /// except the last class dimension must match). Throws on invalid class indices.</para>
    /// </remarks>
    protected Tensor<T> EnsureTargetMatchesPredicted(Tensor<T> predicted, Tensor<T> target)
    {
        if (target.Shape.Length >= predicted.Shape.Length)
            return target;

        int numClasses = predicted.Shape[predicted.Shape.Length - 1];

        // Validate shape prefix: target shape must match predicted shape
        // for all dimensions except the final class dimension.
        // e.g., predicted [B, S, V] requires target [B, S]
        if (target.Shape.Length != predicted.Shape.Length - 1)
        {
            throw new ArgumentException(
                $"Target rank ({target.Shape.Length}) must be exactly one less than predicted rank " +
                $"({predicted.Shape.Length}) for one-hot encoding. " +
                $"Target shape: [{string.Join(", ", target.Shape.ToArray())}], " +
                $"Predicted shape: [{string.Join(", ", predicted.Shape.ToArray())}].");
        }

        for (int d = 0; d < target.Shape.Length; d++)
        {
            if (target.Shape[d] != predicted.Shape[d])
            {
                throw new ArgumentException(
                    $"Target shape dimension {d} ({target.Shape[d]}) does not match " +
                    $"predicted shape dimension {d} ({predicted.Shape[d]}). " +
                    $"Target shape: [{string.Join(", ", target.Shape.ToArray())}], " +
                    $"Predicted shape: [{string.Join(", ", predicted.Shape.ToArray())}].");
            }
        }

        _indexTargetPredictedRank = predicted.Shape.Length;
        _indexTargetClasses = numClasses;

        if (!AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && target.LazySource is null
            && !Engine.SupportsGpu)
        {
            return BuildOneHotOnHost(predicted, target, numClasses);
        }

        ValidateClassIndices(target, numClasses);

        // One-hot along the last axis: compare each class index against 0..numClasses-1.
        var oneHotShape = predicted.Shape.ToArray();
        var columnShape = (int[])oneHotShape.Clone();
        columnShape[columnShape.Length - 1] = 1;
        var classIds = Engine.TensorArange<T>(0, numClasses, 1);
        return Engine.TensorEquals(
            Engine.TensorBroadcastTo(Engine.Reshape(target, columnShape), oneHotShape),
            Engine.TensorBroadcastTo(classIds, oneHotShape));
    }

    // Every target value must be an integer class index in [0, numClasses).
    private void ValidateClassIndices(Tensor<T> target, int numClasses)
    {
        if (target.LazySource is null)
        {
            if (!Engine.SupportsGpu)
            {
                ValidateClassIndicesOnHost(target, numClasses);
                return;
            }

            using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
                ValidateClassIndicesCore(target, numClasses);
            return;
        }

        ValidateClassIndicesCore(target, numClasses);
    }

    [AiDotNet.Attributes.ScalarKernel("single-pass host class-index validation avoids allocating 10+ intermediate tensors when validating integer labels on CPU")]
    private void ValidateClassIndicesOnHost(Tensor<T> target, int numClasses)
    {
        int length = target.Length;
        if (length == 0)
        {
            return;
        }

        var contiguous = target.IsContiguous ? target : target.Contiguous();
        var span = contiguous.AsSpan();

        if (typeof(T) == typeof(float))
        {
            ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < length; i++)
            {
                float v = Unsafe.Add(ref srcRef, i);
                double dv = v;
                if (double.IsNaN(dv) || double.IsInfinity(dv) || dv != Math.Truncate(dv) || Math.Abs(dv) > int.MaxValue)
                {
                    throw new ArgumentException(
                        $"Target value {v} at position {i} is not an integer class index.");
                }

                int classIdx = (int)dv;
                if (classIdx < 0 || classIdx >= numClasses)
                {
                    throw new ArgumentOutOfRangeException(nameof(target),
                        $"Class index {classIdx} at position {i} is out of range [0, {numClasses}). " +
                        "Target values must be valid class indices.");
                }
            }

            return;
        }

        if (typeof(T) == typeof(double))
        {
            ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < length; i++)
            {
                double dv = Unsafe.Add(ref srcRef, i);
                if (double.IsNaN(dv) || double.IsInfinity(dv) || dv != Math.Truncate(dv) || Math.Abs(dv) > int.MaxValue)
                {
                    throw new ArgumentException(
                        $"Target value {dv} at position {i} is not an integer class index.");
                }

                int classIdx = (int)dv;
                if (classIdx < 0 || classIdx >= numClasses)
                {
                    throw new ArgumentOutOfRangeException(nameof(target),
                        $"Class index {classIdx} at position {i} is out of range [0, {numClasses}). " +
                        "Target values must be valid class indices.");
                }
            }

            return;
        }

        for (int i = 0; i < length; i++)
        {
            T raw = span[i];
            double dv = NumOps.ToDouble(raw);
            if (double.IsNaN(dv) || double.IsInfinity(dv) || dv != Math.Truncate(dv) || Math.Abs(dv) > int.MaxValue)
            {
                throw new ArgumentException(
                    $"Target value {raw} at position {i} is not an integer class index.");
            }

            int classIdx = (int)dv;
            // The double view can round a fractional label onto an integer (1.0000000000000000000000000001m
            // becomes 1.0): the original value must equal its class index exactly.
            if (!NumOps.Equals(raw, NumOps.FromDouble(classIdx)))
            {
                throw new ArgumentException(
                    $"Target value {raw} at position {i} is not an integer class index.");
            }

            if (classIdx < 0 || classIdx >= numClasses)
            {
                throw new ArgumentOutOfRangeException(nameof(target),
                    $"Class index {classIdx} at position {i} is out of range [0, {numClasses}). " +
                    "Target values must be valid class indices.");
            }
        }
    }

    [AiDotNet.Attributes.ScalarKernel("single-pass host class-index validation and one-hot scatter avoids allocating 10+ validation tensors and two full broadcast tensors on eager CPU")]
    private Tensor<T> BuildOneHotOnHost(Tensor<T> predicted, Tensor<T> target, int numClasses)
    {
        var oneHot = TensorAllocator.RentUninitialized<T>(predicted._shape);
        try
        {
            var dstSpan = oneHot.AsWritableSpan();
            // default(T) is the numeric zero only for primitive types; others (e.g. Multivector<T>, a class)
            // are filled with their own zero.
            if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            {
                dstSpan.Clear();
            }
            else
            {
                dstSpan.Fill(NumOps.Zero);
            }

            int length = target.Length;
            if (length == 0)
            {
                return oneHot;
            }

            var contiguous = target.IsContiguous ? target : target.Contiguous();
            var srcSpan = contiguous.AsSpan();

            if (typeof(T) == typeof(float))
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < length; i++)
                {
                    float v = Unsafe.Add(ref srcRef, i);
                    double dv = v;
                    if (double.IsNaN(dv) || double.IsInfinity(dv) || dv != Math.Truncate(dv) || Math.Abs(dv) > int.MaxValue)
                    {
                        throw new ArgumentException(
                            $"Target value {v} at position {i} is not an integer class index.");
                    }

                    int classIdx = (int)dv;
                    if (classIdx < 0 || classIdx >= numClasses)
                    {
                        throw new ArgumentOutOfRangeException(nameof(target),
                            $"Class index {classIdx} at position {i} is out of range [0, {numClasses}). " +
                            "Target values must be valid class indices.");
                    }

                    Unsafe.Add(ref dstRef, i * numClasses + classIdx) = 1f;
                }

                return oneHot;
            }

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < length; i++)
                {
                    double dv = Unsafe.Add(ref srcRef, i);
                    if (double.IsNaN(dv) || double.IsInfinity(dv) || dv != Math.Truncate(dv) || Math.Abs(dv) > int.MaxValue)
                    {
                        throw new ArgumentException(
                            $"Target value {dv} at position {i} is not an integer class index.");
                    }

                    int classIdx = (int)dv;
                    if (classIdx < 0 || classIdx >= numClasses)
                    {
                        throw new ArgumentOutOfRangeException(nameof(target),
                            $"Class index {classIdx} at position {i} is out of range [0, {numClasses}). " +
                            "Target values must be valid class indices.");
                    }

                    Unsafe.Add(ref dstRef, i * numClasses + classIdx) = 1.0;
                }

                return oneHot;
            }

            T one = NumOps.One;
            for (int i = 0; i < length; i++)
            {
                T raw = srcSpan[i];
                double dv = NumOps.ToDouble(raw);
                if (double.IsNaN(dv) || double.IsInfinity(dv) || dv != Math.Truncate(dv) || Math.Abs(dv) > int.MaxValue)
                {
                    throw new ArgumentException(
                        $"Target value {raw} at position {i} is not an integer class index.");
                }

                int classIdx = (int)dv;
                // Exact check on the original value (see ValidateClassIndicesOnHost).
                if (!NumOps.Equals(raw, NumOps.FromDouble(classIdx)))
                {
                    throw new ArgumentException(
                        $"Target value {raw} at position {i} is not an integer class index.");
                }

                if (classIdx < 0 || classIdx >= numClasses)
                {
                    throw new ArgumentOutOfRangeException(nameof(target),
                        $"Class index {classIdx} at position {i} is out of range [0, {numClasses}). " +
                        "Target values must be valid class indices.");
                }

                dstSpan[i * numClasses + classIdx] = one;
            }

            return oneHot;
        }
        catch
        {
            TensorAllocator.Return(oneHot);
            throw;
        }
    }

    private void ValidateClassIndicesCore(Tensor<T> target, int numClasses)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // Validate every target value at once: it must be an integer class index in [0, numClasses).
        // A value is not an integer class index when it has a fractional part (NaN included) or lies
        // outside the int range, where the old (int) cast could not represent it.
        var flatTarget = Engine.Reshape(target, new[] { target.Length });
        var notInteger = Engine.TensorMax(
            Engine.TensorNotEquals(flatTarget, Engine.TensorTrunc(flatTarget)),
            Engine.TensorGreaterThan(Engine.TensorAbs(flatTarget), NumOps.FromDouble(int.MaxValue)));
        var outOfRange = Engine.TensorMax(
            Engine.TensorLessThan(flatTarget, NumOps.Zero),
            Engine.TensorGreaterThan(flatTarget, NumOps.FromDouble(numClasses - 1)));
        var invalid = Engine.TensorMax(notInteger, outOfRange);
        if (target.Length > 0 && NumOps.GreaterThan(Engine.TensorMaxValue(invalid), NumOps.Zero))
        {
            // First offending position, reported exactly as the per-element check did.
            int i = Engine.TensorArgMax(invalid, 0).GetFlat(0);
            T rawVal = flatTarget.GetFlat(i);
            if (NumOps.GreaterThan(notInteger.GetFlat(i), NumOps.Zero))
            {
                throw new ArgumentException(
                    $"Target value {rawVal} at position {i} is not an integer class index.");
            }

            // An integral value within the int range: the class index is exact.
            int classIdx = NumOps.ToInt32(rawVal);
            throw new ArgumentOutOfRangeException(nameof(target),
                $"Class index {classIdx} at position {i} is out of range [0, {numClasses}). " +
                "Target values must be valid class indices.");
        }
    }

    /// <summary>
    /// Element-wise <c>NumericalStabilityHelper.SafeLog</c>: log(max(x, epsilon)).
    /// </summary>
    private protected Tensor<T> SafeLogTensor(Tensor<T> values, double epsilon = NumericalStabilityHelper.DefaultEpsilon)
    {
        return Engine.TensorLog(Engine.TensorClampMin(values, NumOps.FromDouble(epsilon)));
    }

    /// <summary>
    /// Element-wise <c>NumericalStabilityHelper.SafeDiv</c>: a denominator whose
    /// magnitude is below epsilon is replaced by epsilon carrying the denominator's sign (+epsilon for 0).
    /// </summary>
    private protected Tensor<T> SafeDivideTensor(
        Tensor<T> numerator, Tensor<T> denominator, double epsilon = NumericalStabilityHelper.DefaultEpsilon)
    {
        T eps = NumOps.FromDouble(epsilon);
        var signedEps = Engine.TensorWhere(
            Engine.TensorLessThan(denominator, NumOps.Zero),
            Engine.TensorFullLike(denominator, NumOps.Negate(eps)),
            Engine.TensorFullLike(denominator, eps));
        var safeDenominator = Engine.TensorWhere(
            Engine.TensorLessThan(Engine.TensorAbs(denominator), eps), signedEps, denominator);
        return Engine.TensorDivide(numerator, safeDenominator);
    }

    /// <summary>
    /// A copy with storage of its own, for a table a loss keeps between steps. An engine result comes from the running
    /// step's pool, which hands its buffer out again once the step is over.
    /// </summary>
    private protected static Tensor<T> Owned(Tensor<T> table)
    {
        using var suspended = AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording();
        return new(table.Shape.ToArray(), new Vector<T>(table.ToArray()));
    }
}

/// <summary>
/// Marks a loss whose <see cref="LossFunctionBase{T}.ComputeTapeLoss"/> is the mean, over every element, of a term that
/// depends only on that element's prediction and target: mean_i l(p_i, t_i). For such a loss the gradient of one batch
/// call, times the batch size, is each element's gradient, so per-sample backward chains can take all of a batch's loss
/// gradients from one tape instead of one tape per sample. Read with inherit: false, so a subclass that overrides the
/// loss is not assumed to keep the property.
/// </summary>
[AttributeUsage(AttributeTargets.Class, Inherited = false)]
internal sealed class ElementwiseMeanLossAttribute : Attribute
{
}
