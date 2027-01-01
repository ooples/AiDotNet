

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// Implements the Categorical Cross Entropy loss function for multi-class classification.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Categorical Cross Entropy is used for multi-class classification problems,
/// where you need to assign inputs to one of several categories (like classifying images as dog, cat, bird, etc.).
/// 
/// It measures how well the predicted probability distribution matches the actual distribution of classes.
/// 
/// The formula is: CCE = -(1/n) * ?[?(actual_j * log(predicted_j))]
/// 
/// Where:
/// - actual_j is usually a one-hot encoded vector (1 for the correct class, 0 for others)
/// - predicted_j is the predicted probability for each class (typically from a softmax output)
/// - The inner sum is over all classes, and the outer sum is over all samples
/// 
/// Key properties:
/// - Predicted values should be probabilities (between 0 and 1) that sum to 1 across classes
/// - It heavily penalizes confident incorrect predictions
/// - It's the standard loss function for multi-class neural network classifiers
/// - Often used together with the softmax activation function in the output layer
/// 
/// This loss function is ideal when your model needs to choose one option from multiple possibilities.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.MultiClass)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, RequiresProbabilityInputs = true, SupportsClassWeights = true, TestInputFormat = LossTestInputFormat.ProbabilityDistribution, ExpectedOutput = OutputType.Probabilities)]
public class CategoricalCrossEntropyLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Label-smoothing coefficient ε in [0, 1). 0 disables smoothing (plain one-hot targets).
    /// </summary>
    private readonly double _labelSmoothing;

    /// <summary>
    /// Initializes a new instance of the CategoricalCrossEntropyLoss class.
    /// </summary>
    /// <param name="labelSmoothing">
    /// Label-smoothing coefficient ε in [0, 1), default 0 (no smoothing). When ε &gt; 0 the one-hot
    /// target y is replaced by <c>(1 - ε)·y + ε/K</c> (K = number of classes) before the loss and
    /// gradient are computed — the "Attention Is All You Need" (Vaswani et al. 2017) regularizer
    /// (they use ε = 0.1). Smoothing keeps the optimal softmax output off the hard 0/1 rail, so the
    /// softmax gradient never vanishes into a saturated state — this is what lets batched
    /// (averaged-gradient) training keep learning instead of overshooting into a frozen local optimum.
    /// </param>
    public CategoricalCrossEntropyLoss(double labelSmoothing = 0.0)
    {
        if (labelSmoothing < 0.0 || labelSmoothing >= 1.0)
            throw new ArgumentOutOfRangeException(
                nameof(labelSmoothing), labelSmoothing, "Label smoothing must be in [0, 1).");
        _labelSmoothing = labelSmoothing;
    }

    /// <summary>
    /// Calculates the Categorical Cross Entropy loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values (probabilities that sum to 1 across categories).</param>
    /// <param name="actual">The actual (target) values (typically one-hot encoded).</param>
    /// <returns>The categorical cross entropy loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return CalculateLossDirectCpu(predicted.AsSpan(), actual.AsSpan(), _labelSmoothing);
        }

        actual = SmoothActual(actual);

        // -Σ(actual * log(predicted)), with SafeLog's floor: log(max(predicted, eps))
        T eps = NumOps.FromDouble(NumericalStabilityHelper.SmallEpsilon);
        var logP = Engine.TensorLog(Engine.TensorClampMin(predicted.AsTensor(), eps));
        T sum = Engine.TensorSum(Engine.TensorMultiply(actual.AsTensor(), logP));

        return NumOps.Negate(sum);
    }

    /// <summary>
    /// Calculates the loss and its gradient on the current engine and leaves the gradient on the GPU.
    /// </summary>
    /// <param name="predicted">The predicted GPU tensor from the model.</param>
    /// <param name="actual">The actual (target) GPU tensor.</param>
    /// <returns>A tuple containing the loss value and gradient tensor.</returns>
    /// <remarks>
    /// Uses this class's own loss definition. The backends' kernel of the same name differs from it in scale or formula.
    /// </remarks>
    public override (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual) =>
        base.CalculateLossAndGradientGpu(predicted, actual);

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Contract: <paramref name="predicted"/> must already be a probability
    /// distribution (the output of a softmax layer or otherwise
    /// non-negative with a last-axis sum of ~1). This matches the class
    /// docstring's formula <c>CCE = -Σ actual * log(predicted)</c> and
    /// the <see cref="CalculateLoss(Vector{T}, Vector{T})"/> branch
    /// above — both of which treat <paramref name="predicted"/> as
    /// probabilities.
    /// </para>
    /// <para>
    /// If your model produces raw logits instead, use
    /// <see cref="CrossEntropyWithLogitsLoss{T}"/>, which applies
    /// <c>log_softmax</c> internally. Using this loss on top of a
    /// softmax output used to silently apply softmax a second time
    /// here, which squashed the already-normalized distribution toward
    /// uniform and made gradients vanish at initialization — the
    /// symptom in issue #1187 where <c>Transformer&lt;T&gt;.Train()</c>
    /// plateaued at <c>log(V)/V</c> from epoch 1.
    /// </para>
    /// </remarks>
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        target = EnsureTargetMatchesPredicted(predicted, target);
        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && predicted.Length > 0
            && predicted.Length == target.Length
            && predicted._shape.Length > 0
            && predicted is not SparseTensor<T>
            && target is not SparseTensor<T>
            && predicted.IsContiguous
            && target.IsContiguous
            && !predicted.HasPendingGpuData
            && !target.HasPendingGpuData
            && predicted._shape.AsSpan().SequenceEqual(target._shape.AsSpan()))
        {
            return ComputeTapeLossDirectCpu(
                predicted.AsSpan(),
                target.AsSpan(),
                predicted._shape[predicted._shape.Length - 1],
                _labelSmoothing);
        }

        target = SmoothTarget(target);
        // Categorical CE per sample = -Σ_class target * log(predicted + eps),
        // summed over the class (last) axis, then averaged over any remaining
        // batch / sequence axes. This matches PyTorch's
        // nn.CrossEntropyLoss(reduction='mean') and the scalar
        // CalculateLoss(Vector, Vector) above — both of which sum (do not
        // average) across classes. Averaging over the class axis here would
        // silently divide the loss and the back-propagated gradient by V,
        // which is the 1/V scaling reported in issue #1191.
        // Clamp predicted into [eps, 1] before the log (mirrors BinaryCrossEntropyLoss).
        // Adding eps (the previous `predicted + 1e-7`) prevented log(0) but pushed an
        // already-confident prediction ABOVE 1 — e.g. a perfectly-memorised p=1.0 became
        // 1.0000001, so log(1.0000001)=+1e-7 and the negated per-class term made the loss
        // a tiny NEGATIVE value (-1e-7). Categorical cross-entropy is mathematically ≥ 0;
        // a model that learns perfectly (p[target]→1) must not produce a negative loss.
        // Clamping (not adding) fixes both ends: log(0) is bounded below, log(>1) above.
        // NOTE (stable-log audit): the two-sided TensorClamp is REQUIRED here — the floor-only
        // ops (TensorClampMin / TensorMax(tensor, scalar)) do not record a tape backward in the
        // shipped Tensors build, so substituting them silently zeros the loss gradient and
        // training stops learning (Issue1559 label-smoothing convergence). TensorClamp is the
        // tape-aware primitive, so it stays.
        var safePredicted = Engine.TensorClamp(predicted, NumOps.FromDouble(1e-7), NumOps.One);
        var logP = Engine.TensorLog(safePredicted);
        var product = Engine.TensorMultiply(target, logP);

        int lastAxis = product.Shape.Length - 1;
        var perSample = Engine.ReduceSum(product, new[] { lastAxis }, keepDims: false);

        // For 1D inputs (a single unbatched sample), perSample is rank-0 —
        // there are no batch axes to average over.
        if (perSample.Shape.Length == 0)
            return Engine.TensorNegate(perSample);

        var batchAxes = Enumerable.Range(0, perSample.Shape.Length).ToArray();
        var mean = Engine.ReduceMean(perSample, batchAxes, keepDims: false);
        return Engine.TensorNegate(mean);
    }

    /// <summary>
    /// Applies label smoothing to a one-hot target VECTOR: <c>(1 - ε)·y + ε/K</c> where K is the
    /// class count. Returns the input unchanged when smoothing is disabled (ε = 0).
    /// </summary>
    private Vector<T> SmoothActual(Vector<T> actual)
    {
        if (_labelSmoothing <= 0.0) return actual;
        int k = actual.Length;
        if (k == 0) return actual;
        T keep = NumOps.FromDouble(1.0 - _labelSmoothing);
        T add = NumOps.FromDouble(_labelSmoothing / k);
        return Engine.TensorAddScalar(Engine.TensorMultiplyScalar(actual.AsTensor(), keep), add).ToVector();
    }

    /// <summary>
    /// Applies label smoothing to a one-hot target TENSOR along its last (class) axis:
    /// <c>(1 - ε)·y + ε/K</c>. Returns the input unchanged when smoothing is disabled (ε = 0).
    /// The target is a constant (not a tape variable), so these element-wise ops do not affect the
    /// back-propagated gradient path — they only reshape the loss's target distribution.
    /// </summary>
    private Tensor<T> SmoothTarget(Tensor<T> target)
    {
        if (_labelSmoothing <= 0.0) return target;
        int rank = target.Shape.Length;
        if (rank == 0) return target;
        int k = target.Shape[rank - 1];
        if (k == 0) return target;
        return Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(target, NumOps.FromDouble(1.0 - _labelSmoothing)),
            NumOps.FromDouble(_labelSmoothing / k));
    }

    internal Tensor<T> SmoothTargetForFusedReadout(Tensor<T> target) => SmoothTarget(target);

    private static T CalculateLossDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double labelSmoothing)
    {
        int n = pSpan.Length;
        double eps = NumericalStabilityHelper.SmallEpsilon;
        bool smooth = labelSmoothing > 0.0;
        double keep = 1.0 - labelSmoothing;
        double add = labelSmoothing / n;
        double sum = 0.0;

        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            if (smooth)
            {
                for (int i = 0; i < n; i++)
                {
                    double p = Unsafe.Add(ref pRef, i);
                    double y = keep * Unsafe.Add(ref yRef, i) + add;
                    sum += y * Math.Log(p > eps ? p : eps);
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    double p = Unsafe.Add(ref pRef, i);
                    sum += Unsafe.Add(ref yRef, i) * Math.Log(p > eps ? p : eps);
                }
            }

            double res = -sum;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            if (smooth)
            {
                for (int i = 0; i < n; i++)
                {
                    double p = Unsafe.Add(ref pRef, i);
                    double y = keep * Unsafe.Add(ref yRef, i) + add;
                    sum += y * Math.Log(p > eps ? p : eps);
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    double p = Unsafe.Add(ref pRef, i);
                    sum += Unsafe.Add(ref yRef, i) * Math.Log(p > eps ? p : eps);
                }
            }

            float res = (float)(-sum);
            return Unsafe.As<float, T>(ref res);
        }
    }

    private static Tensor<T> ComputeTapeLossDirectCpu(
        ReadOnlySpan<T> pSpan,
        ReadOnlySpan<T> ySpan,
        int numClasses,
        double labelSmoothing)
    {
        int n = pSpan.Length;
        int numSamples = numClasses > 0 ? n / numClasses : 1;
        const double eps = 1e-7;
        bool smooth = labelSmoothing > 0.0 && numClasses > 0;
        double keep = 1.0 - labelSmoothing;
        double add = smooth ? labelSmoothing / numClasses : 0.0;
        double sum = 0.0;

        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            if (smooth)
            {
                for (int i = 0; i < n; i++)
                {
                    double p = Unsafe.Add(ref pRef, i);
                    if (p < eps) p = eps;
                    else if (p > 1.0) p = 1.0;
                    double y = keep * Unsafe.Add(ref yRef, i) + add;
                    sum += y * Math.Log(p);
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    double y = Unsafe.Add(ref yRef, i);
                    if (y == 0.0) continue;
                    double p = Unsafe.Add(ref pRef, i);
                    if (p < eps) p = eps;
                    else if (p > 1.0) p = 1.0;
                    sum += y * Math.Log(p);
                }
            }

            double val = -(sum / numSamples);
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = val;
            return scalar;
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            if (smooth)
            {
                for (int i = 0; i < n; i++)
                {
                    double p = Unsafe.Add(ref pRef, i);
                    if (p < eps) p = eps;
                    else if (p > 1.0) p = 1.0;
                    double y = keep * Unsafe.Add(ref yRef, i) + add;
                    sum += y * Math.Log(p);
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    double y = Unsafe.Add(ref yRef, i);
                    if (y == 0.0) continue;
                    double p = Unsafe.Add(ref pRef, i);
                    if (p < eps) p = eps;
                    else if (p > 1.0) p = 1.0;
                    sum += y * Math.Log(p);
                }
            }

            float val = (float)(-(sum / numSamples));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = val;
            return scalar;
        }
    }
}
