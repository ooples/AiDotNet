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
/// Implements the Focal Loss function, which gives more weight to hard-to-classify examples.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Focal Loss was designed to handle class imbalance in classification problems,
/// especially for object detection tasks where background examples vastly outnumber foreground objects.
/// 
/// It modifies the standard cross-entropy loss by adding a factor that reduces the loss contribution
/// from easy-to-classify examples and increases the importance of hard-to-classify examples.
/// 
/// The formula is: -a(1-p)^? * log(p) for positive class
///                 -(1-a)p^? * log(1-p) for negative class
/// Where:
/// - p is the model's estimated probability for the correct class
/// - a is a weighting factor that balances positive vs negative examples
/// - ? (gamma) is the focusing parameter that adjusts how much to focus on hard examples
/// 
/// Key properties:
/// - When ?=0, Focal Loss equals Cross-Entropy Loss
/// - Higher ? values increase focus on hard-to-classify examples
/// - a helps handle class imbalance by giving more weight to the minority class
/// 
/// This loss function is ideal for:
/// - Highly imbalanced datasets
/// - One-stage object detectors
/// - Any classification task where easy negatives dominate training
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.BinaryClassification)]
[LossTask(LossTask.MultiClass)]
[LossTask(LossTask.ObjectDetection)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, RequiresProbabilityInputs = true, HandlesImbalancedData = true, TestInputFormat = LossTestInputFormat.ProbabilityDistribution, ExpectedOutput = OutputType.Probabilities)]
public class FocalLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// The focusing parameter that down-weights easy examples.
    /// </summary>
    private readonly T _gamma;

    /// <summary>
    /// The weighting factor that balances positive vs negative examples.
    /// </summary>
    private readonly T _alpha;

    /// <summary>
    /// Initializes a new instance of the FocalLoss class.
    /// </summary>
    /// <param name="gamma">The focusing parameter that down-weights easy examples. Default is 2.0.</param>
    /// <param name="alpha">The weighting factor for positive class. Default is 0.25.</param>
    public FocalLoss(double gamma = 2.0, double alpha = 0.25)
    {
        _gamma = NumOps.FromDouble(gamma);
        _alpha = NumOps.FromDouble(alpha);
    }

    /// <summary>
    /// Calculates the Focal Loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted probabilities from the model.</param>
    /// <param name="actual">The actual (target) values (typically 0 or 1).</param>
    /// <returns>The focal loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return CalculateLossDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        // Clamp predicted values into [eps, 1 - eps] to prevent log(0) (NumericalStabilityHelper.ClampProbability)
        T eps = NumOps.FromDouble(NumericalStabilityHelper.SmallEpsilon);
        var p = Engine.TensorClamp(predicted.AsTensor(), eps, NumOps.Subtract(NumOps.One, eps));

        // Positive-class mask: 1 where actual == 1, 0 otherwise
        var isPositive = Engine.TensorEquals(actual.AsTensor(), NumOps.One);

        // pt is the probability of the target class
        var pt = Engine.TensorWhere(isPositive, p, Engine.ScalarMinusTensor(NumOps.One, p));

        // alpha term handles class imbalance
        var alphaT = Engine.TensorWhere(
            isPositive,
            Engine.TensorFullLike(p, _alpha),
            Engine.TensorFullLike(p, NumOps.Subtract(NumOps.One, _alpha)));

        // (1-pt)^gamma is the focusing term
        var focusingTerm = Engine.TensorPower(Engine.ScalarMinusTensor(NumOps.One, pt), _gamma);

        // -a(1-pt)^gamma log(pt), with SafeLog's floor log(max(pt, eps))
        var logPt = Engine.TensorLog(Engine.TensorClampMin(pt, eps));
        var sampleLoss = Engine.TensorMultiply(Engine.TensorNegate(alphaT), Engine.TensorMultiply(focusingTerm, logPt));
        T loss = Engine.TensorSum(sampleLoss);

        return NumOps.Divide(loss, NumOps.FromDouble(predicted.Length));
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
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        target = EnsureTargetMatchesPredicted(predicted, target);
        if (CanUseDirectCpu()
            && predicted.Length > 0
            && predicted.Length == target.Length
            && predicted is not SparseTensor<T>
            && target is not SparseTensor<T>
            && predicted.IsContiguous
            && target.IsContiguous
            && !predicted.HasPendingGpuData
            && !target.HasPendingGpuData
            && predicted._shape.AsSpan().SequenceEqual(target._shape.AsSpan()))
        {
            return ComputeTapeLossDirectCpu(predicted.AsSpan(), target.AsSpan());
        }

        // Focal = -mean(alpha * (1 - pt)^gamma * log(pt))
        var clamped = Engine.TensorClamp(predicted, NumOps.FromDouble(1e-7), NumOps.FromDouble(1.0 - 1e-7));
        var oneMinusP = Engine.ScalarMinusTensor(NumOps.One, clamped);
        var oneMinusT = Engine.ScalarMinusTensor(NumOps.One, target);
        // pt = target * p + (1-target) * (1-p)
        var pt = Engine.TensorAdd(
            Engine.TensorMultiply(target, clamped),
            Engine.TensorMultiply(oneMinusT, oneMinusP));
        var logPt = Engine.TensorLog(pt);
        var oneMinusPt = Engine.ScalarMinusTensor(NumOps.One, pt);
        var focalWeight = Engine.TensorPower(oneMinusPt, _gamma);

        // Match CalculateLoss's class-balanced alpha exactly. Applying _alpha to every element
        // silently underweights negative examples by (1 - alpha) / alpha (3x at the defaults),
        // so the tape gradient disagreed with the public forward loss for every zero target.
        var alphaT = Engine.TensorAdd(
            Engine.TensorMultiplyScalar(target, _alpha),
            Engine.TensorMultiplyScalar(oneMinusT, NumOps.Subtract(NumOps.One, _alpha)));
        var weighted = Engine.TensorMultiply(Engine.TensorMultiply(focalWeight, logPt), alphaT);
        var allAxes = Enumerable.Range(0, weighted.Shape.Length).ToArray();
        var mean = Engine.ReduceMean(weighted, allAxes, keepDims: false);
        return Engine.TensorNegate(mean);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double PowGamma(double x, double gamma)
    {
        if (gamma == 2.0) return x * x;
        if (gamma == 1.0) return x;
        if (gamma == 0.0) return 1.0;
        return Math.Pow(x, gamma);
    }

    private T CalculateLossDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan)
    {
        int n = pSpan.Length;
        double eps = NumericalStabilityHelper.SmallEpsilon;
        double oneMinusEps = 1.0 - eps;
        double alpha = NumOps.ToDouble(_alpha);
        double oneMinusAlpha = 1.0 - alpha;
        double gamma = NumOps.ToDouble(_gamma);
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                if (p < eps) p = eps;
                else if (p > oneMinusEps) p = oneMinusEps;
                bool pos = Unsafe.Add(ref yRef, i) == 1.0;
                double pt = pos ? p : (1.0 - p);
                double at = pos ? alpha : oneMinusAlpha;
                double logPt = Math.Log(pt < eps ? eps : pt);
                sum += -at * PowGamma(1.0 - pt, gamma) * logPt;
            }

            double res = sum / n;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                if (p < eps) p = eps;
                else if (p > oneMinusEps) p = oneMinusEps;
                bool pos = Unsafe.Add(ref yRef, i) == 1.0f;
                double pt = pos ? p : (1.0 - p);
                double at = pos ? alpha : oneMinusAlpha;
                double logPt = Math.Log(pt < eps ? eps : pt);
                sum += -at * PowGamma(1.0 - pt, gamma) * logPt;
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }

    private Tensor<T> ComputeTapeLossDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan)
    {
        int n = pSpan.Length;
        const double eps = 1e-7;
        const double oneMinusEps = 1.0 - eps;
        double alpha = NumOps.ToDouble(_alpha);
        double oneMinusAlpha = 1.0 - alpha;
        double gamma = NumOps.ToDouble(_gamma);
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tSpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                if (p < eps) p = eps;
                else if (p > oneMinusEps) p = oneMinusEps;
                double t = Unsafe.Add(ref tRef, i);
                double oneMinusT = 1.0 - t;
                double pt = t * p + oneMinusT * (1.0 - p);
                double alphaT = t * alpha + oneMinusT * oneMinusAlpha;
                sum += PowGamma(1.0 - pt, gamma) * Math.Log(pt) * alphaT;
            }

            double val = -(sum / n);
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = val;
            return scalar;
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tSpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                if (p < eps) p = eps;
                else if (p > oneMinusEps) p = oneMinusEps;
                double t = Unsafe.Add(ref tRef, i);
                double oneMinusT = 1.0 - t;
                double pt = t * p + oneMinusT * (1.0 - p);
                double alphaT = t * alpha + oneMinusT * oneMinusAlpha;
                sum += PowGamma(1.0 - pt, gamma) * Math.Log(pt) * alphaT;
            }

            float val = (float)(-(sum / n));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = val;
            return scalar;
        }
    }
}
