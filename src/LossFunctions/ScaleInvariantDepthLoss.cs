using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// Scale-invariant depth loss function for depth estimation training.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This loss function is specifically designed for training depth estimation models.
/// It handles the inherent scale ambiguity in monocular depth estimation by focusing on the
/// relative depth relationships between pixels rather than absolute depth values.
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// The loss is computed as: (1/n) * Σ(d²) - (λ/n²) * (Σd)²
/// where d = log(pred) - log(actual), and λ controls the scale-invariance penalty.
/// </para>
/// <para>
/// <b>Reference:</b> Eigen et al., "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network"
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.DepthEstimation)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, ExpectedOutput = OutputType.Continuous)]
public class ScaleInvariantDepthLoss<T> : LossFunctionBase<T>
{
    private readonly double _lambda;

    /// <summary>
    /// Initializes a new instance of the ScaleInvariantDepthLoss class.
    /// </summary>
    /// <param name="lambda">The scale-invariance weight (default: 0.5). Higher values increase scale invariance.</param>
    public ScaleInvariantDepthLoss(double lambda = 0.5)
    {
        _lambda = lambda;
    }

    /// <inheritdoc/>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        int n = predicted.Length;
        if (n > 0 && CanUseDirectCpu())
        {
            return ComputeDirectCpu(predicted.AsSpan(), actual.AsSpan(), _lambda, 1e-8, absBeforeLog: false);
        }

        // Log difference
        T logOffset = NumOps.FromDouble(1e-8);
        var predLog = Engine.TensorLog(Engine.TensorAddScalar(predicted.AsTensor(), logOffset));
        var actLog = Engine.TensorLog(Engine.TensorAddScalar(actual.AsTensor(), logOffset));
        var diff = Engine.TensorSubtract(predLog, actLog);

        T sum = Engine.TensorSum(Engine.TensorMultiply(diff, diff));
        T sumDiff = Engine.TensorSum(diff);

        // Scale-invariant loss: (1/n) * sum(d^2) - (lambda/n^2) * sum(d)^2
        T count = NumOps.FromDouble(n);
        T meanSquared = NumOps.Divide(sum, count);
        T meanDiff = NumOps.Divide(sumDiff, count);

        return NumOps.Subtract(meanSquared, NumOps.Multiply(NumOps.FromDouble(_lambda), NumOps.Multiply(meanDiff, meanDiff)));
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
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
            T val = ComputeDirectCpu(predicted.AsSpan(), target.AsSpan(), _lambda, 1e-7, absBeforeLog: true);
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Scale-invariant: mean(d²) - lambda/n² * sum(d)²  where d = log(pred) - log(target)
        var safePred = Engine.TensorAbs(Engine.TensorAddScalar(predicted, NumOps.FromDouble(1e-7)));
        var safeTarget = Engine.TensorAbs(Engine.TensorAddScalar(target, NumOps.FromDouble(1e-7)));
        var logPred = Engine.TensorLog(safePred);
        var logTarget = Engine.TensorLog(safeTarget);
        var d = Engine.TensorSubtract(logPred, logTarget);
        var dSquared = Engine.TensorMultiply(d, d);
        var allAxes = Enumerable.Range(0, d.Shape.Length).ToArray();
        double n = d.Length > 0 ? d.Length : 1.0;
        var meanDSq = Engine.ReduceMean(dSquared, allAxes, keepDims: false);
        // Σd is computed as mean(d)·n rather than ReduceSum(d): for a full reduction (all axes,
        // keepDims=false) ReduceMean and ReduceSum can return DIFFERENT ranks (scalar [] vs [1]),
        // and subtracting the two mismatched-rank terms threw "Tensor shapes must match. Got [1] and []".
        // Deriving both terms from ReduceMean keeps them the same rank. Mathematically identical:
        // (λ/n²)·(Σd)² = (λ/n²)·(n·mean(d))² and mean(d²) is unchanged.
        var meanD = Engine.ReduceMean(d, allAxes, keepDims: false);
        var sumD = Engine.TensorMultiplyScalar(meanD, NumOps.FromDouble(n));
        var sumDSq = Engine.TensorMultiply(sumD, sumD);
        var scaledSumDSq = Engine.TensorMultiplyScalar(sumDSq, NumOps.FromDouble(_lambda / (n * n)));
        return Engine.TensorSubtract(meanDSq, scaledSumDSq);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double lambda, double eps, bool absBeforeLog)
    {
        int n = pSpan.Length;
        double sumD = 0.0;
        double sumDSq = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double pVal = Unsafe.Add(ref pRef, i) + eps;
                double yVal = Unsafe.Add(ref yRef, i) + eps;
                if (absBeforeLog)
                {
                    pVal = Math.Abs(pVal);
                    yVal = Math.Abs(yVal);
                }

                double d = Math.Log(pVal) - Math.Log(yVal);
                sumD += d;
                sumDSq += d * d;
            }

            double invN = 1.0 / n;
            double meanD = sumD * invN;
            double res = (sumDSq * invN) - lambda * (meanD * meanD);
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double pVal = (double)Unsafe.Add(ref pRef, i) + eps;
                double yVal = (double)Unsafe.Add(ref yRef, i) + eps;
                if (absBeforeLog)
                {
                    pVal = Math.Abs(pVal);
                    yVal = Math.Abs(yVal);
                }

                double d = Math.Log(pVal) - Math.Log(yVal);
                sumD += d;
                sumDSq += d * d;
            }

            double invN = 1.0 / n;
            double meanD = sumD * invN;
            float res = (float)((sumDSq * invN) - lambda * (meanD * meanD));
            return Unsafe.As<float, T>(ref res);
        }
    }
}
