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
/// Implements the Binary Cross Entropy loss function for binary classification problems.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Binary Cross Entropy is used when classifying data into two categories,
/// such as spam/not-spam, positive/negative sentiment, or disease/no-disease.
/// 
/// The formula is: BCE = -(1/n) * ?[actual * log(predicted) + (1-actual) * log(1-predicted)]
/// 
/// It measures how well predicted probabilities match actual binary outcomes:
/// - When the actual value is 1, it evaluates how close the prediction is to 1
/// - When the actual value is 0, it evaluates how close the prediction is to 0
/// 
/// Key properties:
/// - Predicted values must be probabilities (between 0 and 1)
/// - Actual values are typically 0 or 1 (binary labels)
/// - It heavily penalizes confident mistakes (predicting 0.01 when the true value is 1)
/// - It's the preferred loss function for binary classification problems
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.BinaryClassification)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, RequiresProbabilityInputs = true, ExpectedOutput = OutputType.Probabilities)]
public class BinaryCrossEntropyLoss<T> : LossFunctionBase<T>
{
    private const double TapeLossEpsilon = 1e-7;
    /// <summary>
    /// Initializes a new instance of the BinaryCrossEntropyLoss class.
    /// </summary>
    public BinaryCrossEntropyLoss()
    {
    }

    /// <summary>
    /// Calculates the Binary Cross Entropy loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values (probabilities between 0 and 1).</param>
    /// <param name="actual">The actual (target) values (typically 0 or 1).</param>
    /// <returns>The binary cross entropy loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return CalculateLossDirectCpu(predicted.AsSpan(), actual.AsSpan(), NumericalStabilityHelper.SmallEpsilon);
        }

        // Clamp values to prevent log(0): p and (1 - p) are both clamped into [eps, 1 - eps]
        // (NumericalStabilityHelper.ClampProbability), so SafeLog reduces to a plain log.
        T eps = NumOps.FromDouble(NumericalStabilityHelper.SmallEpsilon);
        T oneMinusEps = NumOps.Subtract(NumOps.One, eps);
        var y = actual.AsTensor();
        var p = Engine.TensorClamp(predicted.AsTensor(), eps, oneMinusEps);
        var oneMinusP = Engine.TensorClamp(Engine.ScalarMinusTensor(NumOps.One, p), eps, oneMinusEps);

        // -[y*log(p) + (1-y)*log(1-p)]
        var term1 = Engine.TensorMultiply(y, Engine.TensorLog(p));
        var term2 = Engine.TensorMultiply(Engine.ScalarMinusTensor(NumOps.One, y), Engine.TensorLog(oneMinusP));
        T sum = Engine.TensorSum(Engine.TensorAdd(term1, term2));

        return NumOps.Negate(NumOps.Divide(sum, NumOps.FromDouble(predicted.Length)));
    }

    /// <summary>
    /// Calculates both BCE loss and gradient on GPU in a single efficient pass.
    /// </summary>
    /// <param name="predicted">The predicted GPU tensor (probabilities between 0 and 1).</param>
    /// <param name="actual">The actual (target) GPU tensor.</param>
    /// <returns>A tuple containing the loss value and gradient tensor.</returns>
    public override (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        var engine = AiDotNetEngine.Current as DirectGpuTensorEngine;
        var backend = engine?.GetBackend();

        if (backend is null || GpuTensorHelper.NarrowsToSinglePrecision<T>())
        {
            // Fall back to the base, which keeps double in double precision (these kernels compute in float).
            return base.CalculateLossAndGradientGpu(predicted, actual);
        }

        int size = predicted.Length;

        // Compute loss on GPU
        float lossValue = backend.BinaryCrossEntropyLoss(predicted.Buffer, actual.Buffer, size);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(size);
        backend.BinaryCrossEntropyBackward(predicted.Buffer, actual.Buffer, gradientBuffer, size);

        // Create gradient tensor
        var gradientTensor = GpuTensorHelper.UploadToGpu<T>(backend, gradientBuffer, predicted._shape, GpuTensorRole.Gradient);

        return (NumOps.FromDouble(lossValue), gradientTensor);
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        // Only one-hot encode for multi-class (numClasses > 1).
        // For binary (predicted=[B,1], target=[B]), just reshape.
        if (target.Shape.Length < predicted.Shape.Length)
        {
            if (predicted.Shape[predicted.Shape.Length - 1] > 1)
            {
                target = EnsureTargetMatchesPredicted(predicted, target);
            }
            else if (target.Length == predicted.Length)
            {
                target = Engine.Reshape(target, predicted.Shape.ToArray());
            }
        }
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
            T val = CalculateLossDirectCpu(predicted.AsSpan(), target.AsSpan(), TapeLossEpsilon);
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // BCE = -mean(target * log(p) + (1 - target) * log(1 - p))
        var eps = NumOps.FromDouble(TapeLossEpsilon);
        var oneMinusEps = NumOps.FromDouble(1.0 - TapeLossEpsilon);
        var clamped = Engine.TensorClamp(predicted, eps, oneMinusEps);
        var logP = Engine.TensorLog(clamped);
        var oneMinusP = Engine.ScalarMinusTensor(NumOps.One, clamped);
        var logOneMinusP = Engine.TensorLog(oneMinusP);
        var oneMinusT = Engine.ScalarMinusTensor(NumOps.One, target);
        var term1 = Engine.TensorMultiply(target, logP);
        var term2 = Engine.TensorMultiply(oneMinusT, logOneMinusP);
        var sum = Engine.TensorAdd(term1, term2);
        var allAxes = Enumerable.Range(0, sum.Shape.Length).ToArray();
        var mean = Engine.ReduceMean(sum, allAxes, keepDims: false);
        return Engine.TensorNegate(mean);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T CalculateLossDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double eps)
    {
        int n = pSpan.Length;
        double oneMinusEps = 1.0 - eps;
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
                // 1 - p is clamped too, as the engine path does: 1 - (1 - eps) rounds below eps.
                double q = 1.0 - p;
                if (q < eps) q = eps;
                else if (q > oneMinusEps) q = oneMinusEps;
                double y = Unsafe.Add(ref yRef, i);
                if (!double.IsNaN(p))
                {
                    if (y == 0.0) { sum += Math.Log(q); continue; }
                    if (y == 1.0) { sum += Math.Log(p); continue; }
                }

                sum += y * Math.Log(p) + (1.0 - y) * Math.Log(q);
            }

            double res = -(sum / n);
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            // The engine path clamps with the bounds rounded to float: eps as a float and 1 - eps computed in float.
            float epsF = (float)eps;
            float hiF = 1f - epsF;
            double lo = epsF;
            double hi = hiF;
            for (int i = 0; i < n; i++)
            {
                float pf = Unsafe.Add(ref pRef, i);
                if (pf < epsF) pf = epsF;
                else if (pf > hiF) pf = hiF;
                float qf = 1f - pf;
                double p = pf;
                double q = qf < lo ? lo : (qf > hi ? hi : qf);
                double y = Unsafe.Add(ref yRef, i);
                if (!float.IsNaN(pf))
                {
                    if (y == 0.0) { sum += Math.Log(q); continue; }
                    if (y == 1.0) { sum += Math.Log(p); continue; }
                }

                sum += y * Math.Log(p) + (1.0 - y) * Math.Log(q);
            }

            float res = (float)(-(sum / n));
            return Unsafe.As<float, T>(ref res);
        }
    }
}
