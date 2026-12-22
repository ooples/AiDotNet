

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
/// Implements the Log-Cosh loss function, a smooth approximation of Mean Absolute Error.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Log-Cosh loss is a smooth approximation of the Mean Absolute Error.
/// It calculates the logarithm of the hyperbolic cosine of the difference between predictions and actual values.
/// 
/// This loss function has several desirable properties:
/// - It's smooth everywhere (unlike Huber loss which has a point where its derivative is not continuous)
/// - It's less affected by outliers than Mean Squared Error
/// - It behaves like Mean Squared Error for small errors and Mean Absolute Error for large errors
/// - Its derivatives are well-defined and bounded, which helps prevent gradient explosions during training
/// 
/// Log-Cosh loss is particularly useful for regression problems where:
/// - You want the smoothness of MSE but with better robustness to outliers
/// - You need stable gradients for model training
/// - You want a compromise between MSE and MAE
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, IsSymmetric = true, IsRobustToOutliers = true, ExpectedOutput = OutputType.Continuous)]
[ElementwiseMeanLoss]
public class LogCoshLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Calculates the Log-Cosh loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The Log-Cosh loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        T log2 = NumOps.FromDouble(Math.Log(2));
        var diff = Engine.TensorSubtract(predicted.AsTensor(), actual.AsTensor());

        // Numerically stable computation of log(cosh(x))
        // For large |x|, exp(x) or exp(-x) overflows, so we use the identity:
        // log(cosh(x)) = |x| + log(1 + exp(-2*|x|)) - log(2)
        // This is always stable because exp(-2*|x|) <= 1 for any x.
        var absDiff = Engine.TensorAbs(diff);
        var expNeg2Abs = Engine.TensorExp(Engine.TensorNegate(Engine.TensorMultiplyScalar(absDiff, NumOps.FromDouble(2))));
        var logOnePlusExp = SafeLogTensor(
            Engine.TensorAddScalar(expNeg2Abs, NumOps.One), NumericalStabilityHelper.SmallEpsilon);

        // log(cosh(x)) = |x| + log(1 + exp(-2*|x|)) - log(2)
        var logCosh = Engine.TensorSubtractScalar(Engine.TensorAdd(absDiff, logOnePlusExp), log2);
        T sum = Engine.TensorSum(logCosh);

        return NumOps.Divide(sum, NumOps.FromDouble(predicted.Length));
    }

    /// <summary>
    /// Calculates both Log-Cosh loss and gradient on GPU in a single efficient pass.
    /// </summary>
    /// <param name="predicted">The predicted GPU tensor from the model.</param>
    /// <param name="actual">The actual (target) GPU tensor.</param>
    /// <returns>A tuple containing the loss value and gradient tensor.</returns>
    public override (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        var engine = AiDotNetEngine.Current as DirectGpuTensorEngine;
        var backend = engine?.GetBackend();

        if (backend is null || GpuTensorHelper.NarrowsToSinglePrecision<T>())
        {
            return base.CalculateLossAndGradientGpu(predicted, actual);
        }

        int size = predicted.Length;

        // Compute loss on GPU
        float lossValue = backend.LogCoshLoss(predicted.Buffer, actual.Buffer, size);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(size);
        backend.LogCoshBackward(predicted.Buffer, actual.Buffer, gradientBuffer, size);

        // Create gradient tensor
        var gradientTensor = GpuTensorHelper.UploadToGpu<T>(backend, gradientBuffer, predicted._shape, GpuTensorRole.Gradient);

        return (NumOps.FromDouble(lossValue), gradientTensor);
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
            T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan());
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // log(cosh(x)) = |x| + log(1 + exp(-2|x|)) - log(2) (numerically stable)
        var diff = Engine.TensorSubtract(predicted, target);
        var absDiff = Engine.TensorAbs(diff);
        var negTwoAbs = Engine.TensorMultiplyScalar(absDiff, NumOps.FromDouble(-2.0));
        var expPart = Engine.TensorExp(negTwoAbs);
        var onePlusExp = Engine.TensorAddScalar(expPart, NumOps.One);
        var logPart = Engine.TensorLog(onePlusExp);
        var combined = Engine.TensorAdd(absDiff, logPart);
        var result = Engine.TensorSubtractScalar(combined, NumOps.FromDouble(Math.Log(2.0)));
        var allAxes = Enumerable.Range(0, result.Shape.Length).ToArray();
        return Engine.ReduceMean(result, allAxes, keepDims: false);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeMeanDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan)
    {
        int n = pSpan.Length;
        double log2 = Math.Log(2.0);
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double a = Math.Abs(Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i));
                sum += a + Math.Log(1.0 + Math.Exp(-2.0 * a));
            }

            double res = (sum / n) - log2;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double a = Math.Abs((double)Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i));
                sum += a + Math.Log(1.0 + Math.Exp(-2.0 * a));
            }

            float res = (float)((sum / n) - log2);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
