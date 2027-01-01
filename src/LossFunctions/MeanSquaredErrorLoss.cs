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
/// Implements the Mean Squared Error (MSE) loss function.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Mean Squared Error is one of the most common loss functions used in regression problems.
/// It measures the average squared difference between predicted and actual values.
/// 
/// The formula is: MSE = (1/n) * ?(predicted - actual)²
/// 
/// MSE has these key properties:
/// - It heavily penalizes large errors due to the squaring operation
/// - It treats all data points equally
/// - It's differentiable everywhere, making it suitable for gradient-based optimization
/// - It's always positive, with perfect predictions giving a value of zero
/// 
/// MSE is ideal for problems where:
/// - You're predicting continuous values (like prices, temperatures, etc.)
/// - Outliers should be given extra attention (due to the squaring)
/// - The prediction errors follow a normal distribution
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, IsSymmetric = true, ExpectedOutput = OutputType.Continuous)]
[ElementwiseMeanLoss]
public class MeanSquaredErrorLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Calculates the Mean Squared Error between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The mean squared error value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        return StatisticsHelper<T>.CalculateMeanSquaredError(predicted, actual);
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

        // MSE = mean((predicted - target)²)
        var diff = Engine.TensorSubtract(predicted, target);
        var squared = Engine.TensorMultiply(diff, diff);
        var allAxes = Enumerable.Range(0, squared.Shape.Length).ToArray();
        return Engine.ReduceMean(squared, allAxes, keepDims: false);
    }

    /// <summary>
    /// Calculates both MSE loss and gradient on GPU in a single efficient pass.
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
            // Fall back to the base, which keeps double in double precision (these kernels compute in float).
            return base.CalculateLossAndGradientGpu(predicted, actual);
        }

        int size = predicted.Length;

        // Compute loss on GPU
        float lossValue = backend.MseLoss(predicted.Buffer, actual.Buffer, size);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(size);
        backend.MseBackward(predicted.Buffer, actual.Buffer, gradientBuffer, size);

        // Create gradient tensor
        var gradientTensor = GpuTensorHelper.UploadToGpu<T>(backend, gradientBuffer, predicted._shape, GpuTensorRole.Gradient);

        return (NumOps.FromDouble(lossValue), gradientTensor);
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
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
            {
                int vecSize = System.Numerics.Vector<double>.Count;
                int limit = n - vecSize;
                var vSum = System.Numerics.Vector<double>.Zero;
                for (; i <= limit; i += vecSize)
                {
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref yRef, i)));
                    var vd = vp - vy;
                    vSum += vd * vd;
                }

                sum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
            }

            for (; i < n; i++)
            {
                double d = Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i);
                sum += d * d;
            }

            double res = sum / n;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int vecSize = System.Numerics.Vector<float>.Count;
                int limit = n - vecSize;
                var vSumLo = System.Numerics.Vector<double>.Zero;
                var vSumHi = System.Numerics.Vector<double>.Zero;
                for (; i <= limit; i += vecSize)
                {
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)));
                    System.Numerics.Vector.Widen(vp, out var vpLo, out var vpHi);
                    System.Numerics.Vector.Widen(vy, out var vyLo, out var vyHi);
                    var vdLo = vpLo - vyLo;
                    var vdHi = vpHi - vyHi;
                    vSumLo += vdLo * vdLo;
                    vSumHi += vdHi * vdHi;
                }

                sum = System.Numerics.Vector.Dot(vSumLo + vSumHi, System.Numerics.Vector<double>.One);
            }

            for (; i < n; i++)
            {
                double d = (double)Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i);
                sum += d * d;
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
