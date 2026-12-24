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
/// Implements the Huber loss function, which combines properties of both MSE and MAE.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Huber loss combines the best properties of Mean Squared Error and Mean Absolute Error.
/// 
/// The formula is:
/// - For errors smaller than delta: 0.5 * error²
/// - For errors larger than delta: delta * (|error| - 0.5 * delta)
/// 
/// Where "error" is the difference between predicted and actual values.
/// 
/// Key properties:
/// - For small errors, it behaves like MSE (quadratic/squared behavior)
/// - For large errors, it behaves like MAE (linear behavior)
/// - Less sensitive to outliers than MSE, but still provides smooth gradients
/// - The delta parameter controls the transition point between quadratic and linear regions
/// 
/// Huber loss is ideal for regression problems where:
/// - You want to balance between MSE and MAE
/// - Your data might contain outliers
/// - You need stable gradients for learning
/// 
/// The delta parameter lets you control the definition of an "outlier" - errors larger than delta
/// are treated as outliers and handled using the more robust linear function.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, IsSymmetric = true, IsRobustToOutliers = true, ExpectedOutput = OutputType.Continuous)]
[ElementwiseMeanLoss]
public class HuberLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// The threshold parameter that determines the transition between quadratic and linear loss.
    /// </summary>
    private readonly T _delta;

    /// <summary>The error at which the loss turns from quadratic to linear.</summary>
    internal T Delta => _delta;

    /// <summary>
    /// Initializes a new instance of the HuberLoss class with the specified delta.
    /// </summary>
    /// <param name="delta">The threshold parameter that controls the transition point. Default is 1.0.</param>
    public HuberLoss(double delta = 1.0)
    {
        _delta = NumOps.FromDouble(delta);
    }

    /// <summary>
    /// Calculates the Huber loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The Huber loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan(), NumOps.ToDouble(_delta));
        }

        T half = NumOps.FromDouble(0.5);
        var diff = Engine.TensorAbs(Engine.TensorSubtract(predicted.AsTensor(), actual.AsTensor()));

        // |error| <= delta: 0.5 * error²
        var quadratic = Engine.TensorMultiplyScalar(Engine.TensorMultiply(diff, diff), half);

        // |error| > delta: delta * (|error| - 0.5 * delta)
        var linear = Engine.TensorSubtractScalar(
            Engine.TensorMultiplyScalar(diff, _delta),
            NumOps.Multiply(half, NumOps.Multiply(_delta, _delta)));

        T sum = Engine.TensorSum(Engine.TensorWhere(Engine.TensorGreaterThan(diff, _delta), linear, quadratic));

        return NumOps.Divide(sum, NumOps.FromDouble(predicted.Length));
    }

    /// <summary>
    /// Calculates both Huber loss and gradient on GPU in a single efficient pass.
    /// </summary>
    /// <param name="predicted">The predicted GPU tensor from the model.</param>
    /// <param name="actual">The actual (target) GPU tensor.</param>
    /// <returns>A tuple containing the loss value and gradient tensor.</returns>
    /// <remarks>
    /// Uses the SmoothL1 kernel which is equivalent to Huber loss with beta = delta.
    /// </remarks>
    public override (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        var engine = AiDotNetEngine.Current as DirectGpuTensorEngine;
        var backend = engine?.GetBackend();

        if (backend == null)
        {
            // Fall back to CPU if GPU backend not available
            return base.CalculateLossAndGradientGpu(predicted, actual);
        }

        int size = predicted.Length;
        float beta = (float)NumOps.ToDouble(_delta);

        // Compute loss on GPU using SmoothL1 (equivalent to Huber)
        float lossValue = backend.SmoothL1Loss(predicted.Buffer, actual.Buffer, size, beta);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(size);
        backend.SmoothL1Backward(predicted.Buffer, actual.Buffer, gradientBuffer, size, beta);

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
            T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan(), NumOps.ToDouble(_delta));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Huber: |d| <= delta ? 0.5*d² : delta*(|d| - 0.5*delta)
        var diff = Engine.TensorSubtract(predicted, target);
        var absDiff = Engine.TensorAbs(diff);
        var squared = Engine.TensorMultiply(diff, diff);
        var quadratic = Engine.TensorMultiplyScalar(squared, NumOps.FromDouble(0.5));
        double deltaVal = NumOps.ToDouble(_delta);
        var shifted = Engine.TensorSubtractScalar(absDiff, NumOps.FromDouble(deltaVal * 0.5));
        var linear = Engine.TensorMultiplyScalar(shifted, _delta);
        var mask = Engine.TensorLessThan(absDiff, _delta);
        var result = Engine.TensorWhere(mask, quadratic, linear);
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

    private static T ComputeMeanDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double delta)
    {
        int n = pSpan.Length;
        double halfDelta = 0.5 * delta;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double a = Math.Abs(Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i));
                sum += a <= delta ? 0.5 * a * a : delta * (a - halfDelta);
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
                double a = Math.Abs((double)Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i));
                sum += a <= delta ? 0.5 * a * a : delta * (a - halfDelta);
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
