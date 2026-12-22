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
/// Implements the Charbonnier loss function, a smooth approximation of L1 loss.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Charbonnier loss is a differentiable approximation of the absolute error (L1 loss).
///
/// The formula is: L(x, y) = sqrt((x - y)² + ε²)
///
/// Where:
/// - x is the predicted value
/// - y is the actual value
/// - ε (epsilon) is a small constant (typically 1e-6 or 1e-9)
///
/// Key properties:
/// - Like L1 loss, it's robust to outliers
/// - Unlike L1 loss, it's differentiable everywhere (smooth at zero)
/// - Provides more stable gradients for training deep neural networks
/// - Widely used in video super-resolution and image restoration
///
/// Charbonnier loss is preferred over L1 loss in deep learning because:
/// - L1 loss has an undefined derivative at zero
/// - Charbonnier loss provides smooth gradients that help with optimization
/// - The epsilon parameter controls the "sharpness" of the approximation
/// </para>
/// <para>
/// <b>Reference:</b> Charbonnier et al., "Two deterministic half-quadratic regularization algorithms
/// for computed imaging", ICIP 1994.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossCategory(LossCategory.Reconstruction)]
[LossTask(LossTask.SuperResolution)]
[LossTask(LossTask.Denoising)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, IsRobustToOutliers = true, ExpectedOutput = OutputType.Continuous)]
[ElementwiseMeanLoss]
public class CharbonnierLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Small constant to ensure differentiability at zero.
    /// </summary>
    private readonly T _epsilon;

    /// <summary>
    /// The squared epsilon value, precomputed for efficiency.
    /// </summary>
    private readonly T _epsilonSquared;

    /// <summary>
    /// Initializes a new instance of the CharbonnierLoss class.
    /// </summary>
    /// <param name="epsilon">The smoothing parameter. Default is 1e-6.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The epsilon parameter controls how closely Charbonnier loss
    /// approximates L1 loss:
    /// - Smaller epsilon: Closer to L1 loss but less smooth
    /// - Larger epsilon: Smoother gradients but less like L1 loss
    ///
    /// The default value of 1e-6 works well for most applications.
    /// </para>
    /// </remarks>
    public CharbonnierLoss(double epsilon = 1e-6)
    {
        _epsilon = NumOps.FromDouble(epsilon);
        _epsilonSquared = NumOps.FromDouble(epsilon * epsilon);
    }

    /// <summary>
    /// Calculates the Charbonnier loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The Charbonnier loss value.</returns>
    /// <remarks>
    /// <para>
    /// The loss is computed as the mean of sqrt((predicted - actual)² + ε²)
    /// across all elements.
    /// </para>
    /// </remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan(), NumOps.ToDouble(_epsilonSquared));
        }

        var diff = Engine.TensorSubtract(predicted.AsTensor(), actual.AsTensor());
        var diffSquared = Engine.TensorMultiply(diff, diff);
        // sqrt(diff² + ε²)
        var charbonnier = Engine.TensorSqrt(Engine.TensorAddScalar(diffSquared, _epsilonSquared));
        T sum = Engine.TensorSum(charbonnier);

        return NumOps.Divide(sum, NumOps.FromDouble(predicted.Length));
    }

    /// <summary>
    /// Calculates both Charbonnier loss and gradient on GPU in a single efficient pass.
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
        float epsilon = Convert.ToSingle(NumOps.ToDouble(_epsilon));

        // Compute loss on GPU
        float lossValue = backend.CharbonnierLoss(predicted.Buffer, actual.Buffer, size, epsilon);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(size);
        backend.CharbonnierBackward(predicted.Buffer, actual.Buffer, gradientBuffer, size, epsilon);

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
            T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan(), NumOps.ToDouble(_epsilonSquared));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Charbonnier = mean(sqrt((pred - target)² + ε²))
        var diff = Engine.TensorSubtract(predicted, target);
        var squared = Engine.TensorMultiply(diff, diff);
        var epsSq = new Tensor<T>(squared._shape);
        epsSq.Fill(_epsilonSquared);
        var sum = Engine.TensorAdd(squared, epsSq);
        var result = Engine.TensorSqrt(sum);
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

    private static T ComputeMeanDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double epsSq)
    {
        int n = pSpan.Length;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double d = Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i);
                sum += Math.Sqrt(d * d + epsSq);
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
                double d = (double)Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i);
                sum += Math.Sqrt(d * d + epsSq);
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
