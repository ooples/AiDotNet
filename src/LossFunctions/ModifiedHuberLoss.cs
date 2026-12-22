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
/// Implements the Modified Huber Loss function, a smoother version of the hinge loss.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Modified Huber Loss is a smoother version of the hinge loss that's less sensitive to outliers.
/// It combines quadratic behavior near zero with linear behavior for large negative values.
/// 
/// The formula is:
/// - For z = -1: max(0, 1 - z)²
/// - For z &lt; -1: -4 * z
/// 
/// Where z = y * f(x), with y being the true label and f(x) the prediction.
/// 
/// Key properties:
/// - It's smoother than hinge loss, making optimization easier
/// - It's more robust to outliers than squared hinge loss
/// - It combines the benefits of both quadratic and linear losses
/// - It has a continuous first derivative
/// 
/// Modified Huber Loss is particularly useful for:
/// - Binary classification problems
/// - Datasets with noisy labels
/// - Problems where you want to balance between being sensitive to errors but not overly influenced by extreme mistakes
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.BinaryClassification)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, IsRobustToOutliers = true, TestInputFormat = LossTestInputFormat.SignedLabels, ExpectedOutput = OutputType.Logits)]
public class ModifiedHuberLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Calculates the Modified Huber Loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values vector.</param>
    /// <param name="actual">The actual (ground truth) values vector, typically -1 or 1.</param>
    /// <returns>The modified huber loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        // z = y * f(x)
        var z = Engine.TensorMultiply(actual.AsTensor(), predicted.AsTensor());

        // For z >= -1: max(0, 1 - z)²
        var hingeLoss = Engine.TensorMax(Engine.ScalarMinusTensor(NumOps.One, z), NumOps.Zero);
        var squaredHinge = Engine.TensorMultiply(hingeLoss, hingeLoss);

        // For z < -1: -4 * z
        var linear = Engine.TensorMultiplyScalar(z, NumOps.FromDouble(-4));

        T loss = Engine.TensorSum(Engine.TensorWhere(Engine.TensorLessThan(z, NumOps.FromDouble(-1)), linear, squaredHinge));

        return NumOps.Divide(loss, NumOps.FromDouble(predicted.Length));
    }

    /// <summary>
    /// Calculates both Modified Huber loss and gradient on GPU in a single efficient pass.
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
        float lossValue = backend.ModifiedHuberLoss(predicted.Buffer, actual.Buffer, size);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(size);
        backend.ModifiedHuberBackward(predicted.Buffer, actual.Buffer, gradientBuffer, size);

        // Create gradient tensor
        var gradientTensor = GpuTensorHelper.UploadToGpu<T>(backend, gradientBuffer, predicted._shape, GpuTensorRole.Gradient);

        return (NumOps.FromDouble(lossValue), gradientTensor);
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        bool isSingletonTrailing = target._shape.Length == predicted._shape.Length - 1
            && predicted._shape.Length > 0
            && predicted._shape[predicted._shape.Length - 1] == 1;

        if (CanUseDirectCpu()
            && predicted.Length > 0
            && predicted.Length == target.Length
            && predicted is not SparseTensor<T>
            && target is not SparseTensor<T>
            && predicted.IsContiguous
            && target.IsContiguous
            && !predicted.HasPendingGpuData
            && !target.HasPendingGpuData
            && (isSingletonTrailing || predicted._shape.AsSpan().SequenceEqual(target._shape.AsSpan())))
        {
            T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan());
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Modified Huber targets are signed labels (-1/+1), not class indices.
        // Do NOT one-hot encode — just align singleton dimensions if needed.
        if (target.Shape.Length == predicted.Shape.Length - 1
            && predicted.Shape[predicted.Shape.Length - 1] == 1
            && target.Length == predicted.Length)
        {
            target = Engine.Reshape(target, predicted.Shape.ToArray());
        }
        // Modified Huber: max(0, 1-y*f)² if y*f >= -1, else -4*y*f
        var product = Engine.TensorMultiply(target, predicted);
        var margin = Engine.ScalarMinusTensor(NumOps.One, product);
        var hinged = Engine.ReLU(margin);
        var squaredHinge = Engine.TensorMultiply(hinged, hinged);
        var linearPart = Engine.TensorMultiplyScalar(product, NumOps.FromDouble(-4.0));
        // Use TensorClamp-based selection: y*f >= -1 means product + 1 >= 0
        var shifted = Engine.TensorAddScalar(product, NumOps.One);
        var mask = Engine.TensorGreaterThan(shifted, NumOps.Zero);
        var result = Engine.TensorWhere(mask, squaredHinge, linearPart);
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
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double z = Unsafe.Add(ref yRef, i) * Unsafe.Add(ref pRef, i);
                if (z < -1.0)
                {
                    sum += -4.0 * z;
                }
                else
                {
                    double h = 1.0 - z;
                    if (h > 0.0)
                    {
                        sum += h * h;
                    }
                }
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
                double z = (double)Unsafe.Add(ref yRef, i) * Unsafe.Add(ref pRef, i);
                if (z < -1.0)
                {
                    sum += -4.0 * z;
                }
                else
                {
                    double h = 1.0 - z;
                    if (h > 0.0)
                    {
                        sum += h * h;
                    }
                }
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
