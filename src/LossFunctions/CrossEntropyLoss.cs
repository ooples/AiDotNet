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
/// Implements the Cross Entropy loss function for multi-class classification problems.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Cross-Entropy loss measures how different two probability distributions are.
/// It's commonly used for classification problems where the model outputs probabilities.
/// 
/// The formula is: -?(actual_i * log(predicted_i))
/// 
/// Key properties:
/// - Lower values indicate that the predicted distribution is closer to the actual distribution
/// - It encourages the model to be confident about correct predictions
/// - It heavily penalizes confident but incorrect predictions
/// - It's particularly suited for training classifiers
/// 
/// This loss function is often used in conjunction with the softmax activation function
/// in the output layer for multi-class classification problems.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Classification)]
[LossTask(LossTask.MultiClass)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, RequiresProbabilityInputs = true, TestInputFormat = LossTestInputFormat.ProbabilityDistribution, ExpectedOutput = OutputType.Probabilities)]
public class CrossEntropyLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Initializes a new instance of the CrossEntropyLoss class.
    /// </summary>
    public CrossEntropyLoss()
    {
    }

    /// <summary>
    /// Calculates the Cross-Entropy loss between predicted and actual probability distributions.
    /// </summary>
    /// <param name="predicted">The predicted probability distribution.</param>
    /// <param name="actual">The actual (target) probability distribution.</param>
    /// <returns>The Cross-Entropy loss value.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan(), NumericalStabilityHelper.SmallEpsilon, additiveEps: false);
        }

        // Clamp predicted values into [eps, 1 - eps] to prevent log(0)
        // (NumericalStabilityHelper.ClampProbability); SafeLog's floor is then already satisfied.
        T eps = NumOps.FromDouble(NumericalStabilityHelper.SmallEpsilon);
        var p = Engine.TensorClamp(predicted.AsTensor(), eps, NumOps.Subtract(NumOps.One, eps));

        // -Σ(actual_i * log(predicted_i)) / n
        T sum = Engine.TensorSum(Engine.TensorMultiply(actual.AsTensor(), Engine.TensorLog(p)));

        return NumOps.Negate(NumOps.Divide(sum, NumOps.FromDouble(predicted.Length)));
    }

    /// <summary>
    /// Calculates both Cross-Entropy loss and gradient on GPU in a single efficient pass.
    /// </summary>
    /// <param name="predicted">The predicted GPU tensor (probability distribution).</param>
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

        // Determine batch size and number of classes from shape
        // Shape is typically [batchSize, numClasses] or [numClasses] for single sample
        int batchSize, numClasses;
        if (predicted.Shape.Length >= 2)
        {
            batchSize = predicted.Shape[0];
            numClasses = predicted.Shape[^1];
        }
        else
        {
            batchSize = 1;
            numClasses = predicted.Length;
        }

        // Compute loss on GPU
        float lossValue = backend.CrossEntropyLoss(predicted.Buffer, actual.Buffer, batchSize, numClasses);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(predicted.Length);
        backend.CrossEntropyBackward(predicted.Buffer, actual.Buffer, gradientBuffer, batchSize, numClasses);

        // Create gradient tensor
        var gradientTensor = GpuTensorHelper.UploadToGpu<T>(backend, gradientBuffer, predicted._shape, GpuTensorRole.Gradient);

        return (NumOps.FromDouble(lossValue), gradientTensor);
    }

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
            T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan(), 1e-7, additiveEps: true);
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // CE = -mean(target * log(predicted + eps))
        var safePred = Engine.TensorAddScalar(predicted, NumOps.FromDouble(1e-7));
        var logP = Engine.TensorLog(safePred);
        var product = Engine.TensorMultiply(target, logP);
        var allAxes = Enumerable.Range(0, product.Shape.Length).ToArray();
        var mean = Engine.ReduceMean(product, allAxes, keepDims: false);
        return Engine.TensorNegate(mean);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeMeanDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double eps, bool additiveEps)
    {
        int n = pSpan.Length;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            double oneMinusEps = 1.0 - eps;
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double pSafe = additiveEps
                    ? p + eps
                    : (p < eps ? eps : (p > oneMinusEps ? oneMinusEps : p));
                sum += Unsafe.Add(ref yRef, i) * Math.Log(pSafe);
            }

            double res = -(sum / n);
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            float epsF = (float)eps;
            float oneMinusEpsF = 1.0f - epsF;
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                float p = Unsafe.Add(ref pRef, i);
                double pSafe = additiveEps
                    ? (double)(p + epsF)
                    : (double)(p < epsF ? epsF : (p > oneMinusEpsF ? oneMinusEpsF : p));
                sum += Unsafe.Add(ref yRef, i) * Math.Log(pSafe);
            }

            float res = (float)(-(sum / n));
            return Unsafe.As<float, T>(ref res);
        }
    }
}
