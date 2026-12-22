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
/// Implements the Poisson loss function for count data modeling.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Poisson loss is designed for modeling count data where the target values
/// represent the number of occurrences of an event in a fixed interval.
///
/// Examples include:
/// - Number of customer arrivals per hour
/// - Number of network failures per day
/// - Number of disease cases per region
///
/// The loss is derived from the Poisson probability distribution, which is ideal for modeling
/// rare events where we know the average rate of occurrence.
///
/// The formula is: predicted - actual * log(predicted) + log(actual!)
///
/// Since log(actual!) is constant with respect to predictions, it can be omitted during optimization,
/// so the loss is often implemented as just: predicted - actual * log(predicted)
///
/// Poisson loss is appropriate when:
/// - Your target values are non-negative counts
/// - The variance of the data is approximately equal to the mean
/// - You're modeling the rate or frequency of events
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossTask(LossTask.TimeSeriesForecasting)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, ExpectedOutput = OutputType.Continuous)]
[ElementwiseMeanLoss]
public class PoissonLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Initializes a new instance of the PoissonLoss class.
    /// </summary>
    public PoissonLoss()
    {
    }

    /// <summary>
    /// Calculates the Poisson loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model (should be positive).</param>
    /// <param name="actual">The actual (target) values (typically counts or rates).</param>
    /// <returns>The average Poisson loss across all samples.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan(), NumericalStabilityHelper.SmallEpsilon, additiveEps: false);
        }

        // Poisson loss: predicted - actual * log(predicted)
        // (Omitting log(actual!) as it's constant wrt predictions)
        var p = predicted.AsTensor();
        var logP = SafeLogTensor(p, NumericalStabilityHelper.SmallEpsilon);
        T sum = Engine.TensorSum(Engine.TensorSubtract(p, Engine.TensorMultiply(actual.AsTensor(), logP)));

        return NumOps.Divide(sum, NumOps.FromDouble(predicted.Length));
    }

    /// <summary>
    /// Calculates both Poisson loss and gradient on GPU in a single efficient pass.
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
        float lossValue = backend.PoissonLoss(predicted.Buffer, actual.Buffer, size);

        // Allocate gradient buffer and compute gradient on GPU
        var gradientBuffer = backend.AllocateBuffer(size);
        backend.PoissonBackward(predicted.Buffer, actual.Buffer, gradientBuffer, size);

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
            T val = ComputeMeanDirectCpu(predicted.AsSpan(), target.AsSpan(), 1e-7, additiveEps: true);
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Poisson = mean(predicted - target * log(predicted))
        var safePred = Engine.TensorAddScalar(predicted, NumOps.FromDouble(1e-7));
        var logPred = Engine.TensorLog(safePred);
        var targetLogPred = Engine.TensorMultiply(target, logPred);
        var result = Engine.TensorSubtract(predicted, targetLogPred);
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

    private static T ComputeMeanDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double eps, bool additiveEps)
    {
        int n = pSpan.Length;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double pSafe = additiveEps ? p + eps : (p < eps ? eps : p);
                sum += p - Unsafe.Add(ref yRef, i) * Math.Log(pSafe);
            }

            double res = sum / n;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            float epsF = (float)eps;
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                float p = Unsafe.Add(ref pRef, i);
                double pSafe = additiveEps ? (double)(p + epsF) : (double)(p < epsF ? epsF : p);
                sum += p - Unsafe.Add(ref yRef, i) * Math.Log(pSafe);
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
