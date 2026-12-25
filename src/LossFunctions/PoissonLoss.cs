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
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        // Poisson loss: predicted - actual * log(predicted + LogOffset)
        // (Omitting log(actual!) as it's constant wrt predictions)
        var p = predicted.AsTensor();
        var logP = LogRate(p);
        T sum = Engine.TensorSum(Engine.TensorSubtract(p, Engine.TensorMultiply(actual.AsTensor(), logP)));

        return NumOps.Divide(sum, NumOps.FromDouble(predicted.Length));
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

        // Poisson = mean(predicted - target * log(predicted + LogOffset))
        var logPred = LogRate(predicted);
        var targetLogPred = Engine.TensorMultiply(target, logPred);
        var result = Engine.TensorSubtract(predicted, targetLogPred);
        var allAxes = Enumerable.Range(0, result.Shape.Length).ToArray();
        return Engine.ReduceMean(result, allAxes, keepDims: false);
    }

    // The offset inside the logarithm, as in PyTorch's poisson_nll_loss (log_input: false), whose default is 1e-8.
    private const double LogOffset = 1e-8;

    // log(rate + LogOffset). A rate is never negative, but an unbounded network output can be: there the logarithm goes on
    // along its tangent at 0, so the loss stays finite and its gradient still pushes the output up to a valid rate.
    private Tensor<T> LogRate(Tensor<T> rate)
    {
        var log = Engine.TensorLog(Engine.TensorAddScalar(
            Engine.TensorClampMin(rate, NumOps.Zero), NumOps.FromDouble(LogOffset)));
        var belowZero = Engine.ReLU(Engine.TensorNegate(rate));
        return Engine.TensorSubtract(log, Engine.TensorMultiplyScalar(belowZero, NumOps.FromDouble(1.0 / LogOffset)));
    }

    private static double LogRate(double rate)
        => rate < 0 ? Math.Log(LogOffset) + rate / LogOffset : Math.Log(rate + LogOffset);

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
                double p = Unsafe.Add(ref pRef, i);
                sum += p - Unsafe.Add(ref yRef, i) * LogRate(p);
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
                float p = Unsafe.Add(ref pRef, i);
                sum += p - Unsafe.Add(ref yRef, i) * LogRate(p);
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
