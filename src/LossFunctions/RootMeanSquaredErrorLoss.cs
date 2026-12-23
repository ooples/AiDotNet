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
/// Implements the Root Mean Squared Error (RMSE) loss function.
/// </summary>
/// <typeparam name="T">The numeric type (float or double).</typeparam>
/// <remarks>
/// RMSE measures the square root of the average squared differences between predicted and actual values.
/// It is particularly useful for regression problems and gives more weight to larger errors.
///
/// Formula: RMSE = sqrt(mean((predicted - actual)^2))
///
/// The derivative with respect to predicted values is:
/// d(RMSE)/d(predicted) = (predicted - actual) / (n * RMSE)
/// where n is the number of samples and RMSE is the loss value.
///
/// This implementation leverages the existing StatisticsHelper.CalculateRootMeanSquaredError() method
/// for efficient and consistent calculation across the library.
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, ExpectedOutput = OutputType.Continuous)]
public class RootMeanSquaredErrorLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Calculates the Root Mean Squared Error loss between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values.</param>
    /// <param name="actual">The actual (ground truth) values.</param>
    /// <returns>The RMSE loss value.</returns>
    /// <exception cref="ArgumentException">Thrown when predicted and actual vectors have different lengths.</exception>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeRmseDirectCpu(predicted.AsSpan(), actual.AsSpan(), 0.0);
        }

        return StatisticsHelper<T>.CalculateRootMeanSquaredError(predicted, actual);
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
            T val = ComputeRmseDirectCpu(predicted.AsSpan(), target.AsSpan(), 1e-12);
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        var diff = Engine.TensorSubtract(predicted, target);
        var squared = Engine.TensorMultiply(diff, diff);
        var allAxes = Enumerable.Range(0, squared.Shape.Length).ToArray();
        var mse = Engine.ReduceMean(squared, allAxes, keepDims: false);

        // Offset before the square root. d(sqrt(x))/dx = 1/(2*sqrt(x)) is unbounded as x -> 0, so
        // a PERFECT prediction -- mse exactly 0 -- produced 0 * infinity = NaN and poisoned every
        // downstream parameter gradient. The offset is far below any meaningful loss, and it makes
        // the gradient at a perfect fit 0, which is the mathematically right answer there.
        return Engine.TensorSqrt(Engine.TensorAddScalar(mse, NumOps.FromDouble(1e-12)));
    }

    /// <inheritdoc />
    internal override double ToAveragedValue(double loss) => loss * loss;

    /// <inheritdoc />
    internal override double FromAveragedValue(double mean) => Math.Sqrt(mean);

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeRmseDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> ySpan, double eps)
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
                sum += d * d;
            }

            double res = Math.Sqrt(sum / n + eps);
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
            for (int i = 0; i < n; i++)
            {
                double d = (double)Unsafe.Add(ref pRef, i) - Unsafe.Add(ref yRef, i);
                sum += d * d;
            }

            float res = (float)Math.Sqrt(sum / n + eps);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
