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
/// Implements the Mean Bias Error (MBE) loss function.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Mean Bias Error is a diagnostic metric that reveals systematic bias in predictions.
/// Unlike MSE or MAE which measure error magnitude, MBE tells you the *direction* of errors.
///
/// The formula is: MBE = (1/n) * Σ(actual - predicted)
///
/// Think of MBE like this:
/// - MBE = 0: Your model is unbiased (errors cancel out)
/// - MBE &gt; 0: Your model tends to under-predict (predictions are too low)
/// - MBE &lt; 0: Your model tends to over-predict (predictions are too high)
///
/// Example scenarios:
/// - Weather forecasting: MBE = +2°C means you're consistently predicting 2 degrees too cold
/// - Price predictions: MBE = -$5,000 means you're consistently overestimating by $5,000
/// - Medical diagnostics: MBE helps detect if a test systematically over/under-estimates values
///
/// Key properties:
/// - Can be positive, negative, or zero (unlike MSE/RMSE which are always non-negative)
/// - Errors of opposite signs cancel each other out
/// - Not sensitive to the magnitude of individual errors
/// - Useful for detecting systematic bias, not for measuring overall accuracy
/// - Often used alongside RMSE or MAE for a complete error analysis
///
/// MBE is ideal for:
/// - Diagnosing systematic prediction bias
/// - Calibrating models that consistently over/under-predict
/// - Quality control in measurement systems
/// - Understanding if your model needs adjustment in a specific direction
///
/// <b>Important:</b> MBE should not be used alone for model evaluation, as positive and negative
/// errors cancel out. A model with large errors in both directions could have MBE ≈ 0.
/// Always use MBE together with metrics like RMSE or MAE.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Regression)]
[LossTask(LossTask.Regression)]
[LossProperty(IsNonNegative = false, ZeroForIdentical = true, ZeroDerivativeForIdentical = false, HasStandardGradientSign = false, ExpectedOutput = OutputType.Continuous)]
[ElementwiseMeanLoss]
public class MeanBiasErrorLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// Calculates the Mean Bias Error between predicted and actual values.
    /// </summary>
    /// <param name="predicted">The predicted values from the model.</param>
    /// <param name="actual">The actual (target) values.</param>
    /// <returns>The mean bias error value. Positive values indicate under-prediction, negative values indicate over-prediction.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return ComputeMeanDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        // MBE = mean(actual - predicted)
        T sum = Engine.Sum(Engine.Subtract(actual, predicted));

        return NumOps.Divide(sum, NumOps.FromDouble(predicted.Length));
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

        // MBE = mean(actual - predicted), matching CalculateLoss above. This subtracted in the
        // opposite order, so the tape forward and the vector forward were the same loss with
        // opposite SIGNS: the value the model reported and the value it trained against
        // disagreed, and gradient descent on this loss ascended it. The mismatch was invisible
        // while gradients came from a hand-written derivative that happened to agree with
        // CalculateLoss rather than with the tape.
        var diff = Engine.TensorSubtract(target, predicted);
        var allAxes = Enumerable.Range(0, diff.Shape.Length).ToArray();
        return Engine.ReduceMean(diff, allAxes, keepDims: false);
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
                sum += Unsafe.Add(ref yRef, i) - Unsafe.Add(ref pRef, i);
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
                sum += (double)Unsafe.Add(ref yRef, i) - Unsafe.Add(ref pRef, i);
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
