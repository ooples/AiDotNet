

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.ActivationFunctions;

/// <summary>
/// Implements the LogSoftmax activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The LogSoftmax function combines two operations:
///
/// 1. First, it applies the "softmax" function, which converts a vector of numbers into probabilities
///    (values between 0 and 1 that sum to 1).
/// 2. Then, it takes the natural logarithm of these probabilities.
///
/// This function is commonly used in the final layer of neural networks for classification problems,
/// especially when combined with Negative Log-Likelihood loss. It helps with:
///
/// - Numerical stability (preventing extremely small or large numbers)
/// - Making the math work better during training
/// - Producing outputs that work well for calculating classification probabilities
///
/// Unlike most activation functions, LogSoftmax operates on vectors (collections of numbers) rather than
/// individual values, because it needs to consider all outputs together to calculate probabilities.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.Normalization)]
[ActivationTask(ActivationTask.OutputLayer)]
[ActivationTask(ActivationTask.NormalizationOutput)]
[ActivationProperty(IsMonotonic = false, ZeroPreserving = false, IsBounded = false, IsVectorActivation = true, Cost = ComputeCost.High)]
public class LogSoftmaxActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// Determines if the activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>False, as LogSoftmax requires a vector of values to operate.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This returns false because LogSoftmax needs to look at all values together
    /// to calculate probabilities. It can't process just one number at a time.
    /// </para>
    /// </remarks>
    protected override bool SupportsScalarOperations() => false;

    /// <summary>
    /// Applies the LogSoftmax activation function to a vector of values.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <returns>A vector with LogSoftmax applied.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes a collection of numbers and transforms them using the LogSoftmax function.
    ///
    /// The implementation uses TensorPrimitivesHelper for SIMD-optimized operations and a numerically stable approach:
    /// 1. First, it finds the maximum value in the input (to prevent overflow) - SIMD optimized!
    /// 2. It subtracts this maximum from all values before applying exponential functions - SIMD optimized!
    /// 3. It calculates the sum of these adjusted exponential values - SIMD optimized!
    /// 4. Finally, it computes log(sum) + max and subtracts this from each input - SIMD optimized!
    ///
    /// This approach helps avoid extremely large or small numbers that could cause calculation errors.
    /// </para>
    /// </remarks>
    public override Vector<T> Activate(Vector<T> input)
    {
        if (input.Length == 0)
        {
            return new Vector<T>(0);
        }

        if (GetType() == typeof(LogSoftmaxActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return ComputeLogSoftmaxVectorDirectCpu(input);
        }

        // Use SIMD-optimized Max (8-12Ã— speedup for float)
        T maxInput = TensorPrimitivesHelper<T>.Max(input);

        // Subtract max from all elements (for numerical stability)
        var maxVector = new Vector<T>(Enumerable.Repeat(maxInput, input.Length).ToArray());
        var shifted = TensorPrimitivesHelper<T>.Subtract(input, maxVector);

        // Apply Exp using SIMD (3-6Ã— speedup for float)
        var shiftedExp = TensorPrimitivesHelper<T>.Exp(shifted);

        // Use SIMD-optimized Sum (8-12Ã— speedup for float)
        T sumExp = TensorPrimitivesHelper<T>.Sum(shiftedExp);
        T logSumExp = NumOps.Add(NumericalStabilityHelper.SafeLog(sumExp), maxInput);

        // Subtract logSumExp from each element using SIMD
        var logSumExpVector = new Vector<T>(Enumerable.Repeat(logSumExp, input.Length).ToArray());
        return TensorPrimitivesHelper<T>.Subtract(input, logSumExpVector);
    }

    /// <summary>
    /// Applies LogSoftmax to a tensor via <c>Engine.TensorLogSoftmax</c> so the gradient
    /// tape records the op. The vector-level SIMD implementation is fine for inference
    /// but bypasses the tape entirely.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input) =>
        Engine.TensorLogSoftmax(input, axis: -1);

    /// <summary>
    /// Calculates the derivative (Jacobian matrix) of the LogSoftmax function for a vector input.
    /// </summary>
    /// <param name="input">The input vector at which to calculate the derivative.</param>
    /// <returns>A Jacobian matrix representing the derivative of LogSoftmax.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative of LogSoftmax is more complex than most activation functions
    /// because each output depends on all inputs.
    /// 
    /// This method calculates a special matrix called a "Jacobian matrix" that shows how each 
    /// output changes when each input changes slightly. For LogSoftmax:
    /// 
    /// - Diagonal elements (where i=j): 1 - softmax(i)
    /// - Off-diagonal elements: -softmax(j)
    /// 
    /// This matrix is essential for backpropagation during neural network training, as it helps
    /// determine how to adjust the weights to improve the network's performance.
    /// </para>
    /// </remarks>
    public override Matrix<T> Derivative(Vector<T> input)
    {
        if (input.Length == 0)
        {
            return new Matrix<T>(0, 0);
        }

        // Max-shifted softmax: the unshifted exp(x) / sum(exp(x)) overflows to NaN for logits above ~709.
        Vector<T> softmax = StableSoftmax(input);

        // J[i, i] = 1 - s[i]; J[i, j] = -s[j], so every off-diagonal row is the negated softmax
        var engine = Engine;
        if (UseScalarJacobian(input.Length))
        {
            return ScalarLogSoftmaxJacobian(softmax, NumOps.One);
        }

        var negated = engine.TensorNegate(Tensor<T>.FromVector(softmax));
        // Every row is -softmax: ones (x) -softmax, with 1 - softmax on the diagonal
        return OuterWithDiagonal(engine.TensorOnesLike(negated), negated, engine.TensorAddScalar(negated, NumOps.One));
    }

    private static Vector<T> ComputeLogSoftmaxVectorDirectCpu(Vector<T> input)
    {
        int n = input.Length;
        var result = new Vector<T>(n);
        var inSpan = input.AsSpan();
        var outSpan = result.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            double maxVal = inRef;
            for (int i = 1; i < n; i++)
            {
                double v = Unsafe.Add(ref inRef, i);
                if (v > maxVal) maxVal = v;
            }

            double sumExp = 0.0;
            for (int i = 0; i < n; i++)
            {
                sumExp += Math.Exp(Unsafe.Add(ref inRef, i) - maxVal);
            }

            double safeSum = sumExp < NumericalStabilityHelper.SmallEpsilon ? NumericalStabilityHelper.SmallEpsilon : sumExp;
            double logSumExp = Math.Log(safeSum) + maxVal;
            for (int i = 0; i < n; i++)
            {
                Unsafe.Add(ref outRef, i) = Unsafe.Add(ref inRef, i) - logSumExp;
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            double maxVal = inRef;
            for (int i = 1; i < n; i++)
            {
                double v = Unsafe.Add(ref inRef, i);
                if (v > maxVal) maxVal = v;
            }

            double sumExp = 0.0;
            for (int i = 0; i < n; i++)
            {
                sumExp += Math.Exp(Unsafe.Add(ref inRef, i) - maxVal);
            }

            double safeSum = sumExp < NumericalStabilityHelper.SmallEpsilon ? NumericalStabilityHelper.SmallEpsilon : sumExp;
            double logSumExp = Math.Log(safeSum) + maxVal;
            for (int i = 0; i < n; i++)
            {
                Unsafe.Add(ref outRef, i) = (float)(Unsafe.Add(ref inRef, i) - logSumExp);
            }
        }

        return result;
    }

}
