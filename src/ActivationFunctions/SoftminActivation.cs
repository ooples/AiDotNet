using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ActivationFunctions;

/// <summary>
/// Implements the Softmin activation function, which is the opposite of Softmax and highlights the smallest values in a vector.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Softmin function takes a vector of real numbers and transforms it into a probability distribution
/// that emphasizes smaller values. It's defined as: softmin(x_i) = exp(-x_i) / sum(exp(-x_j)) for all j in the vector.
/// </para>
/// <para>
/// <b>For Beginners:</b> While Softmax emphasizes the largest values in a vector, Softmin does the opposite - it gives
/// more weight to smaller values. Think of it as a "smooth minimum" function. For example, if you have scores
/// [5, 2, 8], Softmax would highlight 8 (the maximum), but Softmin would highlight 2 (the minimum).
/// 
/// Softmin is less commonly used than Softmax but can be useful in scenarios where you want to identify or
/// emphasize the smallest values in a set, such as finding the closest points in certain distance-based algorithms
/// or when you want to assign higher probabilities to smaller values.
/// 
/// Like Softmax, Softmin outputs values between 0 and 1 that sum to 1, creating a probability distribution.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.Normalization)]
[ActivationTask(ActivationTask.NormalizationOutput)]
[ActivationProperty(IsMonotonic = false, ZeroPreserving = false, IsBounded = true, IsVectorActivation = true, Cost = ComputeCost.High)]
public class SoftminActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    /// <returns>Always returns false as Softmin only operates on vectors, not individual values.</returns>
    /// <remarks>
    /// <para>
    /// Softmin is inherently a vector operation because it normalizes values relative to each other.
    /// It cannot be applied to a single scalar value in isolation.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Like Softmax, Softmin needs to see all numbers at once to calculate its output.
    /// This is because each output value depends on all input values. This method returns false to indicate
    /// that you should only use Softmin with vectors (arrays of numbers), not individual values.
    /// </para>
    /// </remarks>
    protected override bool SupportsScalarOperations() => false;

    /// <summary>
    /// Applies the Softmin activation function to a vector of input values.
    /// </summary>
    /// <param name="input">The vector of input values.</param>
    /// <returns>A vector of probabilities that sum to 1, with higher probabilities for smaller input values.</returns>
    /// <remarks>
    /// <para>
    /// The implementation first negates each input value (turning x into -x), then computes the exponential of each,
    /// and finally divides each by the sum of all exponentials to ensure the output values sum to 1.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method transforms a list of numbers into probabilities by:
    /// 1. Flipping the sign of each number (making positive numbers negative and vice versa)
    /// 2. Calculating e^x for each of these negated numbers
    /// 3. Adding up all these e^x values to get a total
    /// 4. Dividing each e^x by this total
    /// 
    /// The result is a list of numbers between 0 and 1 that add up to exactly 1 (or 100%).
    /// The smallest original input value will produce the largest probability in the output.
    /// </para>
    /// </remarks>
    public override Vector<T> Activate(Vector<T> input)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            var result = new Vector<T>(input.Length);
            WriteSoftminDirectCpu(input.AsSpan(), result.AsWritableSpan(), rows: 1, cols: input.Length);
            return result;
        }

        // softmin(x) = softmax(-x); shifting by min(x) keeps every exponent <= 0 so very negative
        // inputs cannot overflow to inf/inf = NaN (matches the tensor path).
        return StableSoftmin(input);
    }

    /// <summary>
    /// Applies Softmin to a tensor via engine primitives so the gradient tape records
    /// every step. Softmin(x) is mathematically equivalent to Softmax(-x), so this
    /// decomposes as <c>Engine.Softmax(Engine.TensorNegate(input))</c>.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (CanUseDirectCpu()
            && input.Length > 0
            && input._shape.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            int cols = input._shape[input._shape.Length - 1];
            if (cols > 0)
            {
                int rows = input.Length / cols;
                var output = TensorAllocator.Rent<T>(input._shape);
                WriteSoftminDirectCpu(input.AsSpan(), output.AsWritableSpan(), rows, cols);
                return output;
            }
        }

        return Engine.Softmax(Engine.TensorNegate(input), axis: -1);
    }

    /// <summary>
    /// Calculates the Jacobian matrix of the Softmin function for a vector input.
    /// </summary>
    /// <param name="input">The vector of input values.</param>
    /// <returns>A matrix representing the partial derivatives of each output with respect to each input.</returns>
    /// <remarks>
    /// <para>
    /// The Jacobian matrix for Softmin has a structure similar to Softmax:
    /// - For diagonal elements (i=j): J[i,i] = softmin(x_i) * (1 - softmin(x_i))
    /// - For off-diagonal elements (i?j): J[i,j] = -softmin(x_i) * softmin(x_j)
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The derivative of Softmin shows how the output probabilities change when you slightly
    /// change each input value. This creates a grid (matrix) where each cell shows how changing one input
    /// affects one output.
    /// 
    /// This is important during neural network training to determine how to adjust the network's weights.
    /// Don't worry about understanding the mathematical details - the library handles these calculations
    /// automatically when training your model.
    /// 
    /// The key difference from Softmax's derivative is that Softmin's derivative reflects how changes
    /// affect the emphasis on smaller values rather than larger ones.
    /// </para>
    /// </remarks>
    public override Matrix<T> Derivative(Vector<T> input)
    {
        if (input.Length == 0)
        {
            return new Matrix<T>(0, 0);
        }

        // softmin(x) = softmax(-x), so J = -(diag(s) - s s^T): J[i, i] = -(s[i] * (1 - s[i])); J[i, j] = s[i] * s[j]
        if (UseScalarJacobian(input.Length))
        {
            return ScalarSoftmaxJacobian(Activate(input), NumOps.Negate(NumOps.One));
        }

        var engine = Engine;
        var softmin = Tensor<T>.FromVector(Activate(input));
        var oneMinus = engine.TensorAddScalar(engine.TensorNegate(softmin), NumOps.One);
        return OuterWithDiagonal(softmin, softmin, engine.TensorNegate(engine.TensorMultiply(softmin, oneMinus)));
    }

    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(SoftminActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static void WriteSoftminDirectCpu(ReadOnlySpan<T> inSpan, Span<T> outSpan, int rows, int cols)
    {
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            for (int r = 0; r < rows; r++)
            {
                int off = r * cols;
                double minVal = Unsafe.Add(ref inRef, off);
                for (int c = 1; c < cols; c++)
                {
                    double v = Unsafe.Add(ref inRef, off + c);
                    if (v < minVal) minVal = v;
                }

                double sum = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    double e = Math.Exp(minVal - Unsafe.Add(ref inRef, off + c));
                    Unsafe.Add(ref outRef, off + c) = e;
                    sum += e;
                }

                double invSum = 1.0 / sum;
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref outRef, off + c) *= invSum;
                }
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int r = 0; r < rows; r++)
            {
                int off = r * cols;
                double minVal = Unsafe.Add(ref inRef, off);
                for (int c = 1; c < cols; c++)
                {
                    double v = Unsafe.Add(ref inRef, off + c);
                    if (v < minVal) minVal = v;
                }

                double sum = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    double e = Math.Exp(minVal - Unsafe.Add(ref inRef, off + c));
                    Unsafe.Add(ref outRef, off + c) = (float)e;
                    sum += e;
                }

                double invSum = 1.0 / sum;
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref outRef, off + c) = (float)(Unsafe.Add(ref outRef, off + c) * invSum);
                }
            }
        }
    }

}
