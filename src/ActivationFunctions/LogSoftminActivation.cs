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
/// Implements the LogSoftmin activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The LogSoftmin function is similar to LogSoftmax, but focuses on the smallest values 
/// instead of the largest values in a vector.
/// 
/// It works in two steps:
/// 1. First, it applies the "softmin" function, which gives more weight to smaller numbers in the input
///    (the opposite of softmax, which emphasizes larger numbers).
/// 2. Then, it takes the natural logarithm of these values.
/// 
/// While LogSoftmax is used to highlight the largest values (useful for finding the most likely class in 
/// classification), LogSoftmin can be useful when you want to focus on the smallest values in your data.
/// 
/// Like LogSoftmax, this function operates on vectors (collections of numbers) rather than individual values,
/// because it needs to consider all values together to determine their relative importance.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.Normalization)]
[ActivationTask(ActivationTask.NormalizationOutput)]
[ActivationProperty(IsMonotonic = false, ZeroPreserving = false, IsBounded = false, IsVectorActivation = true, Cost = ComputeCost.High)]
public class LogSoftminActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// Determines if the activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>False, as LogSoftmin requires a vector of values to operate.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This returns false because LogSoftmin needs to compare all values in a collection
    /// to determine which ones are smallest. It can't process just one number at a time.
    /// </para>
    /// </remarks>
    protected override bool SupportsScalarOperations() => false;

    /// <summary>
    /// Applies the LogSoftmin activation function to a vector of values.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <returns>A vector with LogSoftmin applied.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes a collection of numbers and transforms them using the LogSoftmin function.
    /// 
    /// The implementation uses a numerically stable approach:
    /// 1. First, it finds the minimum value in the input
    /// 2. It calculates exp(min - x) for each value x, which gives higher results for smaller input values
    /// 3. It sums these exponential values
    /// 4. Finally, it computes log(sum) - min and subtracts this from the negative of each input
    /// 
    /// This approach helps avoid extremely large or small numbers that could cause calculation errors,
    /// while emphasizing the smallest values in the input vector.
    /// </para>
    /// </remarks>
    public override Vector<T> Activate(Vector<T> input)
    {
        if (input.Length == 0)
        {
            return new Vector<T>(0);
        }

        if (CanUseDirectCpu())
        {
            var result = new Vector<T>(input.Length);
            WriteLogSoftminDirectCpu(input.AsSpan(), result.AsWritableSpan(), rows: 1, cols: input.Length);
            return result;
        }

        T minInput = input.Min();
        Vector<T> shiftedExp = input.Transform(x => NumOps.Exp(NumOps.Subtract(minInput, x)));
        T sumExp = shiftedExp.Sum();
        T logSumExp = NumOps.Add(NumericalStabilityHelper.SafeLog(sumExp), NumOps.Negate(minInput));

        return input.Transform(x => NumOps.Subtract(NumOps.Negate(x), logSumExp));
    }

    /// <summary>
    /// Applies LogSoftmin to a tensor via engine primitives so the gradient tape records
    /// every step. LogSoftmin(x) = LogSoftmax(-x), which is a single negate followed by
    /// Engine.TensorLogSoftmax.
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
                WriteLogSoftminDirectCpu(input.AsSpan(), output.AsWritableSpan(), rows, cols);
                return output;
            }
        }

        return Engine.TensorLogSoftmax(Engine.TensorNegate(input), axis: -1);
    }

    /// <summary>
    /// Calculates the derivative (Jacobian matrix) of the LogSoftmin function for a vector input.
    /// </summary>
    /// <param name="input">The input vector at which to calculate the derivative.</param>
    /// <returns>A Jacobian matrix representing the derivative of LogSoftmin.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative helps us understand how the output changes when we slightly change the input.
    /// For LogSoftmin, this is complex because changing one input value affects all outputs.
    /// 
    /// This method calculates a special matrix called a "Jacobian matrix" that shows how each 
    /// output changes when each input changes slightly. For LogSoftmin:
    /// 
    /// - Diagonal elements (where i=j): softmin(i) - 1
    /// - Off-diagonal elements: softmin(j)
    /// 
    /// This matrix is essential during neural network training, as it helps determine how to adjust
    /// the network's weights to improve performance. The structure of this matrix reflects how
    /// the LogSoftmin function emphasizes smaller values in the input.
    /// </para>
    /// </remarks>
    public override Matrix<T> Derivative(Vector<T> input)
    {
        if (input.Length == 0)
        {
            return new Matrix<T>(0, 0);
        }

        // Normalized from the shifted exponentials, not exp(Activate(input)): the log-domain value is rounded at
        // the scale of the log-sum-exp, so for large inputs exp of it lost the probabilities' small differences.
        T minInput = input.Min();
        Vector<T> shiftedExp = input.Transform(x => NumOps.Exp(NumOps.Subtract(minInput, x)));
        T sumExp = shiftedExp.Sum();
        Vector<T> softmin = shiftedExp.Transform(x => NumOps.Divide(x, sumExp));
        // J[i, i] = s[i] - 1; J[i, j] = s[j], so every off-diagonal row is the softmin
        var engine = Engine;
        if (UseScalarJacobian(input.Length))
        {
            return ScalarLogSoftmaxJacobian(softmin, NumOps.Negate(NumOps.One));
        }

        var probabilities = Tensor<T>.FromVector(softmin);
        // Every row is softmin: ones (x) softmin, with softmin - 1 on the diagonal
        return OuterWithDiagonal(
            engine.TensorOnesLike(probabilities), probabilities, engine.TensorSubtractScalar(probabilities, NumOps.One));
    }

    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(LogSoftminActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static void WriteLogSoftminDirectCpu(ReadOnlySpan<T> inSpan, Span<T> outSpan, int rows, int cols)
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

                double sumExp = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    sumExp += Math.Exp(minVal - Unsafe.Add(ref inRef, off + c));
                }

                double safeSum = sumExp < NumericalStabilityHelper.SmallEpsilon ? NumericalStabilityHelper.SmallEpsilon : sumExp;
                double logSumExp = Math.Log(safeSum);
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref outRef, off + c) = (minVal - Unsafe.Add(ref inRef, off + c)) - logSumExp;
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

                double sumExp = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    sumExp += Math.Exp(minVal - Unsafe.Add(ref inRef, off + c));
                }

                double safeSum = sumExp < NumericalStabilityHelper.SmallEpsilon ? NumericalStabilityHelper.SmallEpsilon : sumExp;
                double logSumExp = Math.Log(safeSum);
                for (int c = 0; c < cols; c++)
                {
                    Unsafe.Add(ref outRef, off + c) = (float)((minVal - Unsafe.Add(ref inRef, off + c)) - logSumExp);
                }
            }
        }
    }

}
