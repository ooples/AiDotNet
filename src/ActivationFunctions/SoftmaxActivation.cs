using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ActivationFunctions;

/// <summary>
/// Implements the Softmax activation function, which converts a vector of real numbers into a probability distribution.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Softmax function takes a vector of real numbers and normalizes it into a probability distribution,
/// where each value is between 0 and 1, and all values sum to 1. It's defined as:
/// softmax(x_i) = exp(x_i) / sum(exp(x_j)) for all j in the vector.
/// </para>
/// <para>
/// <b>For Beginners:</b> Softmax is commonly used in the output layer of neural networks for classification problems.
/// Think of it as a way to convert raw scores (called "logits") into probabilities. For example, if you're
/// classifying images into 3 categories (cat, dog, bird), the neural network might output raw scores like
/// [2.5, 1.2, 0.8]. Softmax converts these to probabilities like [0.65, 0.22, 0.13], which sum to 1.0 (or 100%).
/// This makes it easy to interpret the highest value as the model's prediction (in this case, "cat" with 65% confidence).
///
/// Unlike other activation functions that work on single values, Softmax needs to see all values at once because
/// it normalizes them relative to each other.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.Normalization)]
[ActivationCategory(ActivationCategory.Output)]
[ActivationTask(ActivationTask.OutputLayer)]
[ActivationTask(ActivationTask.AttentionGating)]
[ActivationTask(ActivationTask.NormalizationOutput)]
[ActivationProperty(IsMonotonic = false, ZeroPreserving = false, IsBounded = true, IsVectorActivation = true, Cost = ComputeCost.High)]
public class SoftmaxActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// Applies the Softmax activation function to a vector of input values.
    /// </summary>
    /// <param name="input">The vector of input values.</param>
    /// <returns>A vector of probabilities that sum to 1.</returns>
    /// <remarks>
    /// <para>
    /// The implementation uses TensorPrimitivesHelper for SIMD-optimized Exp and Sum operations (5-10x speedup for float),
    /// then divides each value by the sum to ensure the output values sum to 1.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method transforms a list of numbers into probabilities by:
    /// 1. Calculating e^x for each number (which makes all values positive) - SIMD optimized!
    /// 2. Adding up all these e^x values to get a total - SIMD optimized!
    /// 3. Dividing each e^x by this total
    ///
    /// The result is a list of numbers between 0 and 1 that add up to exactly 1 (or 100%).
    /// The largest input value will produce the largest probability, but the exact values
    /// depend on the relative differences between all inputs.
    /// </para>
    /// </remarks>
    public override Vector<T> Activate(Vector<T> input)
    {
        int n = input.Length;
        if (n > 0 && GetType() == typeof(SoftmaxActivation<T>) && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                if (TryActivateVectorDouble(input, out var fastDouble))
                {
                    return fastDouble;
                }
            }
            else if (typeof(T) == typeof(float))
            {
                if (TryActivateVectorFloat(input, out var fastFloat))
                {
                    return fastFloat;
                }
            }
        }

        // Shift by max(x) before exp so large logits cannot overflow to inf/inf = NaN (matches the tensor path).
        return StableSoftmax(input);
    }

    private static bool TryActivateVectorDouble(Vector<T> input, out Vector<T> output)
    {
        int n = input.Length;
        var inSpan = input.AsSpan();
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));

        double max = src;
        if (double.IsNaN(max) || double.IsInfinity(max))
        {
            output = input;
            return false;
        }
        for (int i = 1; i < n; i++)
        {
            double v = Unsafe.Add(ref src, i);
            if (double.IsNaN(v) || double.IsInfinity(v))
            {
                output = input;
                return false;
            }
            if (v > max)
            {
                max = v;
            }
        }

        var result = new Vector<T>(n);
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double e = Math.Exp(Unsafe.Add(ref src, i) - max);
            Unsafe.Add(ref dst, i) = e;
            sum += e;
        }

        double invSum = 1.0 / sum;
        int idx = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated)
        {
            int vecLen = System.Numerics.Vector<double>.Count;
            var vInvSum = new System.Numerics.Vector<double>(invSum);
            int limit = n - vecLen;
            for (; idx <= limit; idx += vecLen)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, idx)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, idx)), v * vInvSum);
            }
        }
        for (; idx < n; idx++)
        {
            Unsafe.Add(ref dst, idx) *= invSum;
        }

        output = result;
        return true;
    }

    private static bool TryActivateVectorFloat(Vector<T> input, out Vector<T> output)
    {
        int n = input.Length;
        var inSpan = input.AsSpan();
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));

        float max = src;
        if (float.IsNaN(max) || float.IsInfinity(max))
        {
            output = input;
            return false;
        }
        for (int i = 1; i < n; i++)
        {
            float v = Unsafe.Add(ref src, i);
            if (float.IsNaN(v) || float.IsInfinity(v))
            {
                output = input;
                return false;
            }
            if (v > max)
            {
                max = v;
            }
        }

        var result = new Vector<T>(n);
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        float sum = 0f;
        for (int i = 0; i < n; i++)
        {
            float e = (float)Math.Exp(Unsafe.Add(ref src, i) - max);
            Unsafe.Add(ref dst, i) = e;
            sum += e;
        }

        float invSum = 1f / sum;
        int idx = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated)
        {
            int vecLen = System.Numerics.Vector<float>.Count;
            var vInvSum = new System.Numerics.Vector<float>(invSum);
            int limit = n - vecLen;
            for (; idx <= limit; idx += vecLen)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, idx)));
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, idx)), v * vInvSum);
            }
        }
        for (; idx < n; idx++)
        {
            Unsafe.Add(ref dst, idx) *= invSum;
        }

        output = result;
        return true;
    }

    /// <summary>
    /// Applies the Softmax activation function to each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to activate.</param>
    /// <returns>A new tensor with the Softmax function applied to each element.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> A tensor is like a multi-dimensional array or a container for data.
    /// This method applies the Softmax function to the tensor, normalizing values along the last dimension.
    /// </remarks>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (GetType() == typeof(SoftmaxActivation<T>) && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && input.IsContiguous && input.Rank >= 1 && input.Length > 0)
        {
            int cols = input._shape[input.Rank - 1];
            if (cols > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    return ActivateTensorDouble(input, cols);
                }
                if (typeof(T) == typeof(float))
                {
                    return ActivateTensorFloat(input, cols);
                }
            }
        }

        return Engine.Softmax(input);
    }

    private static Tensor<T> ActivateTensorDouble(Tensor<T> input, int cols)
    {
        var output = TensorAllocator.RentUninitialized<T>(input._shape);
        int rows = input.Length / cols;
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));

        for (int r = 0; r < rows; r++)
        {
            int offset = r * cols;
            double max = Unsafe.Add(ref src, offset);
            for (int c = 1; c < cols; c++)
            {
                double v = Unsafe.Add(ref src, offset + c);
                if (v > max)
                {
                    max = v;
                }
            }

            double sum = 0.0;
            for (int c = 0; c < cols; c++)
            {
                double e = Math.Exp(Unsafe.Add(ref src, offset + c) - max);
                Unsafe.Add(ref dst, offset + c) = e;
                sum += e;
            }

            double invSum = 1.0 / sum;
            int cIdx = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                var vInvSum = new System.Numerics.Vector<double>(invSum);
                int limit = cols - vecLen;
                for (; cIdx <= limit; cIdx += vecLen)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, offset + cIdx)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, offset + cIdx)), v * vInvSum);
                }
            }
            for (; cIdx < cols; cIdx++)
            {
                Unsafe.Add(ref dst, offset + cIdx) *= invSum;
            }
        }

        return output;
    }

    private static Tensor<T> ActivateTensorFloat(Tensor<T> input, int cols)
    {
        var output = TensorAllocator.RentUninitialized<T>(input._shape);
        int rows = input.Length / cols;
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));

        for (int r = 0; r < rows; r++)
        {
            int offset = r * cols;
            float max = Unsafe.Add(ref src, offset);
            for (int c = 1; c < cols; c++)
            {
                float v = Unsafe.Add(ref src, offset + c);
                if (v > max)
                {
                    max = v;
                }
            }

            float sum = 0f;
            for (int c = 0; c < cols; c++)
            {
                float e = (float)Math.Exp(Unsafe.Add(ref src, offset + c) - max);
                Unsafe.Add(ref dst, offset + c) = e;
                sum += e;
            }

            float invSum = 1f / sum;
            int cIdx = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int vecLen = System.Numerics.Vector<float>.Count;
                var vInvSum = new System.Numerics.Vector<float>(invSum);
                int limit = cols - vecLen;
                for (; cIdx <= limit; cIdx += vecLen)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, offset + cIdx)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, offset + cIdx)), v * vInvSum);
                }
            }
            for (; cIdx < cols; cIdx++)
            {
                Unsafe.Add(ref dst, offset + cIdx) *= invSum;
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the Jacobian matrix of the Softmax function for a vector input.
    /// </summary>
    /// <param name="input">The vector of input values.</param>
    /// <returns>A matrix representing the partial derivatives of each output with respect to each input.</returns>
    /// <remarks>
    /// <para>
    /// The Jacobian matrix for Softmax has a special structure:
    /// - For diagonal elements (i=j): J[i,i] = softmax(x_i) * (1 - softmax(x_i))
    /// - For off-diagonal elements (i?j): J[i,j] = -softmax(x_i) * softmax(x_j)
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The derivative of Softmax is more complex than other activation functions because
    /// changing one input affects all outputs. This method creates a grid (matrix) that shows how each 
    /// output probability changes when you slightly change each input value.
    /// 
    /// The Jacobian matrix is important during neural network training (backpropagation) to determine
    /// how to adjust the network's weights. You don't need to understand the mathematical details to use
    /// Softmax - the library handles these calculations automatically when training your model.
    /// </para>
    /// </remarks>
    public override Matrix<T> Derivative(Vector<T> input)
    {
        int n = input.Length;
        if (n == 0)
        {
            return new Matrix<T>(0, 0);
        }

        if (GetType() == typeof(SoftmaxActivation<T>) && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                var probs = Activate(input);
                return ComputeSoftmaxJacobianDouble(probs, n);
            }
            if (typeof(T) == typeof(float))
            {
                var probs = Activate(input);
                return ComputeSoftmaxJacobianFloat(probs, n);
            }
        }

        // J[i, i] = s[i] * (1 - s[i]); J[i, j] = -(s[i] * s[j])
        if (UseScalarJacobian(n))
        {
            return ScalarSoftmaxJacobian(Activate(input), NumOps.One);
        }

        return SoftmaxJacobian(Tensor<T>.FromVector(Activate(input)));
    }

    private static Matrix<T> ComputeSoftmaxJacobianDouble(Vector<T> probabilities, int n)
    {
        var jacobian = new Matrix<T>(n, n);
        ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(probabilities.AsSpan()));
        ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(jacobian.AsWritableSpan()));

        int vecLen = System.Numerics.Vector<double>.Count;
        bool simd = System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen;
        int limit = n - vecLen;

        for (int i = 0; i < n; i++)
        {
            double pi = Unsafe.Add(ref pRef, i);
            double negPi = -pi;
            int row = i * n;
            int j = 0;
            if (simd)
            {
                var vNegPi = new System.Numerics.Vector<double>(negPi);
                for (; j <= limit; j += vecLen)
                {
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, row + j)), vNegPi * vp);
                }
            }
            for (; j < n; j++)
            {
                Unsafe.Add(ref dstRef, row + j) = negPi * Unsafe.Add(ref pRef, j);
            }

            Unsafe.Add(ref dstRef, row + i) = pi * (1.0 - pi);
        }

        return jacobian;
    }

    private static Matrix<T> ComputeSoftmaxJacobianFloat(Vector<T> probabilities, int n)
    {
        var jacobian = new Matrix<T>(n, n);
        ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(probabilities.AsSpan()));
        ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(jacobian.AsWritableSpan()));

        int vecLen = System.Numerics.Vector<float>.Count;
        bool simd = System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen;
        int limit = n - vecLen;

        for (int i = 0; i < n; i++)
        {
            float pi = Unsafe.Add(ref pRef, i);
            float negPi = -pi;
            int row = i * n;
            int j = 0;
            if (simd)
            {
                var vNegPi = new System.Numerics.Vector<float>(negPi);
                for (; j <= limit; j += vecLen)
                {
                    var vp = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dstRef, row + j)), vNegPi * vp);
                }
            }
            for (; j < n; j++)
            {
                Unsafe.Add(ref dstRef, row + j) = negPi * Unsafe.Add(ref pRef, j);
            }

            Unsafe.Add(ref dstRef, row + i) = pi * (1.0f - pi);
        }

        return jacobian;
    }

    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    /// <returns>Always returns false as Softmax only operates on vectors, not individual values.</returns>
    /// <remarks>
    /// <para>
    /// Softmax is inherently a vector operation because it normalizes values relative to each other.
    /// It cannot be applied to a single scalar value in isolation.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Unlike functions like ReLU or Sigmoid that can work on single numbers,
    /// Softmax needs to see all numbers at once to calculate probabilities. This is because
    /// each output probability depends on all input values. This method returns false to indicate
    /// that you should only use Softmax with vectors (arrays of numbers), not individual values.
    /// </para>
    /// </remarks>
    protected override bool SupportsScalarOperations() => false;

    #region GPU Training Support

    /// <summary>
    /// Gets whether Softmax supports GPU-resident training.
    /// </summary>
    /// <value>True because Softmax has GPU kernels for both forward and backward passes.</value>
    /// <remarks>
    /// Softmax on GPU operates on 2D tensors (batch, features) and normalizes along the features axis.
    /// When used with a single vector, it treats the input as (1, size).
    /// </remarks>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the Softmax activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values (probabilities).</param>
    /// <param name="size">The number of elements (features) to process. Treated as a single vector (1, size).</param>
    /// <remarks>
    /// Softmax on GPU: output[i] = exp(input[i]) / sum(exp(input[j])) for all j.
    /// For batch processing, use the tensor-based Activate method instead.
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        // Treat as single vector: batchSize=1, features=size
        backend.Softmax(input, output, 1, size);
    }

    #endregion
}
