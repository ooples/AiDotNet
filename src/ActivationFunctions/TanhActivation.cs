

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ActivationFunctions;

/// <summary>
/// Implements the Hyperbolic Tangent (tanh) activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Hyperbolic Tangent (tanh) activation function is a popular choice in neural networks.
/// It transforms any input value to an output between -1 and 1, creating an S-shaped curve that's
/// symmetric around the origin.
///
/// Key properties of tanh:
/// - Outputs values between -1 and 1
/// - An input of 0 produces an output of 0
/// - Large positive inputs approach +1
/// - Large negative inputs approach -1
/// - It's zero-centered, which often helps with learning
///
/// When to use tanh:
/// - When you need outputs centered around zero
/// - For hidden layers in many types of neural networks
/// - When dealing with data that naturally has both positive and negative values
///
/// One limitation is the "vanishing gradient problem" - for very large or small inputs,
/// the function's slope becomes very small, which can slow down learning in deep networks.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationCategory(ActivationCategory.Gate)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationTask(ActivationTask.RecurrentGating)]
[ActivationTask(ActivationTask.GenerativeOutput)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = true, Cost = ComputeCost.Medium)]
[BatchElementwiseActivation]
public class TanhActivation<T> : ActivationFunctionBase<T>, IOutputDerivative<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.Tanh;
        return true;
    }

    /// <summary>
    /// Indicates that this activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>Always returns true as tanh can be applied to scalar values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the tanh activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The activated output value between -1 and 1.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms any input number into an output between -1 and 1.
    /// The transformation follows an S-shaped curve that passes through the origin (0,0).
    /// 
    /// For example:
    /// - An input of 0 gives an output of 0
    /// - An input of 2 gives an output of about 0.96 (close to 1)
    /// - An input of -2 gives an output of about -0.96 (close to -1)
    /// 
    /// This "squashing" property makes tanh useful for normalizing outputs in neural networks.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // Clamp to avoid NaN from exp overflow in MathHelper.Tanh
        // tanh(x) = 1.0 for x > ~19.1 and -1.0 for x < ~-19.1 (double precision)
        double xd = Convert.ToDouble(input);
        if (xd > 20.0) return NumOps.One;
        if (xd < -20.0) return NumOps.Negate(NumOps.One);
        return MathHelper.Tanh(input);
    }

    /// <summary>
    /// Applies the tanh activation function to a vector of input values using SIMD optimization.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <returns>A vector with tanh applied to each element.</returns>
    /// <remarks>
    /// <para>
    /// This implementation uses TensorPrimitivesHelper for SIMD-optimized operations (3-6× speedup for float).
    /// For arrays with fewer than 16 elements, it falls back to manual loops.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method transforms an entire vector of numbers at once using hardware
    /// acceleration, making it much faster than processing each number separately.
    ///
    /// For example, if you have a vector [0.5, 1.0, -0.5, -1.0]:
    /// - The output would be approximately [0.46, 0.76, -0.46, -0.76]
    /// - All values are computed in parallel using SIMD instructions
    /// </para>
    /// </remarks>
    public override Vector<T> Activate(Vector<T> input)
    {
        // Use SIMD-optimized Tanh (3-6× speedup for float)
        return TensorPrimitivesHelper<T>.Tanh(input);
    }

    /// <summary>
    /// Applies the tanh activation function to a tensor of input values.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>A tensor with tanh applied to each element.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method transforms an entire tensor of numbers at once using hardware
    /// acceleration, making it much faster than processing each number separately.
    /// </remarks>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        return Engine.Tanh(input);
    }

    /// <summary>
    /// Calculates the derivative of the tanh function for a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The derivative value at the input point.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative measures how much the tanh function's output changes
    /// when its input changes slightly. This is crucial during neural network training to determine
    /// how to adjust weights.
    /// 
    /// The formula is: f'(x) = 1 - tanh²(x)
    /// 
    /// Key properties of this derivative:
    /// - It's highest (equal to 1) at x = 0, where the function is steepest
    /// - It approaches zero for very large positive or negative inputs
    /// - This means the network learns most effectively from inputs near zero
    /// 
    /// The "vanishing gradient problem" occurs when inputs are very large in magnitude,
    /// causing very small derivatives that slow down learning.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        T tanh = MathHelper.Tanh(input);
        return NumOps.Subtract(NumOps.One, NumOps.Multiply(tanh, tanh));
    }

    internal override bool TryDerivativeVectorDirectCpu(Vector<T> input, out Matrix<T> result)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            int n = input.Length;
            result = new Matrix<T>(n, n);
            var inSpan = input.AsSpan();
            var cells = result.AsWritableSpan();
            int stride = n + 1;
            if (typeof(T) == typeof(double))
            {
                ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cells));
                for (int i = 0; i < n; i++)
                {
                    double t = Math.Tanh(Unsafe.Add(ref inRef, i));
                    Unsafe.Add(ref outRef, i * stride) = 1.0 - t * t;
                }
            }
            else
            {
                ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cells));
                for (int i = 0; i < n; i++)
                {
                    double t = Math.Tanh(Unsafe.Add(ref inRef, i));
                    Unsafe.Add(ref outRef, i * stride) = (float)(1.0 - t * t);
                }
            }

            return true;
        }

        result = null!;
        return false;
    }

    /// <summary>
    /// Calculates the derivative of the tanh function for a tensor input.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>A tensor containing the derivative values.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method calculates how sensitive the tanh output is to changes in the input
    /// for the entire tensor at once. The derivative is 1 - tanh^2(x).
    /// </remarks>
    public override Tensor<T> Derivative(Tensor<T> input)
    {
        if (CanUseDirectCpu()
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeDerivativeDirectCpu(input);
        }

        var tanh = Activate(input);
        var tanhSquared = Engine.TensorMultiply(tanh, tanh);
        var one = Tensor<T>.CreateDefault(input._shape, NumOps.One);
        return Engine.TensorSubtract(one, tanhSquared);
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether Tanh supports GPU-resident training.
    /// </summary>
    /// <value>True because Tanh has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the Tanh activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// Tanh on GPU: output[i] = tanh(input[i])
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        backend.Tanh(input, output, size);
    }

    #endregion

    /// <summary>
    /// Computes tanh derivative given the post-activation output: 1 - y².
    /// </summary>
    public Tensor<T> DerivativeFromOutput(Tensor<T> output)
    {
        if (CanUseDirectCpu()
            && output.Length > 0
            && output is not SparseTensor<T>
            && output.IsContiguous
            && !output.HasPendingGpuData)
        {
            return ComputeDerivativeFromOutputDirectCpu(output);
        }

        var ones = new Tensor<T>(output._shape);
        ones.Fill(NumOps.One);
        return ones.Subtract(output.ElementwiseMultiply(output));
    }

    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(TanhActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static Tensor<T> ComputeDerivativeDirectCpu(Tensor<T> input)
    {
        int n = input.Length;
        var output = TensorAllocator.RentUninitialized<T>(input._shape);
        var inSpan = input.AsSpan();
        var outSpan = output.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double t = Math.Tanh(Unsafe.Add(ref inRef, i));
                Unsafe.Add(ref outRef, i) = 1.0 - t * t;
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double t = Math.Tanh(Unsafe.Add(ref inRef, i));
                Unsafe.Add(ref outRef, i) = (float)(1.0 - t * t);
            }
        }

        return output;
    }

    private static Tensor<T> ComputeDerivativeFromOutputDirectCpu(Tensor<T> input)
    {
        int n = input.Length;
        var output = TensorAllocator.RentUninitialized<T>(input._shape);
        var inSpan = input.AsSpan();
        var outSpan = output.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                var one = System.Numerics.Vector<double>.One;
                int limit = n - vecLen;
                for (; i <= limit; i += vecLen)
                {
                    var y = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    var res = one - y * y;
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), res);
                }
            }
            for (; i < n; i++)
            {
                double y = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = 1.0 - y * y;
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int vecLen = System.Numerics.Vector<float>.Count;
                var one = System.Numerics.Vector<float>.One;
                int limit = n - vecLen;
                for (; i <= limit; i += vecLen)
                {
                    var y = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    var res = one - y * y;
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), res);
                }
            }
            for (; i < n; i++)
            {
                float y = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = 1.0f - y * y;
            }
        }

        return output;
    }
}
