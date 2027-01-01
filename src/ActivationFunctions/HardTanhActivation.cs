using System;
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
/// Implements the Hard Tanh activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Hard Tanh is a simplified version of the standard Tanh (hyperbolic tangent) function.
/// 
/// While the regular Tanh creates an S-shaped curve that smoothly transitions from -1 to 1,
/// the Hard Tanh uses straight lines to approximate this curve, making it:
/// 
/// 1. Computationally faster (uses simple comparison operations instead of complex math)
/// 2. Less smooth but still useful for many neural network applications
/// 
/// The function works like this:
/// - If input = -1: output = -1
/// - If input = 1: output = 1
/// - If -1 &lt; input &lt; 1: output = input (unchanged)
/// 
/// This creates a function that "clips" or "saturates" any input to the range [-1, 1],
/// with a straight line in between.
/// 
/// Hard Tanh is often used when you want the benefits of Tanh (centered around zero,
/// outputs between -1 and 1) but need faster computation, such as in deep networks
/// or resource-constrained environments.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = true, IsDifferentiable = false, Cost = ComputeCost.Low)]
[BatchElementwiseActivation]
public class HardTanhActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// Indicates whether this activation function can operate on individual scalar values.
    /// </summary>
    /// <returns>Always returns true as Hard Tanh can be applied to individual values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the Hard Tanh activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value to transform.</param>
    /// <returns>The transformed value, constrained between -1 and 1.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms any input number into a value between -1 and 1:
    /// 
    /// - If the input is less than -1, the output is -1
    /// - If the input is greater than 1, the output is 1
    /// - If the input is between -1 and 1, the output equals the input
    /// 
    /// For example:
    /// - If input = -2, output = -1
    /// - If input = 0, output = 0
    /// - If input = 0.5, output = 0.5
    /// - If input = 2, output = 1
    /// 
    /// This creates a function that "clips" extreme values while preserving values in the middle range,
    /// which helps prevent issues with very large or very small values during neural network training.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // Hard Tanh: max(-1, min(1, x))
        T minBound = NumOps.FromDouble(-1);
        T maxBound = NumOps.One;

        return MathHelper.Max(minBound, MathHelper.Min(maxBound, input));
    }

    /// <summary>
    /// Applies HardTanh to a tensor via engine primitives so the gradient tape records
    /// every step. Decomposes <c>clip(x, -1, 1)</c> as
    /// <c>ReLU(x + 1) - ReLU(x - 1) - 1</c>, which evaluates to the same piecewise-linear
    /// function while keeping every op on the tape.
    /// </summary>
    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(HardTanhActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (CanUseDirectCpu()
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeActivateDirectCpu(input);
        }

        var one = NumOps.One;
        var shiftedUp = Engine.TensorAddScalar(input, one);
        var shiftedDown = Engine.TensorSubtractScalar(input, one);
        var leftPiece = Engine.ReLU(shiftedUp);
        var rightPiece = Engine.ReLU(shiftedDown);
        var diff = Engine.TensorSubtract(leftPiece, rightPiece);
        return Engine.TensorSubtractScalar(diff, one);
    }

    internal override bool TryActivateVectorDirectCpu(Vector<T> input, out Vector<T> result)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            result = new Vector<T>(input.Length);
            ComputeActivateSpanDirectCpu(input.AsSpan(), result.AsWritableSpan());
            return true;
        }

        result = input;
        return false;
    }

    private static Tensor<T> ComputeActivateDirectCpu(Tensor<T> input)
    {
        var output = TensorAllocator.RentUninitialized<T>(input._shape);
        ComputeActivateSpanDirectCpu(input.AsSpan(), output.AsWritableSpan());
        return output;
    }

    private static void ComputeActivateSpanDirectCpu(ReadOnlySpan<T> inSpan, Span<T> outSpan)
    {
        int n = inSpan.Length;
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
            {
                int vecCount = System.Numerics.Vector<double>.Count;
                int lastVec = n - vecCount;
                var vNegOne = new System.Numerics.Vector<double>(-1.0);
                var vOne = System.Numerics.Vector<double>.One;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    var vr = System.Numerics.Vector.Min(vOne, System.Numerics.Vector.Max(vNegOne, vx));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x);
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int vecCount = System.Numerics.Vector<float>.Count;
                int lastVec = n - vecCount;
                var vNegOne = new System.Numerics.Vector<float>(-1.0f);
                var vOne = System.Numerics.Vector<float>.One;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    var vr = System.Numerics.Vector.Min(vOne, System.Numerics.Vector.Max(vNegOne, vx));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x);
            }
        }
    }

    /// <summary>
    /// Calculates the derivative of the Hard Tanh function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A new tensor containing 1 where -1 &lt; x &lt; 1 and 0 otherwise.</returns>
    public override Tensor<T> Derivative(Tensor<T> input)
    {
        if (input.Length == 0)
        {
            return new Tensor<T>(input._shape);
        }

        if (CanUseDirectCpu()
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeDerivativeDirectCpu(input);
        }

        return base.Derivative(input);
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
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
            {
                int vecCount = System.Numerics.Vector<double>.Count;
                int lastVec = n - vecCount;
                var vNegOne = new System.Numerics.Vector<double>(-1.0);
                var vOne = System.Numerics.Vector<double>.One;
                var vZero = System.Numerics.Vector<double>.Zero;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    var mask = System.Numerics.Vector.BitwiseAnd(
                        System.Numerics.Vector.GreaterThan(vx, vNegOne),
                        System.Numerics.Vector.LessThan(vx, vOne));
                    var vr = System.Numerics.Vector.ConditionalSelect(mask, vOne, vZero);
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = (x > -1.0 && x < 1.0) ? 1.0 : 0.0;
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int vecCount = System.Numerics.Vector<float>.Count;
                int lastVec = n - vecCount;
                var vNegOne = new System.Numerics.Vector<float>(-1.0f);
                var vOne = System.Numerics.Vector<float>.One;
                var vZero = System.Numerics.Vector<float>.Zero;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    var mask = System.Numerics.Vector.BitwiseAnd(
                        System.Numerics.Vector.GreaterThan(vx, vNegOne),
                        System.Numerics.Vector.LessThan(vx, vOne));
                    var vr = System.Numerics.Vector.ConditionalSelect(mask, vOne, vZero);
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = (x > -1.0f && x < 1.0f) ? 1.0f : 0.0f;
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the derivative of the Hard Tanh function for a given input value.
    /// </summary>
    /// <param name="input">The input value at which to calculate the derivative.</param>
    /// <returns>The derivative value (1 if input is between -1 and 1, otherwise 0).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how much the output changes when the input changes slightly.
    /// 
    /// For Hard Tanh:
    /// - If input is between -1 and 1: derivative = 1 (the output changes at the same rate as the input)
    /// - Otherwise: derivative = 0 (the output doesn't change at all when input changes)
    /// 
    /// This information is crucial during neural network training because:
    /// - It determines how much to adjust weights during backpropagation
    /// - It helps identify which neurons are actively learning (those with non-zero derivatives)
    /// - It prevents the "vanishing gradient problem" that can occur with some activation functions
    /// 
    /// When the derivative is 1, the neural network can learn efficiently in that region.
    /// When the derivative is 0, learning stops for that neuron (for inputs in that range).
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // Derivative of Hard Tanh:
        // 1 if -1 < x < 1
        // 0 otherwise
        T minBound = NumOps.FromDouble(-1);
        T maxBound = NumOps.One;

        if (NumOps.GreaterThan(input, minBound) && NumOps.LessThan(input, maxBound))
        {
            return NumOps.One;
        }

        return NumOps.Zero;
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether HardTanh supports GPU-resident training.
    /// </summary>
    /// <value>True because HardTanh has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the HardTanh activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// HardTanh on GPU: output[i] = max(-1, min(1, input[i]))
    /// Uses fixed min=-1 and max=1 bounds.
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        backend.Hardtanh(input, output, -1.0f, 1.0f, size);
    }

    #endregion
}
