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
/// Implements the Rectified Linear Unit (ReLU) activation function.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The ReLU function is one of the most commonly used activation functions in neural networks.
/// It outputs the input directly if it is positive, otherwise, it outputs zero.
/// </para>
/// <para>
/// <b>For Beginners:</b> ReLU (Rectified Linear Unit) is like a filter that only lets positive values 
/// pass through unchanged, while changing all negative values to zero. Think of it as a function 
/// that "turns off" neurons that have negative values and keeps positive ones as they are.
/// This helps neural networks learn more effectively by introducing non-linearity.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = false, IsDifferentiable = false, Cost = ComputeCost.Low)]
[BatchElementwiseActivation]
public class ReLUActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.ReLU;
        return true;
    }

    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    /// <returns>Always returns true as ReLU supports scalar operations.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the ReLU activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value to activate.</param>
    /// <returns>The input value if it's greater than zero, otherwise zero.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method takes a single number and returns that same number 
    /// if it's positive, or returns zero if it's negative or zero.
    /// </remarks>
    public override T Activate(T input)
    {
        return NumOps.GreaterThan(input, NumOps.Zero) ? input : NumOps.Zero;
    }

    /// <summary>
    /// Calculates the derivative of the ReLU function for a single input value.
    /// </summary>
    /// <param name="input">The input value to calculate the derivative for.</param>
    /// <returns>1 if the input is greater than zero, otherwise 0.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> The derivative tells us how much the output changes when we slightly change the input.
    /// For ReLU, the derivative is 1 for positive inputs (meaning the output changes at the same rate as the input),
    /// and 0 for negative inputs (meaning the output doesn't change at all when the input changes).
    /// </remarks>
    public override T Derivative(T input)
    {
        return NumOps.GreaterThan(input, NumOps.Zero) ? NumOps.One : NumOps.Zero;
    }

    /// <summary>
    /// Applies the ReLU activation function to each element in a vector.
    /// </summary>
    /// <param name="input">The input vector to activate.</param>
    /// <returns>A new vector with the ReLU function applied to each element.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method takes a list of numbers (a vector) and applies the ReLU function
    /// to each number in the list, returning a new list of the same size.
    /// </remarks>
    public override Vector<T> Activate(Vector<T> input)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            int n = input.Length;
            var result = new Vector<T>(n);
            var inSpan = input.AsSpan();
            var outSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
                int i = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated)
                {
                    int vecLen = System.Numerics.Vector<double>.Count;
                    var zero = System.Numerics.Vector<double>.Zero;
                    int limit = n - vecLen;
                    for (; i <= limit; i += vecLen)
                    {
                        var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                        var res = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.GreaterThan(v, zero), v, zero);
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), res);
                    }
                }
                for (; i < n; i++)
                {
                    double x = Unsafe.Add(ref inRef, i);
                    Unsafe.Add(ref outRef, i) = x > 0.0 ? x : 0.0;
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
                    var zero = System.Numerics.Vector<float>.Zero;
                    int limit = n - vecLen;
                    for (; i <= limit; i += vecLen)
                    {
                        var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                        var res = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.GreaterThan(v, zero), v, zero);
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), res);
                    }
                }
                for (; i < n; i++)
                {
                    float x = Unsafe.Add(ref inRef, i);
                    Unsafe.Add(ref outRef, i) = x > 0.0f ? x : 0.0f;
                }
            }

            return result;
        }

        return input.Transform(x => MathHelper.Max(NumOps.Zero, x));
    }

    /// <summary>
    /// Calculates the Jacobian matrix of the ReLU function for a vector input.
    /// </summary>
    /// <param name="input">The input vector to calculate the derivative for.</param>
    /// <returns>A diagonal matrix where each diagonal element is the derivative of ReLU for the corresponding input element.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method creates a special matrix (called a Jacobian) that represents how each output
    /// element changes with respect to each input element. For ReLU, this is a diagonal matrix (only has values along
    /// the main diagonal) where each value is either 1 (if the corresponding input was positive) or 0 (if negative).
    /// </remarks>
    public override Matrix<T> Derivative(Vector<T> input)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            int n = input.Length;
            var jacobian = new Matrix<T>(n, n);
            var inSpan = input.AsSpan();
            var cells = jacobian.AsWritableSpan();
            int stride = n + 1;
            if (typeof(T) == typeof(double))
            {
                ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cells));
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref outRef, i * stride) = Unsafe.Add(ref inRef, i) > 0.0 ? 1.0 : 0.0;
                }
            }
            else
            {
                ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cells));
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref outRef, i * stride) = Unsafe.Add(ref inRef, i) > 0.0f ? 1.0f : 0.0f;
                }
            }

            return jacobian;
        }

        return ElementwiseJacobian(input);
    }

    /// <summary>
    /// Applies the ReLU activation function to each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to activate.</param>
    /// <returns>A new tensor with the ReLU function applied to each element.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> A tensor is like a multi-dimensional array or a container for data.
    /// This method applies the ReLU function to every single value in that container,
    /// regardless of its position or dimension.
    /// </remarks>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        return Engine.ReLU(input);
    }

    /// <summary>
    /// Calculates the derivative of the ReLU function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A new tensor containing the derivatives of the ReLU function for each input element.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method calculates how sensitive each output value is to small changes
    /// in the corresponding input value, for every value in the tensor. For ReLU, this means
    /// replacing positive values with 1 and negative values with 0.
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

        return Engine.TensorGreaterThan(input, NumOps.Zero);
    }

    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(ReLUActivation<T>) && Engine.GetType() == typeof(CpuEngine)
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
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                var zero = System.Numerics.Vector<double>.Zero;
                var one = System.Numerics.Vector<double>.One;
                int limit = n - vecLen;
                for (; i <= limit; i += vecLen)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    var res = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.GreaterThan(v, zero), one, zero);
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), res);
                }
            }
            for (; i < n; i++)
            {
                Unsafe.Add(ref outRef, i) = Unsafe.Add(ref inRef, i) > 0.0 ? 1.0 : 0.0;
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
                var zero = System.Numerics.Vector<float>.Zero;
                var one = System.Numerics.Vector<float>.One;
                int limit = n - vecLen;
                for (; i <= limit; i += vecLen)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    var res = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.GreaterThan(v, zero), one, zero);
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), res);
                }
            }
            for (; i < n; i++)
            {
                Unsafe.Add(ref outRef, i) = Unsafe.Add(ref inRef, i) > 0.0f ? 1.0f : 0.0f;
            }
        }

        return output;
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether ReLU supports GPU-resident training.
    /// </summary>
    /// <value>True because ReLU has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the ReLU activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// ReLU on GPU: output[i] = max(0, input[i])
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        backend.Relu(input, output, size);
    }

    #endregion
}
