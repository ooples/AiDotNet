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
/// Implements the SoftSign activation function, which is a smooth alternative to the tanh function.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The SoftSign function is defined as: f(x) = x / (1 + |x|), where |x| is the absolute value of x.
/// It maps any input value to an output between -1 and 1, similar to tanh but with different properties.
/// </para>
/// <para>
/// <b>For Beginners:</b> SoftSign is an activation function that squeezes input values into a range between -1 and 1.
/// It's similar to the tanh function but approaches its limits more slowly.
/// 
/// Key properties of SoftSign:
/// - For input of 0, the output is 0
/// - For large positive inputs, the output approaches 1 (but never reaches it)
/// - For large negative inputs, the output approaches -1 (but never reaches it)
/// - The function is smooth everywhere, making it easier to train
/// - Unlike tanh, SoftSign has "polynomial" tails, meaning it approaches its limits more gradually
/// 
/// This gradual approach to limits can help prevent neurons from becoming "saturated" (stuck at extreme values)
/// during training, which can be an advantage in some neural network architectures.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = true, Cost = ComputeCost.Low)]
[BatchElementwiseActivation]
public class SoftSignActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.SoftSign;
        return true;
    }

    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    /// <returns>Always returns true as SoftSign can operate on individual values.</returns>
    /// <remarks>
    /// <para>
    /// Unlike functions like Softmax that require a vector of values, SoftSign can be applied
    /// independently to each individual value.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method returning true means that SoftSign works on one number at a time.
    /// Each input value is transformed independently without needing to know about other values.
    /// </para>
    /// </remarks>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the SoftSign activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The result of applying SoftSign to the input, which will be between -1 and 1.</returns>
    /// <remarks>
    /// <para>
    /// Computes x / (1 + |x|) where x is the input value and |x| is the absolute value of x.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method transforms an input number using the SoftSign formula:
    /// 1. Calculate the absolute value of your input (remove any negative sign)
    /// 2. Add 1 to that absolute value
    /// 3. Divide the original input by this sum
    /// 
    /// For example:
    /// - If input is 2, the output is 2/(1+2) = 2/3 ˜ 0.67
    /// - If input is -2, the output is -2/(1+2) = -2/3 ˜ -0.67
    /// - If input is 10, the output is 10/(1+10) = 10/11 ˜ 0.91
    /// - If input is -10, the output is -10/(1+10) = -10/11 ˜ -0.91
    /// 
    /// Notice that even with large inputs like 10 or -10, the outputs stay between -1 and 1.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // f(x) = x / (1 + |x|)
        T absInput = NumOps.Abs(input);
        T denominator = NumOps.Add(NumOps.One, absInput);

        return NumOps.Divide(input, denominator);
    }

    /// <summary>
    /// Applies SoftSign to a tensor via engine primitives so the gradient tape records
    /// every step of <c>x / (1 + |x|)</c>. Overrides the scalar element-by-element
    /// default which bypasses the tape.
    /// </summary>
    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(SoftSignActivation<T>) && Engine.GetType() == typeof(CpuEngine)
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

        var abs = Engine.TensorAbs(input);
        var denom = Engine.TensorAddScalar(abs, NumOps.One);
        return Engine.TensorDivide(input, denom);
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
                var vOne = System.Numerics.Vector<double>.One;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    var vr = vx / (vOne + System.Numerics.Vector.Abs(vx));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x / (1.0 + Math.Abs(x));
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
                var vOne = System.Numerics.Vector<float>.One;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    var vr = vx / (vOne + System.Numerics.Vector.Abs(vx));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x / (1.0f + Math.Abs(x));
            }
        }
    }

    /// <summary>
    /// Calculates the derivative of the SoftSign function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A new tensor containing 1 / (1 + |x|)^2 for each element.</returns>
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
                var vOne = System.Numerics.Vector<double>.One;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    var denom = vOne + System.Numerics.Vector.Abs(vx);
                    var vr = vOne / (denom * denom);
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                double denom = 1.0 + Math.Abs(Unsafe.Add(ref inRef, i));
                Unsafe.Add(ref outRef, i) = 1.0 / (denom * denom);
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
                var vOne = System.Numerics.Vector<float>.One;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    var denom = vOne + System.Numerics.Vector.Abs(vx);
                    var vr = vOne / (denom * denom);
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                float denom = 1.0f + Math.Abs(Unsafe.Add(ref inRef, i));
                Unsafe.Add(ref outRef, i) = 1.0f / (denom * denom);
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the derivative of the SoftSign function for a given input.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The derivative of SoftSign at the input point.</returns>
    /// <remarks>
    /// <para>
    /// The derivative of SoftSign is: f'(x) = 1 / (1 + |x|)^2
    /// This derivative is always positive and approaches zero as |x| increases.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how quickly the SoftSign function is changing at any point.
    /// It's calculated as 1 / (1 + |x|)^2.
    /// 
    /// This derivative has these important properties:
    /// - It's always positive (meaning the function is always increasing)
    /// - For input of 0, the derivative is 1 (its maximum value)
    /// - As inputs get further from 0 (either positive or negative), the derivative gets smaller
    /// - For large inputs, the derivative approaches 0
    /// 
    /// During neural network training, this derivative helps determine how much to adjust the weights.
    /// The fact that the derivative decreases more slowly than tanh can help with training deep networks.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // f'(x) = 1 / (1 + |x|)^2
        T absInput = NumOps.Abs(input);
        T denominator = NumOps.Add(NumOps.One, absInput);
        T squaredDenominator = NumOps.Multiply(denominator, denominator);

        return NumOps.Divide(NumOps.One, squaredDenominator);
    }

}
