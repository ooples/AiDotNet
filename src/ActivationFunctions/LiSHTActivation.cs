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
/// Implements the Linearly Scaled Hyperbolic Tangent (LiSHT) activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The LiSHT activation function combines the input value with its hyperbolic tangent.
/// 
/// The formula is: f(x) = x * tanh(x)
/// 
/// This means:
/// - For positive inputs: The output is positive but scaled down
/// - For negative inputs: The output is negative but scaled down
/// - For zero: The output is zero
/// 
/// LiSHT has several advantages:
/// - It doesn't suffer from the "vanishing gradient problem" (where learning becomes very slow)
/// - It's smooth everywhere (unlike ReLU which has a sharp corner at zero)
/// - It naturally keeps values in a reasonable range
/// 
/// Think of it as a function that "squeezes" large values while preserving the sign and 
/// allowing small values to pass through with minimal change.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = false, ZeroPreserving = true, IsBounded = false, Cost = ComputeCost.Medium)]
[BatchElementwiseActivation]
public class LiSHTActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.LiSHT;
        return true;
    }

    /// <summary>
    /// Determines if the activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>True, as LiSHT can be applied to individual values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the LiSHT activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The result of x * tanh(x).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes a single number and transforms it using the LiSHT function.
    /// 
    /// It first calculates tanh(x), which is a value between -1 and 1, and then multiplies
    /// the original input by this value. This creates a smooth curve that passes through zero
    /// and grows more slowly than a straight line.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // f(x) = x * tanh(x)
        // For large |x|: tanh(x) → ±1, so LiSHT(x) → |x| (always non-negative)
        // Guard against overflow in tanh computation for extreme values
        double xVal = NumOps.ToDouble(input);
        if (xVal > 20.0 || xVal < -20.0)
        {
            // tanh(x) ≈ sign(x), so x * tanh(x) ≈ |x|
            return NumOps.FromDouble(Math.Abs(xVal));
        }

        T tanhInput = MathHelper.Tanh(input);
        return NumOps.Multiply(input, tanhInput);
    }

    /// <summary>
    /// Applies LiSHT to a tensor via engine primitives so the gradient tape records
    /// every step of <c>x * tanh(x)</c>. Overrides the scalar element-by-element default.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (GetType() == typeof(LiSHTActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeActivateDirectCpu(input);
        }

        var tanh = Engine.Tanh(input);
        return Engine.TensorMultiply(input, tanh);
    }

    private bool CanUseDirectCpu() =>
        GetType() == typeof(LiSHTActivation<T>)
        && Engine.GetType() == typeof(CpuEngine)
        && !GraphMode.IsActive
        && GradientTape<T>.Current is null
        && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    internal override bool TryActivateVectorDirectCpu(Vector<T> input, out Vector<T> result)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            int n = input.Length;
            result = new Vector<T>(n);
            ComputeActivateSpan(input.AsSpan(), result.AsWritableSpan(), n);
            return true;
        }

        result = input;
        return false;
    }

    internal override bool TryDerivativeTensorDirectCpu(Tensor<T> input, out Tensor<T>? result)
    {
        if (input.Length > 0 && CanUseDirectCpu()
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            result = TensorAllocator.RentUninitialized<T>(input._shape);
            ComputeDerivativeSpan(input.AsSpan(), result.AsWritableSpan(), input.Length);
            return true;
        }

        result = null;
        return false;
    }

    private static Tensor<T> ComputeActivateDirectCpu(Tensor<T> input)
    {
        int n = input.Length;
        var output = TensorAllocator.RentUninitialized<T>(input._shape);
        ComputeActivateSpan(input.AsSpan(), output.AsWritableSpan(), n);
        return output;
    }

    private static void ComputeActivateSpan(ReadOnlySpan<T> inSpan, Span<T> outSpan, int n)
    {
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x > 20.0 ? x : (x < -20.0 ? -x : x * Math.Tanh(x));
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
#if NET5_0_OR_GREATER
                Unsafe.Add(ref outRef, i) = x > 20.0f ? x : (x < -20.0f ? -x : x * MathF.Tanh(x));
#else
                Unsafe.Add(ref outRef, i) = x > 20.0f ? x : (x < -20.0f ? -x : (float)(x * Math.Tanh(x)));
#endif
            }
        }
    }

    private static void ComputeDerivativeSpan(ReadOnlySpan<T> inSpan, Span<T> outSpan, int n)
    {
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                double y;
                if (x > 20.0)
                {
                    y = 1.0;
                }
                else if (x < -20.0)
                {
                    y = -1.0;
                }
                else
                {
                    double t = Math.Tanh(x);
                    y = t + x * (1.0 - t * t);
                }

                Unsafe.Add(ref outRef, i) = y;
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                float y;
                if (x > 20.0f)
                {
                    y = 1.0f;
                }
                else if (x < -20.0f)
                {
                    y = -1.0f;
                }
                else
                {
#if NET5_0_OR_GREATER
                    float t = MathF.Tanh(x);
                    y = t + x * (1.0f - t * t);
#else
                    double t = Math.Tanh(x);
                    y = (float)(t + x * (1.0 - t * t));
#endif
                }

                Unsafe.Add(ref outRef, i) = y;
            }
        }
    }

    /// <summary>
    /// Calculates the derivative of the LiSHT function for a single input value.
    /// </summary>
    /// <param name="input">The input value at which to calculate the derivative.</param>
    /// <returns>The derivative value at the input point.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how quickly the LiSHT function is changing at a specific point.
    /// 
    /// This is crucial for neural network training because it helps determine how to adjust the weights
    /// during backpropagation. The formula looks complex, but it's just the mathematical way to express
    /// how sensitive the output is to small changes in the input.
    /// 
    /// The derivative of LiSHT combines:
    /// - The tanh of the input
    /// - A term that accounts for how the tanh itself changes
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // Guard against overflow — same threshold as forward pass
        double xVal = NumOps.ToDouble(input);
        if (xVal > 20.0 || xVal < -20.0)
        {
            // tanh(x) ≈ sign(x), tanh²(x) ≈ 1, so f'(x) ≈ sign(x) + x*(1-1) = sign(x)
            return NumOps.FromDouble(Math.Sign(xVal));
        }

        // f'(x) = tanh(x) + x * (1 - tanh^2(x))
        T tanhInput = MathHelper.Tanh(input);
        T tanhSquared = NumOps.Multiply(tanhInput, tanhInput);
        T oneMinus = NumOps.Subtract(NumOps.One, tanhSquared);
        T secondTerm = NumOps.Multiply(input, oneMinus);

        return NumOps.Add(tanhInput, secondTerm);
    }

}
