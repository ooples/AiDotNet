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
/// Implements the Mish activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Mish activation function is a smooth, non-monotonic function that helps neural networks
/// learn complex patterns. It was introduced in 2019 and has shown good performance in many applications.
/// 
/// Mathematically, Mish is defined as: f(x) = x * tanh(softplus(x))
/// where softplus(x) = ln(1 + e^x)
/// 
/// Mish combines properties of several popular activation functions:
/// - It's smooth (no sharp corners like ReLU)
/// - It allows both positive and negative values (unlike ReLU which zeros out negatives)
/// - It's unbounded on the positive side (can output large positive values)
/// - It's bounded on the negative side (won't output extremely negative values)
/// 
/// These properties help neural networks learn more effectively in many situations.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = false, ZeroPreserving = true, IsBounded = false, Cost = ComputeCost.High)]
// Mish implements IFusedActivation: the FusedLinear/MlpForward path now registers a
// FusedActivationType.Mish kernel (AiDotNet.Tensors #499, shipped 0.90.0+), so routing Mish
// through the fused inference path matches its scalar Activate (verified by
// FusedInferenceParityTests.FusedActivationKernel_MatchesScalarActivation).
[BatchElementwiseActivation]
public class MishActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.Mish;
        return true;
    }

    /// <summary>
    /// Determines if the activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>True, as Mish can be applied to individual values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the Mish activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The activated output value using the Mish function.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms a single number using the Mish formula:
    /// 
    /// 1. First, it calculates softplus(x) = ln(1 + e^x)
    /// 2. Then, it calculates tanh(softplus(x))
    /// 3. Finally, it multiplies the input by this tanh value
    /// 
    /// The result is a smooth curve that:
    /// - For large positive inputs: behaves almost like the identity function (returns the input)
    /// - For negative inputs: dampens the values but doesn't completely zero them out
    /// - Near zero: has a smooth transition between these behaviors
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // Numerically stable Mish: x * tanh(softplus(x))
        // For large positive x: softplus(x) ≈ x, tanh(x) ≈ 1, so Mish(x) ≈ x
        // For large negative x: softplus(x) ≈ e^x ≈ 0, tanh(0) ≈ 0, so Mish(x) ≈ 0
        T threshold = NumOps.FromDouble(20.0);
        T negThreshold = NumOps.Negate(threshold);

        // Large positive: tanh(softplus(x)) → 1, so return x directly
        if (NumOps.GreaterThan(input, threshold))
        {
            return input;
        }

        // Large negative: tanh(softplus(x)) → 0, so return ≈ 0
        if (NumOps.LessThan(input, negThreshold))
        {
            // More precisely: x * tanh(e^x) ≈ x * e^x for small e^x
            T expInput = NumOps.Exp(input);
            return NumOps.Multiply(input, expInput);
        }

        T softplus = NumericalStabilityHelper.SafeLog(NumOps.Add(NumOps.One, NumOps.Exp(input)));
        T tanh = MathHelper.Tanh(softplus);

        return NumOps.Multiply(input, tanh);
    }

    /// <summary>
    /// Applies Mish to a tensor via the engine so the gradient tape records the op.
    /// Overrides the scalar element-by-element default which bypasses the tape.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (GetType() == typeof(MishActivation<T>) && Engine.GetType() == typeof(CpuEngine)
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

        var softplus = Engine.Softplus(input);
        var tanh = Engine.Tanh(softplus);
        return Engine.TensorMultiply(input, tanh);
    }

    private bool CanUseDirectCpu() =>
        GetType() == typeof(MishActivation<T>)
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
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
            {
                int vecCount = System.Numerics.Vector<double>.Count;
                int lastVec = n - vecCount;
                var vTwenty = new System.Numerics.Vector<double>(20.0);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    if (System.Numerics.Vector.GreaterThanAll(vx, vTwenty))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vx);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            double x = Unsafe.Add(ref inRef, i + j);
                            double y;
                            if (x > 20.0)
                            {
                                y = x;
                            }
                            else if (x < -20.0)
                            {
                                y = x * Math.Exp(x);
                            }
                            else
                            {
                                // tanh(ln(1 + e^x)) = ((1 + e)^2 - 1) / ((1 + e)^2 + 1) = (e*(e + 2)) / (e*(e + 2) + 2)
                                double e = Math.Exp(x);
                                double num = e * (e + 2.0);
                                y = x * (num / (num + 2.0));
                            }

                            Unsafe.Add(ref outRef, i + j) = y;
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                double y;
                if (x > 20.0)
                {
                    y = x;
                }
                else if (x < -20.0)
                {
                    y = x * Math.Exp(x);
                }
                else
                {
                    double e = Math.Exp(x);
                    double num = e * (e + 2.0);
                    y = x * (num / (num + 2.0));
                }

                Unsafe.Add(ref outRef, i) = y;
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
                var vTwenty = new System.Numerics.Vector<float>(20.0f);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    if (System.Numerics.Vector.GreaterThanAll(vx, vTwenty))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vx);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            float x = Unsafe.Add(ref inRef, i + j);
                            float y;
                            if (x > 20.0f)
                            {
                                y = x;
                            }
                            else if (x < -20.0f)
                            {
                                y = (float)(x * Math.Exp(x));
                            }
                            else
                            {
#if NET5_0_OR_GREATER
                                float e = MathF.Exp(x);
                                float num = e * (e + 2.0f);
                                y = x * (num / (num + 2.0f));
#else
                                double e = Math.Exp(x);
                                double num = e * (e + 2.0);
                                y = (float)(x * (num / (num + 2.0)));
#endif
                            }

                            Unsafe.Add(ref outRef, i + j) = y;
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                float y;
                if (x > 20.0f)
                {
                    y = x;
                }
                else if (x < -20.0f)
                {
                    y = (float)(x * Math.Exp(x));
                }
                else
                {
#if NET5_0_OR_GREATER
                    float e = MathF.Exp(x);
                    float num = e * (e + 2.0f);
                    y = x * (num / (num + 2.0f));
#else
                    double e = Math.Exp(x);
                    double num = e * (e + 2.0);
                    y = (float)(x * (num / (num + 2.0)));
#endif
                }

                Unsafe.Add(ref outRef, i) = y;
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
                    y = x < -700.0 ? 0.0 : Math.Exp(x) * (1.0 + x);
                }
                else
                {
                    double e = Math.Exp(x);
                    double num = e * (e + 2.0);
                    double tanhSp = num / (num + 2.0);
                    double sech2 = 1.0 - tanhSp * tanhSp;
                    double sig = e / (1.0 + e);
                    y = tanhSp + x * sig * sech2;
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
#if NET5_0_OR_GREATER
                    y = x < -85.0f ? 0.0f : MathF.Exp(x) * (1.0f + x);
#else
                    y = x < -85.0f ? 0.0f : (float)(Math.Exp(x) * (1.0 + x));
#endif
                }
                else
                {
#if NET5_0_OR_GREATER
                    float e = MathF.Exp(x);
                    float num = e * (e + 2.0f);
                    float tanhSp = num / (num + 2.0f);
                    float sech2 = 1.0f - tanhSp * tanhSp;
                    float sig = e / (1.0f + e);
                    y = tanhSp + x * sig * sech2;
#else
                    double e = Math.Exp(x);
                    double num = e * (e + 2.0);
                    double tanhSp = num / (num + 2.0);
                    double sech2 = 1.0 - tanhSp * tanhSp;
                    double sig = e / (1.0 + e);
                    y = (float)(tanhSp + x * sig * sech2);
#endif
                }

                Unsafe.Add(ref outRef, i) = y;
            }
        }
    }

    /// <summary>
    /// Calculates the derivative (gradient) of the Mish function for a single input value.
    /// </summary>
    /// <param name="input">The input value at which to calculate the derivative.</param>
    /// <returns>The derivative value at the input point.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how much the Mish function's output changes when we
    /// slightly change the input. This is essential for training neural networks.
    /// 
    /// The formula for the Mish derivative is complex (as you can see from the code), but what's
    /// important to understand is:
    /// 
    /// - For large positive inputs: the derivative approaches 1
    /// - For large negative inputs: the derivative approaches 0
    /// - In between: it has a smooth transition with values that help the network learn effectively
    /// 
    /// During training, this derivative helps determine how much to adjust each neuron's weights
    /// based on the errors the network makes.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // d/dx [x * tanh(sp(x))] = tanh(sp) + x * sigmoid(x) * (1 - tanh^2(sp)), with sp = softplus(x).
        // Every factor is bounded, so this tends to 1 for large positive x and to 0 for large negative x;
        // the expanded closed form e^x * omega / delta^2 overflows to inf/inf = NaN above x ~ 177.
        // Evaluated in double: Half would round 1 + e^x to 1 (losing softplus for moderately negative x),
        // and decimal would overflow in exp(-x) inside a plain sigmoid.
        double x = NumOps.ToDouble(input);
        double tanhSp = Math.Tanh(StableSoftplus(x));
        double sech2 = 1.0 - tanhSp * tanhSp;
        return NumOps.FromDouble(tanhSp + x * StableSigmoid(x) * sech2);
    }

    /// <summary>
    /// softplus(x) = ln(1 + e^x) = max(x, 0) + ln(1 + e^-|x|), which neither overflows for large x nor loses
    /// the small value for very negative x.
    /// </summary>
    private static double StableSoftplus(double x) => Math.Max(x, 0.0) + Math.Log(1.0 + Math.Exp(-Math.Abs(x)));

    /// <summary>
    /// sigmoid(x) evaluated so the exponent is never positive.
    /// </summary>
    private static double StableSigmoid(double x)
    {
        if (x >= 0.0)
        {
            return 1.0 / (1.0 + Math.Exp(-x));
        }

        double e = Math.Exp(x);
        return e / (1.0 + e);
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether Mish supports GPU-resident training.
    /// </summary>
    /// <value>True because Mish has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the Mish activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// Mish on GPU: output[i] = input[i] * tanh(softplus(input[i]))
    /// where softplus(x) = ln(1 + exp(x))
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        backend.Mish(input, output, size);
    }

    #endregion
}
