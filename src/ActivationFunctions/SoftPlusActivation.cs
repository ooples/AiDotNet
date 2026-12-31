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
/// Implements the SoftPlus activation function, which is a smooth approximation of the ReLU function.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The SoftPlus function is defined as: f(x) = ln(1 + e^x), where ln is the natural logarithm.
/// It produces output that is always positive and approaches the ReLU function (max(0,x)) but with a smooth transition at x=0.
/// </para>
/// <para>
/// <b>For Beginners:</b> SoftPlus is like a "softer" version of the popular ReLU activation function. 
/// While ReLU outputs exactly 0 for any negative input and keeps positive values unchanged,
/// SoftPlus creates a smooth curve that's very close to ReLU but without the sharp corner at x=0.
/// 
/// For negative inputs, SoftPlus outputs small positive values (approaching 0).
/// For large positive inputs, SoftPlus outputs values very close to the input itself.
/// 
/// This smoothness can be helpful in some neural networks because it means the function is differentiable
/// everywhere (it has a well-defined slope at every point), which can make training more stable.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = false, IsBounded = false, Cost = ComputeCost.Medium)]
[BatchElementwiseActivation]
public class SoftPlusActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.Softplus;
        return true;
    }

    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    /// <returns>Always returns true as SoftPlus can operate on individual values.</returns>
    /// <remarks>
    /// <para>
    /// Unlike functions like Softmax that require a vector of values, SoftPlus can be applied
    /// independently to each individual value.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method returning true means that SoftPlus can work on one number at a time.
    /// Each input value is transformed independently without needing to know about other values.
    /// </para>
    /// </remarks>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the SoftPlus activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The result of applying SoftPlus to the input.</returns>
    /// <remarks>
    /// <para>
    /// Computes ln(1 + e^x) where x is the input value and ln is the natural logarithm.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method transforms an input number using the SoftPlus formula:
    /// 1. Calculate e raised to the power of your input (e^x)
    /// 2. Add 1 to that result (1 + e^x)
    /// 3. Take the natural logarithm of that sum (ln(1 + e^x))
    /// 
    /// The result is always positive. For large positive inputs, the output is very close to the input itself.
    /// For large negative inputs, the output approaches zero but is never exactly zero.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // f(x) = ln(1 + e^x)
        // Numerically stable version:
        // - For large positive x: ln(1 + e^x) ≈ x (prevents e^x overflow)
        // - For large negative x: ln(1 + e^x) ≈ e^x (prevents 1+e^x rounding to 1.0)
        T threshold = NumOps.FromDouble(20.0);
        T negThreshold = NumOps.Negate(threshold);

        if (NumOps.GreaterThan(input, threshold))
        {
            return input;
        }

        if (NumOps.LessThan(input, negThreshold))
        {
            return NumOps.Exp(input);
        }

        T expInput = NumOps.Exp(input);
        T onePlusExp = NumOps.Add(NumOps.One, expInput);

        return NumericalStabilityHelper.SafeLog(onePlusExp);
    }

    /// <summary>
    /// Calculates the derivative of the SoftPlus function for a given input.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The derivative of SoftPlus at the input point.</returns>
    /// <remarks>
    /// <para>
    /// The derivative of SoftPlus is the logistic sigmoid function: f'(x) = 1 / (1 + e^(-x)).
    /// This derivative is always between 0 and 1.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how quickly the SoftPlus function is changing at any point.
    /// It's calculated as 1 / (1 + e^(-x)), which is actually the sigmoid function.
    /// 
    /// This derivative has these important properties:
    /// - It's always between 0 and 1
    /// - For large negative inputs, it approaches 0
    /// - For large positive inputs, it approaches 1
    /// - At x=0, it equals exactly 0.5
    /// 
    /// During neural network training, this derivative helps determine how much to adjust the weights
    /// based on how sensitive the output is to changes in the input.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // f'(x) = 1 / (1 + e^(-x))
        T negInput = NumOps.Negate(input);
        T expNegInput = NumOps.Exp(negInput);
        T denominator = NumOps.Add(NumOps.One, expNegInput);

        return NumOps.Divide(NumOps.One, denominator);
    }

    private bool CanUseDirectCpu() =>
        GetType() == typeof(SoftPlusActivation<T>)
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

    /// <summary>
    /// Applies the SoftPlus activation function to each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to activate.</param>
    /// <returns>A new tensor with the SoftPlus function applied to each element.</returns>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (typeof(T) == typeof(double)
            && CanUseDirectCpu()
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            var output = TensorAllocator.RentUninitialized<T>(input._shape);
            ComputeActivateSpan(input.AsSpan(), output.AsWritableSpan(), input.Length);
            return output;
        }

        return Engine.Softplus(input);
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
                            Unsafe.Add(ref outRef, i + j) = x > 20.0 ? x : (x < -20.0 ? Math.Exp(x) : Math.Log(1.0 + Math.Exp(x)));
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x > 20.0 ? x : (x < -20.0 ? Math.Exp(x) : Math.Log(1.0 + Math.Exp(x)));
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
#if NET5_0_OR_GREATER
                            Unsafe.Add(ref outRef, i + j) = x > 20.0f ? x : (x < -20.0f ? MathF.Exp(x) : MathF.Log(1.0f + MathF.Exp(x)));
#else
                            Unsafe.Add(ref outRef, i + j) = x > 20.0f ? x : (x < -20.0f ? (float)Math.Exp(x) : (float)Math.Log(1.0 + Math.Exp(x)));
#endif
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
#if NET5_0_OR_GREATER
                Unsafe.Add(ref outRef, i) = x > 20.0f ? x : (x < -20.0f ? MathF.Exp(x) : MathF.Log(1.0f + MathF.Exp(x)));
#else
                Unsafe.Add(ref outRef, i) = x > 20.0f ? x : (x < -20.0f ? (float)Math.Exp(x) : (float)Math.Log(1.0 + Math.Exp(x)));
#endif
            }
        }
    }

    /// <summary>
    /// Calculates the derivative of the SoftPlus function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A new tensor containing the derivatives (sigmoid values) for each input element.</returns>
    public override Tensor<T> Derivative(Tensor<T> input)
    {
        // SoftPlus derivative is sigmoid: 1 / (1 + e^(-x))
        return Engine.Sigmoid(input);
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether SoftPlus supports GPU-resident training.
    /// </summary>
    /// <value>True because SoftPlus has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the SoftPlus activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// SoftPlus on GPU: output[i] = ln(1 + exp(input[i]))
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        backend.Softplus(input, output, size);
    }

    #endregion
}
