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
/// Implements the Scaled Exponential Linear Unit (SELU) activation function.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SELU is an activation function that enables self-normalizing properties in neural networks.
/// It automatically ensures that the outputs maintain a mean of 0 and standard deviation of 1 
/// across the network, which helps with training stability and convergence.
/// </para>
/// <para>
/// <b>For Beginners:</b> SELU (Scaled Exponential Linear Unit) is a special activation function that 
/// helps neural networks train more effectively. Unlike simpler functions like ReLU, SELU has 
/// carefully chosen constants (alpha and lambda) that help keep the data flowing through your 
/// neural network well-balanced. This means your network can learn faster and more reliably 
/// without requiring extra normalization steps. Think of it as a self-regulating function that 
/// keeps your data in a "sweet spot" range as it passes through the network.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = false, Cost = ComputeCost.Medium)]
[BatchElementwiseActivation]
public class SELUActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.SELU;
        return true;
    }

    /// <summary>
    /// The scaling factor for the SELU function.
    /// </summary>
    /// <remarks>
    /// This specific value helps maintain the self-normalizing property of SELU networks.
    /// </remarks>
    private readonly T _lambda;

    /// <summary>The scale of the whole activation.</summary>
    internal T Lambda => _lambda;

    /// <summary>
    /// The alpha parameter for the SELU function, which controls the negative saturation value.
    /// </summary>
    /// <remarks>
    /// This specific value works together with lambda to ensure self-normalization.
    /// </remarks>
    private readonly T _alpha;

    /// <summary>The scale of the exponential part.</summary>
    internal T Alpha => _alpha;

    /// <summary>
    /// Initializes a new instance of the SELU activation function with predefined constants.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> The constructor sets up the SELU function with two special numbers (lambda and alpha)
    /// that have been mathematically calculated to give SELU its self-normalizing properties.
    /// You don't need to change these values - they're carefully chosen to make neural networks work well.
    /// </remarks>
    public SELUActivation()
    {
        _lambda = NumOps.FromDouble(1.0507009873554804934193349852946);
        _alpha = NumOps.FromDouble(1.6732632423543772848170429916717);
    }

    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    /// <returns>Always returns true as SELU supports scalar operations.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the SELU activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value to activate.</param>
    /// <returns>
    /// For positive inputs: lambda * input
    /// For negative inputs: lambda * alpha * (e^input - 1)
    /// </returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method processes a single number through the SELU function:
    /// - If the number is positive or zero, it multiplies it by lambda (about 1.05)
    /// - If the number is negative, it applies a special exponential formula that creates a smooth curve
    ///   that approaches a negative value as inputs become more negative
    /// 
    /// This combination helps keep the data flowing through your neural network balanced and well-behaved.
    /// </remarks>
    public override T Activate(T input)
    {
        if (NumOps.GreaterThanOrEquals(input, NumOps.Zero))
        {
            return NumOps.Multiply(_lambda, input);
        }
        else
        {
            T expTerm = NumOps.Subtract(NumOps.Exp(input), NumOps.One);
            return NumOps.Multiply(_lambda, NumOps.Multiply(_alpha, expTerm));
        }
    }

    /// <summary>
    /// Applies SELU to a tensor via the engine so the gradient tape records the op.
    /// SELU is λ * ELU(x, α) — decomposes into Engine.ELU + Engine.TensorMultiplyScalar
    /// so every step is tape-tracked. Overrides the scalar element-by-element default
    /// which bypasses the tape entirely.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (GetType() == typeof(SELUActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeActivateDirectCpu(input, NumOps.ToDouble(_lambda), NumOps.ToDouble(_alpha));
        }

        var elu = Engine.ELU(input, NumOps.ToDouble(_alpha));
        return Engine.TensorMultiplyScalar(elu, _lambda);
    }

    private bool CanUseDirectCpu() =>
        GetType() == typeof(SELUActivation<T>)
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
            ComputeActivateSpan(input.AsSpan(), result.AsWritableSpan(), n, NumOps.ToDouble(_lambda), NumOps.ToDouble(_alpha));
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
            ComputeDerivativeSpan(input.AsSpan(), result.AsWritableSpan(), input.Length, NumOps.ToDouble(_lambda), NumOps.ToDouble(_alpha));
            return true;
        }

        result = null;
        return false;
    }

    private static Tensor<T> ComputeActivateDirectCpu(Tensor<T> input, double lambda, double alpha)
    {
        int n = input.Length;
        var output = TensorAllocator.RentUninitialized<T>(input._shape);
        ComputeActivateSpan(input.AsSpan(), output.AsWritableSpan(), n, lambda, alpha);
        return output;
    }

    private static void ComputeActivateSpan(ReadOnlySpan<T> inSpan, Span<T> outSpan, int n, double lambda, double alpha)
    {
        double lambdaAlpha = lambda * alpha;
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
            {
                int vecCount = System.Numerics.Vector<double>.Count;
                int lastVec = n - vecCount;
                var vZero = System.Numerics.Vector<double>.Zero;
                var vLambda = new System.Numerics.Vector<double>(lambda);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    if (System.Numerics.Vector.GreaterThanOrEqualAll(vx, vZero))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vLambda * vx);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            double x = Unsafe.Add(ref inRef, i + j);
                            Unsafe.Add(ref outRef, i + j) = x >= 0.0 ? lambda * x : lambdaAlpha * (Math.Exp(x) - 1.0);
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x >= 0.0 ? lambda * x : lambdaAlpha * (Math.Exp(x) - 1.0);
            }
        }
        else
        {
            float lambdaF = (float)lambda;
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int vecCount = System.Numerics.Vector<float>.Count;
                int lastVec = n - vecCount;
                var vZero = System.Numerics.Vector<float>.Zero;
                var vLambda = new System.Numerics.Vector<float>(lambdaF);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    if (System.Numerics.Vector.GreaterThanOrEqualAll(vx, vZero))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vLambda * vx);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            float x = Unsafe.Add(ref inRef, i + j);
#if NET5_0_OR_GREATER
                            Unsafe.Add(ref outRef, i + j) = x >= 0.0f ? lambdaF * x : (float)(lambdaAlpha * (Math.Exp(x) - 1.0));
#else
                            Unsafe.Add(ref outRef, i + j) = x >= 0.0f ? (float)(lambda * x) : (float)(lambdaAlpha * (Math.Exp(x) - 1.0));
#endif
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
#if NET5_0_OR_GREATER
                Unsafe.Add(ref outRef, i) = x >= 0.0f ? lambdaF * x : (float)(lambdaAlpha * (Math.Exp(x) - 1.0));
#else
                Unsafe.Add(ref outRef, i) = x >= 0.0f ? (float)(lambda * x) : (float)(lambdaAlpha * (Math.Exp(x) - 1.0));
#endif
            }
        }
    }

    private static void ComputeDerivativeSpan(ReadOnlySpan<T> inSpan, Span<T> outSpan, int n, double lambda, double alpha)
    {
        double lambdaAlpha = lambda * alpha;
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x >= 0.0 ? lambda : lambdaAlpha * Math.Exp(x);
            }
        }
        else
        {
            float lambdaF = (float)lambda;
            float lambdaAlphaF = (float)lambdaAlpha;
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
#if NET5_0_OR_GREATER
                Unsafe.Add(ref outRef, i) = x >= 0.0f ? lambdaF : lambdaAlphaF * MathF.Exp(x);
#else
                Unsafe.Add(ref outRef, i) = x >= 0.0f ? lambdaF : (float)(lambdaAlpha * Math.Exp(x));
#endif
            }
        }
    }

    /// <summary>
    /// Calculates the derivative of the SELU function for a single input value.
    /// </summary>
    /// <param name="input">The input value to calculate the derivative for.</param>
    /// <returns>
    /// For positive inputs: lambda
    /// For negative inputs: lambda * alpha * e^input
    /// </returns>
    /// <remarks>
    /// <b>For Beginners:</b> The derivative tells us how much the output changes when we slightly change the input.
    /// For SELU:
    /// - When the input is positive, the derivative is simply lambda (about 1.05), meaning the output
    ///   changes slightly faster than the input
    /// - When the input is negative, the derivative follows an exponential curve that gets smaller
    ///   as inputs become more negative
    /// 
    /// This derivative is important during the learning process when the neural network is adjusting its weights.
    /// </remarks>
    public override T Derivative(T input)
    {
        if (NumOps.GreaterThanOrEquals(input, NumOps.Zero))
        {
            return _lambda;
        }
        else
        {
            return NumOps.Multiply(_lambda, NumOps.Multiply(_alpha, NumOps.Exp(input)));
        }
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether SELU supports GPU-resident training.
    /// </summary>
    /// <value>True because SELU has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the SELU activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// SELU on GPU: output[i] = lambda * (input[i] >= 0 ? input[i] : alpha * (exp(input[i]) - 1))
    /// Uses fixed lambda ≈ 1.0507 and alpha ≈ 1.6733 for self-normalization.
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        float alpha = (float)NumOps.ToDouble(_alpha);
        float lambda = (float)NumOps.ToDouble(_lambda);
        backend.Selu(input, output, alpha, lambda, size);
    }

    #endregion
}
