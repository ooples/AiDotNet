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
/// Implements the SiLU (Sigmoid Linear Unit) activation function, also known as Swish.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The SiLU function is defined as f(x) = x * sigmoid(x), where sigmoid(x) = 1/(1+e^(-x)).
/// It was introduced in 2017 and has shown strong performance in deep neural networks.
/// </para>
/// <para>
/// <b>For Beginners:</b> SiLU (or Swish) is a relatively new activation function that has become 
/// popular in modern neural networks. Unlike simpler functions like ReLU that either pass 
/// a value through or block it, SiLU smoothly scales inputs based on their value. It keeps 
/// most positive values, reduces small positive values, and allows some negative values to 
/// pass through (but reduced in magnitude). This smooth behavior helps neural networks learn 
/// more complex patterns. SiLU is used in many state-of-the-art models, especially in deep 
/// learning applications like computer vision and natural language processing.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationTask(ActivationTask.TransformerFFN)]
[ActivationProperty(IsMonotonic = false, ZeroPreserving = true, IsBounded = false, Cost = ComputeCost.High)]
[BatchElementwiseActivation]
public class SiLUActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    // SiLU is f(x) = x·sigmoid(x) — the same function as the fused Swish kernel.
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.Swish;
        return true;
    }

    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    /// <returns>Always returns true as SiLU supports scalar operations.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the SiLU activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value to activate.</param>
    /// <returns>The result of x * sigmoid(x).</returns>
    /// <remarks>
    /// <para>
    /// The SiLU function multiplies the input by the sigmoid of the input: f(x) = x * sigmoid(x).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method takes a number and transforms it using the SiLU formula.
    /// First, it calculates the sigmoid of the input (a value between 0 and 1), then multiplies
    /// the original input by this sigmoid value. This creates a smooth curve that:
    /// - For large positive values: outputs approximately the same value (since sigmoid approaches 1)
    /// - For values near zero: outputs a smaller value (since sigmoid is around 0.5)
    /// - For negative values: can output small negative values (unlike ReLU which outputs 0)
    /// 
    /// This behavior helps neural networks learn more effectively in many situations.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // SiLU: x * sigmoid(x)
        T sigmoid = MathHelper.Sigmoid(input);
        return NumOps.Multiply(input, sigmoid);
    }

    /// <summary>
    /// Applies SiLU/Swish to a tensor via the engine so the gradient tape records it.
    /// </summary>
    /// <remarks>
    /// The default <see cref="ActivationFunctionBase{T}.Activate(Tensor{T})"/> implementation
    /// iterates element-by-element through the scalar <see cref="Activate(T)"/> overload and
    /// writes into a fresh rent tensor that has no tape connection to the input. That path
    /// silently breaks gradient flow through any layer whose activation is a scalar-only
    /// implementation — which is every layer that wires up SiLU via <c>new SiLUActivation&lt;T&gt;()</c>
    /// (the time-embedding MLP in every diffusion model, every DDPM/SD ResBlock's time projection,
    /// and more). Delegating to <c>Engine.Swish</c> records the forward op on the active
    /// <see cref="AiDotNet.Tensors.Engines.Autodiff.GradientTape{T}"/> via the standard
    /// <c>DifferentiableOps.RecordUnary</c> path, so backward propagation can follow the chain
    /// through the activation.
    /// </remarks>
    public override Tensor<T> Activate(Tensor<T> input) => Engine.Swish(input);

    /// <summary>
    /// Calculates the derivative of the SiLU function for a single input value.
    /// </summary>
    /// <param name="input">The input value to calculate the derivative for.</param>
    /// <returns>The derivative of SiLU at the given input.</returns>
    /// <remarks>
    /// <para>
    /// The derivative of SiLU is: sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x)).
    /// This derivative is used during the backpropagation phase of neural network training.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how much the output changes when we slightly change the input.
    /// This information is crucial for training neural networks because it guides how the network's weights
    /// should be adjusted. The SiLU derivative has a nice property: it's non-zero for most input values,
    /// which helps prevent the "dying neuron" problem that can occur with simpler activation functions like ReLU.
    /// This means SiLU neurons can continue to learn even if they receive negative inputs.
    /// </para>
    /// </remarks>
    public override T Derivative(T input) => SigmoidGatedDerivative(input);

    private bool CanUseDirectCpu() =>
        GetType() == typeof(SiLUActivation<T>)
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

    private static void ComputeActivateSpan(ReadOnlySpan<T> inSpan, Span<T> outSpan, int n)
    {
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                double s = x >= 0.0 ? 1.0 / (1.0 + Math.Exp(-x)) : (Math.Exp(x) / (1.0 + Math.Exp(x)));
                Unsafe.Add(ref outRef, i) = x * s;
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
                float s;
                if (x >= 0.0f)
                {
                    s = 1.0f / (1.0f + MathF.Exp(-x));
                }
                else
                {
                    float e = MathF.Exp(x);
                    s = e / (1.0f + e);
                }
                Unsafe.Add(ref outRef, i) = x * s;
#else
                double xd = x;
                double s;
                if (xd >= 0.0)
                {
                    s = 1.0 / (1.0 + Math.Exp(-xd));
                }
                else
                {
                    double e = Math.Exp(xd);
                    s = e / (1.0 + e);
                }
                Unsafe.Add(ref outRef, i) = (float)(xd * s);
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
                if (x > 40.0)
                {
                    Unsafe.Add(ref outRef, i) = 1.0;
                }
                else if (x < -40.0)
                {
                    Unsafe.Add(ref outRef, i) = 0.0;
                }
                else
                {
                    double s;
                    if (x >= 0.0)
                    {
                        s = 1.0 / (1.0 + Math.Exp(-x));
                    }
                    else
                    {
                        double e = Math.Exp(x);
                        s = e / (1.0 + e);
                    }
                    Unsafe.Add(ref outRef, i) = s + x * s * (1.0 - s);
                }
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                if (x > 20.0f)
                {
                    Unsafe.Add(ref outRef, i) = 1.0f;
                }
                else if (x < -20.0f)
                {
                    Unsafe.Add(ref outRef, i) = 0.0f;
                }
                else
                {
#if NET5_0_OR_GREATER
                    float s;
                    if (x >= 0.0f)
                    {
                        s = 1.0f / (1.0f + MathF.Exp(-x));
                    }
                    else
                    {
                        float e = MathF.Exp(x);
                        s = e / (1.0f + e);
                    }
                    Unsafe.Add(ref outRef, i) = s + x * s * (1.0f - s);
#else
                    double xd = x;
                    double s;
                    if (xd >= 0.0)
                    {
                        s = 1.0 / (1.0 + Math.Exp(-xd));
                    }
                    else
                    {
                        double e = Math.Exp(xd);
                        s = e / (1.0 + e);
                    }
                    Unsafe.Add(ref outRef, i) = (float)(s + xd * s * (1.0 - s));
#endif
                }
            }
        }
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether SiLU supports GPU-resident training.
    /// </summary>
    /// <value>True because SiLU has GPU kernels for both forward and backward passes.</value>
    /// <remarks>
    /// SiLU is mathematically equivalent to Swish, so it uses the same GPU kernels.
    /// </remarks>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the SiLU activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// SiLU on GPU: output[i] = input[i] * sigmoid(input[i])
    /// Uses the Swish kernel since SiLU and Swish are mathematically identical.
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        backend.Swish(input, output, size);
    }

    #endregion
}
