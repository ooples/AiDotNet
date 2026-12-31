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
/// Implements the Exponential Linear Unit (ELU) activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> ELU is an activation function that, like ReLU, returns the input directly for positive values.
/// For negative inputs, it returns a smooth curve that approaches -alpha as the input becomes more negative.
/// 
/// Key advantages of ELU include:
/// - It helps prevent "dying neurons" (a problem with ReLU) by allowing negative values
/// - It has a smooth curve for negative inputs, which can help with gradient-based learning
/// - The parameter alpha controls how negative the curve can go
/// - It centers the activations closer to zero, which can speed up learning
/// 
/// ELU is often used in deep neural networks where ReLU might cause training issues.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = false, Cost = ComputeCost.Medium)]
// NOTE: ELU intentionally does NOT implement IFusedActivation. The shipped
// Tensors FusedLinear/MlpForward path resolves pointwise activations through
// CpuFusedOperations._floatActivations/_doubleActivations, which currently
// register only None/ReLU/GELU/Sigmoid/Tanh/LeakyReLU/Swish — ELU has no
// kernel there (it exists only in the unrelated BlasManaged ActivationEpilogue
// path). Claiming a fused ELU kernel would make MlpForward throw. Wiring it is
// tracked by AiDotNet.Tensors #499 (add ELU to the FusedLinear tables); once a
// Tensors release ships the kernel, re-add IFusedActivation here (guarding
// alpha==1 since the kernel hardcodes that).
[BatchElementwiseActivation]
public class ELUActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// The alpha parameter that controls the saturation value for negative inputs.
    /// </summary>
    private readonly T _alpha;

    /// <summary>
    /// Gets the alpha parameter that controls the saturation value for negative inputs.
    /// </summary>
    public T Alpha => _alpha;

    /// <summary>
    /// Initializes a new instance of the ELUActivation class.
    /// </summary>
    /// <param name="alpha">The alpha parameter that controls the negative saturation value. Default is 1.0.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The alpha parameter controls how negative the function can get.
    /// A larger alpha means that the function can reach more negative values for very negative inputs.
    /// The default value of 1.0 works well for most applications.
    /// </para>
    /// </remarks>
    public ELUActivation(double alpha = 1.0)
    {
        _alpha = NumOps.FromDouble(alpha);
    }

    /// <summary>
    /// Determines if the activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>True, as ELU can be applied to individual scalar values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This returns true because ELU can process one number at a time.
    /// Unlike functions like Softmax that need to look at all values together,
    /// ELU transforms each value independently.
    /// </para>
    /// </remarks>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the ELU activation function to a scalar input value.
    /// </summary>
    /// <param name="x">The input value.</param>
    /// <returns>x if x > 0, otherwise alpha * (e^x - 1).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When given a positive number, ELU simply returns that number unchanged.
    /// When given a negative number, it returns a value on a smooth curve that approaches -alpha as 
    /// the input becomes more negative. This helps the neural network learn from negative signals
    /// while avoiding the "dying neuron" problem that can happen with ReLU.
    /// </para>
    /// </remarks>
    public override T Activate(T x)
    {
        if (NumOps.GreaterThan(x, NumOps.Zero))
        {
            return x;
        }
        else
        {
            return NumOps.Multiply(_alpha, NumOps.Subtract(NumOps.Exp(x), NumOps.One));
        }
    }

    /// <summary>
    /// Applies ELU to a tensor via the engine so the gradient tape records the op.
    /// Overrides the scalar element-by-element default which bypasses the tape.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input) =>
        Engine.ELU(input, NumOps.ToDouble(_alpha));

    /// <summary>
    /// Applies the ELU activation function to each element of an input vector.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <returns>A vector with the ELU activation applied to each element.</returns>
    public override Vector<T> Activate(Vector<T> input)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            int n = input.Length;
            double alpha = NumOps.ToDouble(_alpha);
            var result = new Vector<T>(n);
            var inSpan = input.AsSpan();
            var outSpan = result.AsWritableSpan();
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
                    for (; i <= lastVec; i += vecCount)
                    {
                        var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                        if (System.Numerics.Vector.GreaterThanAll(vx, vZero))
                        {
                            Unsafe.WriteUnaligned(
                                ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vx);
                        }
                        else
                        {
                            for (int j = 0; j < vecCount; j++)
                            {
                                double x = Unsafe.Add(ref inRef, i + j);
                                Unsafe.Add(ref outRef, i + j) = x > 0.0 ? x : alpha * (Math.Exp(x) - 1.0);
                            }
                        }
                    }
                }
                for (; i < n; i++)
                {
                    double x = Unsafe.Add(ref inRef, i);
                    Unsafe.Add(ref outRef, i) = x > 0.0 ? x : alpha * (Math.Exp(x) - 1.0);
                }
            }
            else
            {
                float alphaF = (float)alpha;
                ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
                int i = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
                {
                    int vecCount = System.Numerics.Vector<float>.Count;
                    int lastVec = n - vecCount;
                    var vZero = System.Numerics.Vector<float>.Zero;
                    for (; i <= lastVec; i += vecCount)
                    {
                        var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                        if (System.Numerics.Vector.GreaterThanAll(vx, vZero))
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
                                Unsafe.Add(ref outRef, i + j) = x > 0.0f ? x : alphaF * (MathF.Exp(x) - 1.0f);
#else
                                Unsafe.Add(ref outRef, i + j) = x > 0.0f ? x : (float)(alpha * (Math.Exp(x) - 1.0));
#endif
                            }
                        }
                    }
                }
                for (; i < n; i++)
                {
                    float x = Unsafe.Add(ref inRef, i);
#if NET5_0_OR_GREATER
                    Unsafe.Add(ref outRef, i) = x > 0.0f ? x : alphaF * (MathF.Exp(x) - 1.0f);
#else
                    Unsafe.Add(ref outRef, i) = x > 0.0f ? x : (float)(alpha * (Math.Exp(x) - 1.0));
#endif
                }
            }

            return result;
        }

        return base.Activate(input);
    }

    /// <summary>
    /// Calculates the derivative of the ELU activation function for a scalar input value.
    /// </summary>
    /// <param name="x">The input value at which to calculate the derivative.</param>
    /// <returns>1 if x > 0, otherwise ELU(x, alpha) + alpha.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how much the ELU function changes when its input changes slightly.
    /// For positive inputs, the derivative is 1, meaning the function increases at the same rate as the input.
    /// For negative inputs, the derivative is related to the function's value at that point.
    /// 
    /// This information is essential for backpropagation during neural network training,
    /// as it helps determine how to adjust the weights to improve the network's performance.
    /// </para>
    /// </remarks>
    public override T Derivative(T x)
    {
        if (NumOps.GreaterThan(x, NumOps.Zero))
        {
            return NumOps.One;
        }
        else
        {
            // ELU(x, alpha) + alpha
            return NumOps.Add(Activate(x), _alpha);
        }
    }

    /// <summary>
    /// Calculates the derivative of the ELU activation function for each element of an input vector.
    /// </summary>
    /// <param name="input">The input vector at which to calculate the derivative.</param>
    /// <returns>A diagonal matrix containing the derivatives for each input element.</returns>
    public override Matrix<T> Derivative(Vector<T> input)
    {
        // Diagonal elements are the derivative at each point; off-diagonal elements are zero for
        // element-wise activation functions
        return ElementwiseJacobian(input);
    }

    /// <summary>
    /// Calculates the derivative of the ELU function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A tensor holding 1 where the input is positive and alpha * exp(x) elsewhere.</returns>
    public override Tensor<T> Derivative(Tensor<T> input)
    {
        if (input.Length == 0)
        {
            // Nothing to compute, and a zero-length device buffer cannot be created on the GPU engine.
            return new Tensor<T>(input._shape);
        }

        if (CanUseDirectCpu()
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeDerivativeDirectCpu(input, NumOps.ToDouble(_alpha));
        }

        // x > 0: 1; otherwise ELU(x, alpha) + alpha = alpha * (exp(x) - 1) + alpha
        var engine = Engine;
        var negativeBranch = engine.TensorAddScalar(
            engine.TensorMultiplyScalar(engine.TensorSubtractScalar(engine.TensorExp(input), NumOps.One), _alpha),
            _alpha);
        return engine.TensorWhere(
            engine.TensorGreaterThan(input, NumOps.Zero), engine.TensorOnesLike(input), negativeBranch);
    }

    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(ELUActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static Tensor<T> ComputeDerivativeDirectCpu(Tensor<T> input, double alpha)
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
                var vZero = System.Numerics.Vector<double>.Zero;
                var vOne = System.Numerics.Vector<double>.One;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    if (System.Numerics.Vector.GreaterThanAll(vx, vZero))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vOne);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            double x = Unsafe.Add(ref inRef, i + j);
                            Unsafe.Add(ref outRef, i + j) = x > 0.0 ? 1.0 : alpha * Math.Exp(x);
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x > 0.0 ? 1.0 : alpha * Math.Exp(x);
            }
        }
        else
        {
            float alphaF = (float)alpha;
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int vecCount = System.Numerics.Vector<float>.Count;
                int lastVec = n - vecCount;
                var vZero = System.Numerics.Vector<float>.Zero;
                var vOne = System.Numerics.Vector<float>.One;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    if (System.Numerics.Vector.GreaterThanAll(vx, vZero))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vOne);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            float x = Unsafe.Add(ref inRef, i + j);
#if NET5_0_OR_GREATER
                            Unsafe.Add(ref outRef, i + j) = x > 0.0f ? 1.0f : alphaF * MathF.Exp(x);
#else
                            Unsafe.Add(ref outRef, i + j) = x > 0.0f ? 1.0f : (float)(alpha * Math.Exp(x));
#endif
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
#if NET5_0_OR_GREATER
                Unsafe.Add(ref outRef, i) = x > 0.0f ? 1.0f : alphaF * MathF.Exp(x);
#else
                Unsafe.Add(ref outRef, i) = x > 0.0f ? 1.0f : (float)(alpha * Math.Exp(x));
#endif
            }
        }

        return output;
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether ELU supports GPU-resident training.
    /// </summary>
    /// <value>True because ELU has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the ELU activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// ELU on GPU: output[i] = input[i] > 0 ? input[i] : alpha * (exp(input[i]) - 1)
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        float alpha = (float)NumOps.ToDouble(_alpha);
        backend.Elu(input, output, alpha, size);
    }

    #endregion
}
