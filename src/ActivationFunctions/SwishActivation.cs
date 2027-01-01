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
/// Implements the Swish activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Swish is a newer activation function developed by researchers at Google.
/// Its formula is x * sigmoid(x), which means it multiplies the input by the sigmoid of the input.
/// 
/// Key characteristics of Swish include:
/// - It's smooth everywhere, unlike ReLU which has a sharp corner at x=0
/// - It allows some negative values through, which can help with learning
/// - It behaves somewhat like ReLU for positive values, but has a smoother transition
/// - It has been shown to outperform ReLU in some deep neural networks
/// 
/// Swish combines some of the best properties of ReLU and sigmoid functions,
/// making it effective for many deep learning applications.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationTask(ActivationTask.TransformerFFN)]
[ActivationProperty(IsMonotonic = false, ZeroPreserving = true, IsBounded = false, Cost = ComputeCost.High)]
[BatchElementwiseActivation]
public class SwishActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    // f(x) = x·sigmoid(x), identical to the fused Swish epilogue kernel.
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.Swish;
        return true;
    }

    /// <summary>
    /// Determines if the activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>True, as Swish can be applied to individual scalar values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This returns true because Swish can process one number at a time.
    /// Unlike functions like Softmax that need to look at all values together,
    /// Swish transforms each value independently.
    /// </para>
    /// </remarks>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the Swish activation function to a scalar input value.
    /// </summary>
    /// <param name="x">The input value.</param>
    /// <returns>x * sigmoid(x)</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Swish function multiplies the input by the sigmoid of the input.
    /// The sigmoid function transforms values to be between 0 and 1, so Swish:
    /// - For large positive values: returns approximately the value itself (like ReLU)
    /// - For large negative values: returns values close to zero
    /// - For values near zero: has a smooth curve that allows some negative values
    /// 
    /// This behavior helps neural networks learn more complex patterns while avoiding
    /// some of the training problems that can occur with other activation functions.
    /// </para>
    /// </remarks>
    public override T Activate(T x)
    {
        return NumOps.Multiply(x, Sigmoid(x));
    }

    /// <summary>
    /// Applies Swish to a tensor via the engine so the gradient tape records the op.
    /// Overrides the scalar element-by-element default which bypasses the tape.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input) => Engine.Swish(input);

    /// <summary>
    /// Applies the Swish activation function to each element of an input vector.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <returns>A vector with the Swish activation applied to each element.</returns>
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
                for (int i = 0; i < n; i++)
                {
                    double x = Unsafe.Add(ref inRef, i);
                    Unsafe.Add(ref outRef, i) = x / (1.0 + Math.Exp(-x));
                }
            }
            else
            {
                ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
                for (int i = 0; i < n; i++)
                {
                    double x = Unsafe.Add(ref inRef, i);
                    Unsafe.Add(ref outRef, i) = (float)(x / (1.0 + Math.Exp(-x)));
                }
            }

            return result;
        }

        return input.Transform(x => Activate(x));
    }

    /// <summary>
    /// Calculates the derivative of the Swish activation function for a scalar input value.
    /// </summary>
    /// <param name="x">The input value at which to calculate the derivative.</param>
    /// <returns>The derivative of Swish at point x.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative of Swish is more complex than many other activation functions.
    /// It combines the sigmoid function with its derivative in a specific way.
    /// 
    /// The formula is: sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
    /// 
    /// This derivative is used during backpropagation to determine how to adjust the weights
    /// of the neural network based on the error of the predictions.
    /// </para>
    /// </remarks>
    public override T Derivative(T x)
    {
        // At an infinite input the formula multiplies an infinity by a vanishing sigmoid term (inf * 0 = NaN);
        // the derivative tends to the sigmoid itself there: 0 at negative infinity, 1 at positive infinity.
        double xValue = NumOps.ToDouble(x);
        if (double.IsInfinity(xValue)) return xValue > 0 ? NumOps.One : NumOps.Zero;
        T sigX = Sigmoid(x);
        return NumOps.Add(
            sigX,
            NumOps.Multiply(
                x,
                NumOps.Multiply(
                    sigX,
                    NumOps.Subtract(NumOps.One, sigX)
                )
            )
        );
    }

    /// <summary>
    /// Calculates the derivative of the Swish activation function for each element of an input vector.
    /// </summary>
    /// <param name="input">The input vector at which to calculate the derivative.</param>
    /// <returns>A diagonal matrix containing the derivatives for each input element.</returns>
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
                    double x = Unsafe.Add(ref inRef, i);
                    if (double.IsInfinity(x))
                    {
                        Unsafe.Add(ref outRef, i * stride) = x > 0.0 ? 1.0 : 0.0;
                    }
                    else
                    {
                        double s = 1.0 / (1.0 + Math.Exp(-x));
                        Unsafe.Add(ref outRef, i * stride) = s + x * (s * (1.0 - s));
                    }
                }
            }
            else
            {
                ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cells));
                for (int i = 0; i < n; i++)
                {
                    float xF = Unsafe.Add(ref inRef, i);
                    if (float.IsInfinity(xF))
                    {
                        Unsafe.Add(ref outRef, i * stride) = xF > 0.0f ? 1.0f : 0.0f;
                    }
                    else
                    {
                        double x = xF;
                        double s = 1.0 / (1.0 + Math.Exp(-x));
                        Unsafe.Add(ref outRef, i * stride) = (float)(s + x * (s * (1.0 - s)));
                    }
                }
            }

            return jacobian;
        }

        // Diagonal elements are the derivative at each point; off-diagonal elements are zero for
        // element-wise activation functions
        return ElementwiseJacobian(input);
    }

    /// <summary>
    /// Calculates the derivative of the Swish function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A tensor holding sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x)) for each element.</returns>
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
            return ComputeDerivativeDirectCpu(input);
        }

        var engine = Engine;
        var sigmoid = engine.Sigmoid(input);
        var oneMinusSigmoid = engine.TensorAddScalar(engine.TensorNegate(sigmoid), NumOps.One);
        var derivative = engine.TensorAdd(
            sigmoid, engine.TensorMultiply(input, engine.TensorMultiply(sigmoid, oneMinusSigmoid)));
        // At an infinite input the product is inf * (a vanishing or clamped sigmoid term), which is NaN or an
        // infinity; the derivative tends to the sigmoid itself there, as in the scalar overload. Only the
        // infinities are replaced: selecting on "not finite" also replaced NaN with the engine's sigmoid(NaN),
        // which the SIMD float sigmoid returns as 1, so NaN must keep the formula (NaN * anything = NaN).
        return engine.TensorWhere(engine.TensorIsInf(input), sigmoid, derivative);
    }

    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(SwishActivation<T>) && Engine.GetType() == typeof(CpuEngine)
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
                double x = Unsafe.Add(ref inRef, i);
                if (double.IsInfinity(x))
                {
                    Unsafe.Add(ref outRef, i) = x > 0.0 ? 1.0 : 0.0;
                }
                else
                {
                    double s = 1.0 / (1.0 + Math.Exp(-x));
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
                float xF = Unsafe.Add(ref inRef, i);
                if (float.IsInfinity(xF))
                {
                    Unsafe.Add(ref outRef, i) = xF > 0.0f ? 1.0f : 0.0f;
                }
                else
                {
                    double x = xF;
                    double s = 1.0 / (1.0 + Math.Exp(-x));
                    Unsafe.Add(ref outRef, i) = (float)(s + x * s * (1.0 - s));
                }
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the sigmoid function for a scalar value.
    /// </summary>
    /// <param name="x">The input value.</param>
    /// <returns>The sigmoid of x, a value between 0 and 1.</returns>
    private T Sigmoid(T x)
    {
        return NumOps.Divide(
            NumOps.One,
            NumOps.Add(NumOps.One, NumOps.Exp(NumOps.Negate(x)))
        );
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether Swish supports GPU-resident training.
    /// </summary>
    /// <value>True because Swish has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the Swish activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// Swish on GPU: output[i] = input[i] * sigmoid(input[i])
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        backend.Swish(input, output, size);
    }

    #endregion
}
