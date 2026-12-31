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
/// Implements the Gaussian Error Linear Unit (GELU) activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The GELU activation function is a modern activation function used in many 
/// state-of-the-art neural networks, including transformers like BERT and GPT.
/// 
/// Think of GELU as a "smoother" version of ReLU that:
/// - Keeps most positive values (like ReLU does)
/// - Gradually reduces small positive values
/// - Gradually allows some small negative values through
/// - Blocks large negative values (like ReLU does)
/// 
/// GELU can be thought of as multiplying the input by the probability that the input is positive.
/// This creates a smooth curve that transitions naturally between allowing and blocking values,
/// rather than having a sharp cutoff like ReLU.
/// 
/// GELU is widely used in modern language models and has been shown to perform better than
/// older activation functions in many deep learning tasks.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationTask(ActivationTask.TransformerFFN)]
[ActivationProperty(IsMonotonic = false, ZeroPreserving = true, IsBounded = false, Cost = ComputeCost.High)]
[BatchElementwiseActivation]
public class GELUActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    // This class uses the tanh approximation of GELU, identical to the fused
    // ActivationEpilogue GELU kernel (0.5·x·(1+tanh(√(2/π)·(x+0.044715·x³)))).
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.GELU;
        return true;
    }

    /// <summary>
    /// Indicates that this activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>Always returns true as GELU can be applied to scalar values.</returns>
    protected override bool SupportsScalarOperations() => true;

    // Full-precision constants of the tanh approximation, shared by the forward and both derivative overloads.
    // Rounding them (e.g. to 0.797885) makes the derivative disagree with Activate by ~2e-6 relative.
    private const double CubicCoefficient = 0.044715;
    private static readonly double SqrtTwoOverPi = Math.Sqrt(2.0 / Math.PI);
    private static readonly double HalfSqrtTwoOverPi = 0.5 * SqrtTwoOverPi;
    private static readonly double InnerCubicCoefficient = CubicCoefficient * SqrtTwoOverPi;
    private static readonly double SlopeCubicCoefficient = 0.5 * 3.0 * CubicCoefficient * SqrtTwoOverPi;

    /// <summary>
    /// Applies the GELU activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The activated output value using the GELU function.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms an input value using the GELU formula.
    /// 
    /// The GELU function behaves differently based on the input:
    /// - For large positive inputs: the output is approximately equal to the input
    /// - For large negative inputs: the output is approximately zero
    /// - For inputs near zero: there's a smooth transition that allows some negative values
    ///   and slightly reduces some positive values
    /// 
    /// This smooth transition helps neural networks learn more effectively than functions
    /// with sharp transitions (like ReLU).
    /// 
    /// The mathematical formula used is an approximation:
    /// GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/p) * (x + 0.044715 * x³)))
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
        // For large |x|: GELU(x) ≈ x (x > 0) or ≈ 0 (x < 0)
        double xd = Convert.ToDouble(input);
        if (xd > 10.0) return input; // tanh → 1, so 0.5 * x * 2 = x
        if (xd < -10.0) return NumOps.Zero; // tanh → -1, so 0.5 * x * 0 = 0

        T sqrt2OverPi = NumOps.Sqrt(NumOps.FromDouble(2.0 / Math.PI));
        T x3 = NumOps.Multiply(NumOps.Multiply(input, input), input);
        T inner = NumOps.Add(input, NumOps.Multiply(NumOps.FromDouble(0.044715), x3));
        T tanhTerm = NumOps.Add(NumOps.One, MathHelper.Tanh(NumOps.Multiply(sqrt2OverPi, inner)));

        return NumOps.Multiply(NumOps.FromDouble(0.5), NumOps.Multiply(input, tanhTerm));
    }

    /// <summary>
    /// Calculates the derivative of the GELU function for a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The derivative value at the input point.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative measures how much the GELU function's output changes
    /// when its input changes slightly. This is essential for neural network training as it
    /// determines how weights should be adjusted during backpropagation.
    /// 
    /// Key properties of the GELU derivative:
    /// - Always positive for all inputs (unlike ReLU's derivative which is zero for negative inputs)
    /// - Approaches 1 for large positive inputs
    /// - Approaches 0 for large negative inputs
    /// - Has a smooth transition in between
    /// 
    /// This smooth, non-zero derivative helps prevent the "dying ReLU" problem where neurons
    /// can become permanently inactive during training.
    /// 
    /// With c = sqrt(2/π) and a = 0.044715 (the same constants as the forward pass), the formula is:
    /// d/dx GELU(x) = 0.5 * tanh(u) + 0.5 * c * (x + 3a * x³) * sech²(u) + 0.5,  where u = c * (x + a * x³)
    /// 
    /// Where sech²(u) = 1 - tanh²(u). The constants are kept in full double precision so the derivative is
    /// the exact derivative of <see cref="Activate(T)"/>.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // d/dx GELU(x) = 0.5 * tanh(u) + (0.5c * 3a * x^3 + 0.5c * x) * sech^2(u) + 0.5,
        // u = c*a * x^3 + c * x, with c = sqrt(2/pi) and a = 0.044715 in full precision (as in the forward).
        T x2 = NumOps.Multiply(input, input);
        T x3 = NumOps.Multiply(x2, input);

        T term1 = NumOps.Add(
            NumOps.Multiply(NumOps.FromDouble(InnerCubicCoefficient), x3),
            NumOps.Multiply(NumOps.FromDouble(SqrtTwoOverPi), input)
        );

        T term2 = NumOps.Add(
            NumOps.Multiply(NumOps.FromDouble(SlopeCubicCoefficient), x3),
            NumOps.Multiply(NumOps.FromDouble(HalfSqrtTwoOverPi), input)
        );

        T tanhTerm = MathHelper.Tanh(term1);
        T sech2Term = NumOps.Subtract(NumOps.One, NumOps.Multiply(tanhTerm, tanhTerm));

        return NumOps.Add(
            NumOps.Add(
                NumOps.Multiply(NumOps.FromDouble(0.5), tanhTerm),
                NumOps.Multiply(term2, sech2Term)
            ),
            NumOps.FromDouble(0.5)
        );
    }

    internal override bool TryActivateVectorDirectCpu(Vector<T> input, out Vector<T> result)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            int n = input.Length;
            result = new Vector<T>(n);
            var inSpan = input.AsSpan();
            var outSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
                for (int i = 0; i < n; i++)
                {
                    double x = Unsafe.Add(ref inRef, i);
                    if (x > 10.0)
                    {
                        Unsafe.Add(ref outRef, i) = x;
                    }
                    else if (x < -10.0)
                    {
                        Unsafe.Add(ref outRef, i) = 0.0;
                    }
                    else
                    {
                        double x3 = x * x * x;
                        double inner = x + CubicCoefficient * x3;
                        Unsafe.Add(ref outRef, i) = 0.5 * x * (1.0 + Math.Tanh(SqrtTwoOverPi * inner));
                    }
                }
            }
            else
            {
                ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
                float sqrt2OverPi = (float)SqrtTwoOverPi;
                const float cubic = (float)CubicCoefficient;
                for (int i = 0; i < n; i++)
                {
                    float x = Unsafe.Add(ref inRef, i);
                    if (x > 10.0f)
                    {
                        Unsafe.Add(ref outRef, i) = x;
                    }
                    else if (x < -10.0f)
                    {
                        Unsafe.Add(ref outRef, i) = 0.0f;
                    }
                    else
                    {
                        float x3 = x * x * x;
                        float inner = x + cubic * x3;
                        Unsafe.Add(ref outRef, i) = 0.5f * x * (1.0f + (float)Math.Tanh(sqrt2OverPi * inner));
                    }
                }
            }

            return true;
        }

        result = input;
        return false;
    }

    internal override bool TryDerivativeVectorDirectCpu(Vector<T> input, out Matrix<T> result)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            int n = input.Length;
            result = new Matrix<T>(n, n);
            var inSpan = input.AsSpan();
            var cells = result.AsWritableSpan();
            int stride = n + 1;
            if (typeof(T) == typeof(double))
            {
                ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cells));
                for (int i = 0; i < n; i++)
                {
                    double x = Unsafe.Add(ref inRef, i);
                    double x3 = x * x * x;
                    double term1 = InnerCubicCoefficient * x3 + SqrtTwoOverPi * x;
                    double term2 = SlopeCubicCoefficient * x3 + HalfSqrtTwoOverPi * x;
                    double tanhTerm = Math.Tanh(term1);
                    double sech2 = 1.0 - tanhTerm * tanhTerm;
                    Unsafe.Add(ref outRef, i * stride) = 0.5 * tanhTerm + term2 * sech2 + 0.5;
                }
            }
            else
            {
                ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cells));
                float innerCubic = (float)InnerCubicCoefficient;
                float sqrtTwoOverPi = (float)SqrtTwoOverPi;
                float slopeCubic = (float)SlopeCubicCoefficient;
                float halfSqrtTwoOverPi = (float)HalfSqrtTwoOverPi;
                for (int i = 0; i < n; i++)
                {
                    float x = Unsafe.Add(ref inRef, i);
                    float x3 = x * x * x;
                    float term1 = innerCubic * x3 + sqrtTwoOverPi * x;
                    float term2 = slopeCubic * x3 + halfSqrtTwoOverPi * x;
                    float tanhTerm = (float)Math.Tanh(term1);
                    float sech2 = 1f - tanhTerm * tanhTerm;
                    Unsafe.Add(ref outRef, i * stride) = 0.5f * tanhTerm + term2 * sech2 + 0.5f;
                }
            }

            return true;
        }

        result = null!;
        return false;
    }

    /// <summary>
    /// Applies the GELU activation function to each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to activate.</param>
    /// <returns>A new tensor with the GELU function applied to each element.</returns>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        return Engine.GELU(input);
    }

    /// <summary>
    /// Calculates the derivative of the GELU function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A new tensor containing the derivatives of the GELU function for each input element.</returns>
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

        // Same full-precision form as the scalar Derivative(T).
        var engine = Engine;
        var x3 = engine.TensorMultiply(engine.TensorMultiply(input, input), input);

        var term1 = engine.TensorAdd(
            engine.TensorMultiplyScalar(x3, NumOps.FromDouble(InnerCubicCoefficient)),
            engine.TensorMultiplyScalar(input, NumOps.FromDouble(SqrtTwoOverPi)));

        var term2 = engine.TensorAdd(
            engine.TensorMultiplyScalar(x3, NumOps.FromDouble(SlopeCubicCoefficient)),
            engine.TensorMultiplyScalar(input, NumOps.FromDouble(HalfSqrtTwoOverPi)));

        var tanhTerm = engine.Tanh(term1);
        var sech2Term = engine.TensorAddScalar(
            engine.TensorNegate(engine.TensorMultiply(tanhTerm, tanhTerm)), NumOps.One);

        return engine.TensorAddScalar(
            engine.TensorAdd(
                engine.TensorMultiplyScalar(tanhTerm, NumOps.FromDouble(0.5)),
                engine.TensorMultiply(term2, sech2Term)),
            NumOps.FromDouble(0.5));
    }

    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(GELUActivation<T>) && Engine.GetType() == typeof(CpuEngine)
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
                double x3 = x * x * x;
                double term1 = InnerCubicCoefficient * x3 + SqrtTwoOverPi * x;
                double term2 = SlopeCubicCoefficient * x3 + HalfSqrtTwoOverPi * x;
                double tanhTerm = Math.Tanh(term1);
                double sech2 = 1.0 - tanhTerm * tanhTerm;
                Unsafe.Add(ref outRef, i) = 0.5 * tanhTerm + term2 * sech2 + 0.5;
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            // In float, as the scalar Derivative(T) evaluates it: x^3 overflows past |x| ~ 7e12, and the
            // resulting infinity times a zero sech^2 is NaN there too.
            float innerCubic = (float)InnerCubicCoefficient;
            float sqrtTwoOverPi = (float)SqrtTwoOverPi;
            float slopeCubic = (float)SlopeCubicCoefficient;
            float halfSqrtTwoOverPi = (float)HalfSqrtTwoOverPi;
            for (int i = 0; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                float x3 = x * x * x;
                float term1 = innerCubic * x3 + sqrtTwoOverPi * x;
                float term2 = slopeCubic * x3 + halfSqrtTwoOverPi * x;
                float tanhTerm = (float)Math.Tanh(term1);
                float sech2 = 1f - tanhTerm * tanhTerm;
                Unsafe.Add(ref outRef, i) = 0.5f * tanhTerm + term2 * sech2 + 0.5f;
            }
        }

        return output;
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether GELU supports GPU-resident training.
    /// </summary>
    /// <value>True because GELU has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the GELU activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// GELU on GPU: output[i] = 0.5 * input[i] * (1 + tanh(sqrt(2/pi) * (input[i] + 0.044715 * input[i]^3)))
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        backend.Gelu(input, output, size);
    }

    #endregion
}
