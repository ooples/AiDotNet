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
/// Implements the Continuously Differentiable Exponential Linear Unit (CELU) activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The CELU activation function is an improved version of the popular ReLU function.
/// While ReLU simply turns negative values to zero (which can cause "dead neurons"), CELU replaces
/// negative values with a smooth exponential curve that approaches a negative limit.
/// 
/// Key benefits of CELU:
/// - For positive inputs, it behaves exactly like ReLU (returns the input value)
/// - For negative inputs, it returns a negative value that smoothly approaches -a
/// - This smooth transition helps prevent "dead neurons" during training
/// - The a parameter controls how quickly the function approaches its negative limit
/// 
/// CELU is particularly useful in deep neural networks where maintaining gradient flow
/// through all neurons is important for effective learning.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = false, Cost = ComputeCost.Medium)]
[BatchElementwiseActivation]
public class CELUActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// The alpha parameter that controls the negative saturation value of the function.
    /// </summary>
    private readonly T _alpha;

    /// <summary>The scale of the negative part.</summary>
    internal T Alpha => _alpha;

    /// <summary>
    /// Initializes a new instance of the CELUActivation class with the specified alpha parameter.
    /// </summary>
    /// <param name="alpha">The alpha parameter that controls the negative saturation value. Default is 1.0.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The alpha parameter determines how steeply the function curves for negative inputs
    /// and what negative value it will approach as inputs become more negative.
    /// 
    /// - A larger alpha (e.g., 2.0) means the function can reach more negative values
    /// - A smaller alpha (e.g., 0.5) limits the function to less negative values
    /// 
    /// The default value of 1.0 works well for most applications, but you might adjust it if:
    /// - Your network is learning too slowly (try increasing alpha)
    /// - Your network is becoming unstable during training (try decreasing alpha)
    /// </para>
    /// </remarks>
    public CELUActivation(double alpha = 1.0)
    {
        _alpha = NumOps.FromDouble(alpha);
    }

    /// <summary>
    /// Indicates that this activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>Always returns true as CELU can be applied to scalar values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the CELU activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The activated output value using the CELU function.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms an input value using the formula:
    /// f(x) = max(0, x) + min(0, a * (exp(x/a) - 1))
    /// 
    /// In simpler terms:
    /// - For positive inputs (x = 0): the output is just x (like ReLU)
    /// - For negative inputs (x &lt; 0): the output follows a smooth curve that approaches -a
    /// 
    /// This combination gives CELU the benefits of ReLU for positive values while avoiding
    /// the "dead neuron" problem for negative values.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // CELU: max(0, x) + min(0, a * (exp(x/a) - 1))
        T expTerm = NumOps.Subtract(NumOps.Exp(NumOps.Divide(input, _alpha)), NumOps.One);
        T negativepart = NumOps.Multiply(_alpha, expTerm);

        return NumOps.Add(
            MathHelper.Max(NumOps.Zero, input),
            MathHelper.Min(NumOps.Zero, negativepart)
        );
    }

    /// <summary>
    /// Applies CELU to a tensor via engine primitives so the gradient tape records
    /// every step. Decomposes as <c>ReLU(x) - α * ReLU(1 - exp(x/α))</c>:
    /// for x ≥ 0, <c>exp(x/α) ≥ 1</c> so the right term zeroes out and the result is
    /// just <c>x</c>; for x &lt; 0, <c>ReLU(x) = 0</c> and the right term becomes
    /// <c>α*(1 - exp(x/α))</c>, giving the negative branch <c>α*(exp(x/α) - 1)</c>.
    /// </summary>
    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(CELUActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    public override Tensor<T> Activate(Tensor<T> input)
    {
        double alpha = NumOps.ToDouble(_alpha);
        if (alpha > 0.0
            && CanUseDirectCpu()
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeActivateDirectCpu(input, alpha);
        }

        var invAlpha = NumOps.Divide(NumOps.One, _alpha);
        var scaled = Engine.TensorMultiplyScalar(input, invAlpha);            // x / α
        var expScaled = Engine.TensorExp(scaled);                             // exp(x/α)
        var negExp = Engine.TensorNegate(expScaled);
        var oneMinus = Engine.TensorAddScalar(negExp, NumOps.One);            // 1 - exp(x/α)
        var reluOneMinus = Engine.ReLU(oneMinus);                             // ReLU(1 - exp(x/α))
        var negAlphaTerm = Engine.TensorMultiplyScalar(reluOneMinus, _alpha); // α * ReLU(1 - exp(x/α))
        var reluX = Engine.ReLU(input);
        return Engine.TensorSubtract(reluX, negAlphaTerm);
    }

    internal override bool TryActivateVectorDirectCpu(Vector<T> input, out Vector<T> result)
    {
        double alpha = NumOps.ToDouble(_alpha);
        if (alpha > 0.0 && input.Length > 0 && CanUseDirectCpu())
        {
            result = new Vector<T>(input.Length);
            ComputeActivateSpanDirectCpu(input.AsSpan(), result.AsWritableSpan(), alpha);
            return true;
        }

        result = input;
        return false;
    }

    private static Tensor<T> ComputeActivateDirectCpu(Tensor<T> input, double alpha)
    {
        var output = TensorAllocator.RentUninitialized<T>(input._shape);
        ComputeActivateSpanDirectCpu(input.AsSpan(), output.AsWritableSpan(), alpha);
        return output;
    }

    private static void ComputeActivateSpanDirectCpu(ReadOnlySpan<T> inSpan, Span<T> outSpan, double alpha)
    {
        int n = inSpan.Length;
        double invAlpha = 1.0 / alpha;
        bool useDirectDiv = double.IsInfinity(invAlpha);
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
                    if (System.Numerics.Vector.GreaterThanOrEqualAll(vx, vZero))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vx);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            double x = Unsafe.Add(ref inRef, i + j);
                            Unsafe.Add(ref outRef, i + j) = x >= 0.0 ? x : alpha * (Math.Exp(useDirectDiv ? x / alpha : x * invAlpha) - 1.0);
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x >= 0.0 ? x : alpha * (Math.Exp(useDirectDiv ? x / alpha : x * invAlpha) - 1.0);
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
                var vZero = System.Numerics.Vector<float>.Zero;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    if (System.Numerics.Vector.GreaterThanOrEqualAll(vx, vZero))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vx);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            float x = Unsafe.Add(ref inRef, i + j);
                            Unsafe.Add(ref outRef, i + j) = x >= 0.0f ? x : (float)(alpha * (Math.Exp(useDirectDiv ? x / alpha : x * invAlpha) - 1.0));
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x >= 0.0f ? x : (float)(alpha * (Math.Exp(useDirectDiv ? x / alpha : x * invAlpha) - 1.0));
            }
        }
    }

    /// <summary>
    /// Calculates the derivative of the CELU function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A new tensor containing 1 where x &gt;= 0 and exp(x / alpha) otherwise.</returns>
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
            return ComputeDerivativeDirectCpu(input, NumOps.ToDouble(_alpha));
        }

        return base.Derivative(input);
    }

    private static Tensor<T> ComputeDerivativeDirectCpu(Tensor<T> input, double alpha)
    {
        int n = input.Length;
        double invAlpha = 1.0 / alpha;
        bool useDirectDiv = double.IsInfinity(invAlpha);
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
                    if (System.Numerics.Vector.GreaterThanOrEqualAll(vx, vZero))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vOne);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            double x = Unsafe.Add(ref inRef, i + j);
                            Unsafe.Add(ref outRef, i + j) = x >= 0.0 ? 1.0 : Math.Exp(useDirectDiv ? x / alpha : x * invAlpha);
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x >= 0.0 ? 1.0 : Math.Exp(useDirectDiv ? x / alpha : x * invAlpha);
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
                var vZero = System.Numerics.Vector<float>.Zero;
                var vOne = System.Numerics.Vector<float>.One;
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    if (System.Numerics.Vector.GreaterThanOrEqualAll(vx, vZero))
                    {
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vOne);
                    }
                    else
                    {
                        for (int j = 0; j < vecCount; j++)
                        {
                            float x = Unsafe.Add(ref inRef, i + j);
                            Unsafe.Add(ref outRef, i + j) = x >= 0.0f ? 1.0f : (float)Math.Exp(useDirectDiv ? x / alpha : x * invAlpha);
                        }
                    }
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x >= 0.0f ? 1.0f : (float)Math.Exp(useDirectDiv ? x / alpha : x * invAlpha);
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the derivative of the CELU function for a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The derivative value at the input point.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative measures how much the CELU function's output changes
    /// when its input changes slightly. This is used during neural network training to determine
    /// how to adjust weights.
    /// 
    /// The derivative of CELU has these properties:
    /// - For positive inputs (x = 0): the derivative is 1 (constant slope)
    /// - For negative inputs (x &lt; 0): the derivative is exp(x/a) (gradually decreasing)
    /// 
    /// Unlike ReLU, the derivative is never exactly zero, which helps prevent neurons from
    /// becoming completely inactive ("dead") during training.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // Derivative of CELU:
        // 1 if x >= 0
        // exp(x/a) if x < 0
        if (NumOps.GreaterThanOrEquals(input, NumOps.Zero))
        {
            return NumOps.One;
        }
        else
        {
            return NumOps.Exp(NumOps.Divide(input, _alpha));
        }
    }

}
