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
/// Implements the Inverse Square Root Unit (ISRU) activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The ISRU (Inverse Square Root Unit) activation function is designed to:
/// 
/// - Keep the output values bounded (they never grow too large)
/// - Preserve the sign of the input (positive inputs give positive outputs, negative inputs give negative outputs)
/// - Allow gradients to flow more easily during training compared to some other functions
/// 
/// The function looks like an "S" shape that's been stretched horizontally, similar to tanh but with 
/// different mathematical properties. It approaches +1 for large positive inputs and -1 for large negative inputs,
/// but never quite reaches these values.
/// 
/// The a (alpha) parameter controls how quickly the function "saturates" (flattens out):
/// - Smaller a values make the function change more gradually
/// - Larger a values make the function change more abruptly
/// 
/// ISRU is useful in neural networks where you want bounded outputs but need to avoid the vanishing 
/// gradient problem that affects some other activation functions.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = true, Cost = ComputeCost.Medium)]
[BatchElementwiseActivation]
public class ISRUActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// The alpha parameter that controls the shape of the ISRU function.
    /// </summary>
    private readonly T _alpha;

    /// <summary>The coefficient of the squared input.</summary>
    internal T Alpha => _alpha;

    /// <summary>
    /// Initializes a new instance of the ISRU activation function with the specified alpha parameter.
    /// </summary>
    /// <param name="alpha">
    /// Controls how quickly the function saturates (approaches its asymptotic values).
    /// Default value is 1.0.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The alpha parameter determines the "steepness" of the ISRU function:
    /// 
    /// - With alpha = 1.0 (default), you get the standard ISRU behavior
    /// - With smaller alpha values (e.g., 0.5), the function changes more gradually
    /// - With larger alpha values (e.g., 2.0), the function changes more abruptly
    /// 
    /// You can think of alpha as controlling how "aggressive" the function is in squashing values.
    /// In most cases, the default value works well, but you might adjust it if you find your
    /// neural network is learning too slowly or too erratically.
    /// </para>
    /// </remarks>
    public ISRUActivation(double alpha = 1.0)
    {
        _alpha = NumOps.FromDouble(alpha);
    }

    /// <summary>
    /// Indicates whether this activation function can operate on individual scalar values.
    /// </summary>
    /// <returns>Always returns true as the ISRU function can be applied to individual values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the ISRU activation function to a single value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The transformed value after applying the ISRU function.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms an input value using the formula:
    /// 
    /// f(x) = x / sqrt(1 + a·x²)
    /// 
    /// This creates a smooth curve that:
    /// - For small inputs, behaves almost like the identity function (output ˜ input)
    /// - For large positive inputs, approaches but never exceeds +1
    /// - For large negative inputs, approaches but never exceeds -1
    /// 
    /// For example, with the default a = 1:
    /// - Input of 0 ? Output of 0
    /// - Input of 1 ? Output of about 0.707
    /// - Input of 10 ? Output of about 0.995
    /// - Input of -5 ? Output of about -0.981
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // f(x) = x / sqrt(1 + ax^2)
        T squaredInput = NumOps.Multiply(input, input);
        T alphaSquaredInput = NumOps.Multiply(_alpha, squaredInput);
        T denominator = NumOps.Sqrt(NumOps.Add(NumOps.One, alphaSquaredInput));

        return NumOps.Divide(input, denominator);
    }

    /// <summary>
    /// Applies ISRU to a tensor via engine primitives so the gradient tape records
    /// every step of <c>x / sqrt(1 + αx²)</c>. Overrides the scalar element-by-element
    /// default which bypasses the tape.
    /// </summary>
    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(ISRUActivation<T>) && Engine.GetType() == typeof(CpuEngine)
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
            return ComputeActivateDirectCpu(input, NumOps.ToDouble(_alpha));
        }

        var squared = Engine.TensorMultiply(input, input);
        var alphaSquared = Engine.TensorMultiplyScalar(squared, _alpha);
        var onePlus = Engine.TensorAddScalar(alphaSquared, NumOps.One);
        var sqrt = Engine.TensorSqrt(onePlus);
        return Engine.TensorDivide(input, sqrt);
    }

    internal override bool TryActivateVectorDirectCpu(Vector<T> input, out Vector<T> result)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            result = new Vector<T>(input.Length);
            ComputeActivateSpanDirectCpu(input.AsSpan(), result.AsWritableSpan(), NumOps.ToDouble(_alpha));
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
                var vAlpha = new System.Numerics.Vector<double>(alpha);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    var vr = vx / System.Numerics.Vector.SquareRoot(vOne + vAlpha * vx * vx);
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x / Math.Sqrt(1.0 + alpha * x * x);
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
                var vOne = System.Numerics.Vector<double>.One;
                var vAlpha = new System.Numerics.Vector<double>(alpha);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    System.Numerics.Vector.Widen(vx, out var vxLo, out var vxHi);
                    var vrLo = vxLo / System.Numerics.Vector.SquareRoot(vOne + vAlpha * vxLo * vxLo);
                    var vrHi = vxHi / System.Numerics.Vector.SquareRoot(vOne + vAlpha * vxHi * vxHi);
                    var vr = System.Numerics.Vector.Narrow(vrLo, vrHi);
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = (float)(x / Math.Sqrt(1.0 + alpha * x * x));
            }
        }
    }

    /// <summary>
    /// Calculates the derivative of the ISRU function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A new tensor containing (1 + alpha * x^2)^(-3/2) for each element.</returns>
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
                var vAlpha = new System.Numerics.Vector<double>(alpha);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    var b = vOne + vAlpha * vx * vx;
                    var vr = vOne / (b * System.Numerics.Vector.SquareRoot(b));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                double b = 1.0 + alpha * x * x;
                Unsafe.Add(ref outRef, i) = 1.0 / (b * Math.Sqrt(b));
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
                var vOne = System.Numerics.Vector<float>.One;
                var vAlpha = new System.Numerics.Vector<float>(alphaF);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    var b = vOne + vAlpha * vx * vx;
                    var vr = vOne / (b * System.Numerics.Vector.SquareRoot(b));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                double b = 1.0 + alpha * x * x;
                Unsafe.Add(ref outRef, i) = (float)(1.0 / (b * Math.Sqrt(b)));
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the derivative (gradient) of the ISRU function for a single value.
    /// </summary>
    /// <param name="input">The input value at which to calculate the derivative.</param>
    /// <returns>The derivative value at the specified input point.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how much the output changes when we slightly change the input.
    /// This information is crucial during neural network training.
    /// 
    /// For the ISRU function, the derivative is calculated using:
    /// 
    /// f'(x) = (1 + a·x²)^(-3/2)
    /// 
    /// Key properties of this derivative:
    /// - It's always positive (meaning the function always increases as input increases)
    /// - It's highest at x = 0 (equals 1.0)
    /// - It gradually decreases as |x| increases (approaches 0 for very large or very small inputs)
    /// 
    /// This behavior helps prevent the "vanishing gradient problem" that can occur with some
    /// other activation functions, making ISRU useful for deep neural networks.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // f'(x) = (1 + ax^2)^(-3/2)
        T squaredInput = NumOps.Multiply(input, input);
        T alphaSquaredInput = NumOps.Multiply(_alpha, squaredInput);
        T baseValue = NumOps.Add(NumOps.One, alphaSquaredInput);
        T exponent = NumOps.FromDouble(-1.5);

        return NumOps.Power(baseValue, exponent);
    }

}
