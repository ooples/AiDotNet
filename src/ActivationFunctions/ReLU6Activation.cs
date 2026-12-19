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
/// Implements the ReLU6 (Rectified Linear Unit capped at 6) activation function.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ReLU6 is a variant of the ReLU activation function that clips the output at 6.
/// It is defined as: f(x) = min(max(0, x), 6)
/// </para>
/// <para>
/// <b>For Beginners:</b> ReLU6 works like regular ReLU but adds an upper limit of 6.
///
/// While ReLU allows any positive value to pass through unchanged, ReLU6 caps the output at 6:
/// - Negative inputs become 0 (same as ReLU)
/// - Values between 0 and 6 pass through unchanged
/// - Values above 6 are capped at 6
///
/// This is particularly useful in mobile neural networks (like MobileNet) because:
/// - It prevents activations from becoming too large, improving numerical stability
/// - It works well with low-precision arithmetic (like 8-bit integers) on mobile devices
/// - It helps the network learn more robust features by limiting extreme activations
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = true, BoundLower = 0.0, BoundUpper = 6.0, IsDifferentiable = false, Cost = ComputeCost.Low)]
[BatchElementwiseActivation]
public class ReLU6Activation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.ReLU6;
        return true;
    }

    private readonly T _six;

    /// <summary>
    /// Initializes a new instance of the <see cref="ReLU6Activation{T}"/> class.
    /// </summary>
    public ReLU6Activation()
    {
        _six = NumOps.FromDouble(6.0);
    }

    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    /// <returns>Always returns true as ReLU6 supports scalar operations.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the ReLU6 activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value to activate.</param>
    /// <returns>min(max(0, input), 6)</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method takes a single number and:
    /// - Returns 0 if it's negative
    /// - Returns the number unchanged if it's between 0 and 6
    /// - Returns 6 if it's greater than 6
    /// </remarks>
    public override T Activate(T input)
    {
        return MathHelper.Min(_six, MathHelper.Max(NumOps.Zero, input));
    }

    /// <summary>
    /// Calculates the derivative of the ReLU6 function for a single input value.
    /// </summary>
    /// <param name="input">The input value to calculate the derivative for.</param>
    /// <returns>1 if 0 &lt; input &lt; 6, otherwise 0.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> The derivative tells us how much the output changes when we slightly change the input.
    /// For ReLU6:
    /// - The derivative is 1 for inputs between 0 and 6 (output changes at the same rate as input)
    /// - The derivative is 0 for inputs outside this range (output doesn't change)
    /// </remarks>
    public override T Derivative(T input)
    {
        bool inRange = NumOps.GreaterThan(input, NumOps.Zero) && NumOps.LessThan(input, _six);
        return inRange ? NumOps.One : NumOps.Zero;
    }

    /// <summary>
    /// Applies the ReLU6 activation function to each element in a vector.
    /// </summary>
    /// <param name="input">The input vector to activate.</param>
    /// <returns>A new vector with the ReLU6 function applied to each element.</returns>
    public override Vector<T> Activate(Vector<T> input)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            int n = input.Length;
            var inSpan = input.AsSpan();
            if (typeof(T) == typeof(double))
            {
                var arr = new double[n];
                ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
                ref double outRef = ref MemoryMarshal.GetReference(arr.AsSpan());
                for (int i = 0; i < n; i++)
                {
                    double x = Unsafe.Add(ref inRef, i);
                    Unsafe.Add(ref outRef, i) = x <= 0.0 ? 0.0 : (x >= 6.0 ? 6.0 : x);
                }

                return new Vector<T>(Unsafe.As<double[], T[]>(ref arr));
            }
            else
            {
                var arr = new float[n];
                ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
                ref float outRef = ref MemoryMarshal.GetReference(arr.AsSpan());
                for (int i = 0; i < n; i++)
                {
                    float x = Unsafe.Add(ref inRef, i);
                    Unsafe.Add(ref outRef, i) = x <= 0.0f ? 0.0f : (x >= 6.0f ? 6.0f : x);
                }

                return new Vector<T>(Unsafe.As<float[], T[]>(ref arr));
            }
        }

        return input.Transform(x => MathHelper.Min(_six, MathHelper.Max(NumOps.Zero, x)));
    }

    /// <summary>
    /// Calculates the Jacobian matrix of the ReLU6 function for a vector input.
    /// </summary>
    /// <param name="input">The input vector to calculate the derivative for.</param>
    /// <returns>A diagonal matrix where each diagonal element is the derivative of ReLU6 for the corresponding input element.</returns>
    public override Matrix<T> Derivative(Vector<T> input)
    {
        return ElementwiseJacobian(input);
    }

    /// <summary>
    /// Applies the ReLU6 activation function to each element in a tensor through the engine's ReLU6 op, which the
    /// gradient tape records with its own backward (gradient 1 where 0 &lt; x &lt; 6, as PyTorch's ReLU6). It was
    /// composed as <c>ReLU(x) - ReLU(x - 6)</c>: four full passes and three intermediate tensors per activation, about
    /// a quarter of a MobileNetV2 predict on the CPU.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        return Engine.TensorReLU6(input);
    }

    /// <summary>
    /// Calculates the derivative of the ReLU6 function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A new tensor containing the derivatives of the ReLU6 function for each input element.</returns>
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

        // 1 where 0 < x < 6, 0 elsewhere: the product of the two 0/1 comparison masks
        var engine = Engine;
        return engine.TensorMultiply(
            engine.TensorGreaterThan(input, NumOps.Zero), engine.TensorLessThan(input, _six));
    }

    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(ReLU6Activation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static Tensor<T> ComputeDerivativeDirectCpu(Tensor<T> input)
    {
        int n = input.Length;
        var output = TensorAllocator.Rent<T>(input._shape);
        var inSpan = input.AsSpan();
        var outSpan = output.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = (x > 0.0 && x < 6.0) ? 1.0 : 0.0;
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = (x > 0.0f && x < 6.0f) ? 1.0f : 0.0f;
            }
        }

        return output;
    }

}
