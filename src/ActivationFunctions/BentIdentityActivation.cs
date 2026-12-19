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
/// Implements the Bent Identity activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Bent Identity activation function is a smoother alternative to the ReLU function.
/// It behaves similarly to a linear function for positive inputs but has a gentle curve for negative inputs.
/// This helps prevent the "dying neuron" problem that can occur with ReLU, where neurons can get stuck
/// outputting zero.
/// 
/// The mathematical formula is: f(x) = ((sqrt(x² + 1) - 1) / 2) + x
/// 
/// Key properties:
/// - Always produces a non-zero gradient, helping with training
/// - Approximates linear behavior for large positive values
/// - Provides a smooth transition around zero
/// - Has no upper or lower bounds (unlike sigmoid or tanh)
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = false, Cost = ComputeCost.Medium)]
[BatchElementwiseActivation]
public class BentIdentityActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.BentIdentity;
        return true;
    }

    /// <summary>
    /// Indicates that this activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>Always returns true as Bent Identity can be applied to scalar values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the Bent Identity activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The activated output value using the Bent Identity function.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms an input value using the formula:
    /// f(x) = ((sqrt(x² + 1) - 1) / 2) + x
    /// 
    /// The function adds a non-linear component to the identity function (x),
    /// making it bend slightly while maintaining good gradient properties.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // f(x) = (sqrt(x^2 + 1) - 1) / 2 + x
        T squarePlusOne = NumOps.Add(NumOps.Multiply(input, input), NumOps.One);
        T sqrtTerm = NumOps.Sqrt(squarePlusOne);
        T firstTerm = NumOps.Multiply(NumOps.FromDouble(0.5), NumOps.Subtract(sqrtTerm, NumOps.One));

        return NumOps.Add(firstTerm, input);
    }

    /// <summary>
    /// Applies BentIdentity to a tensor via engine primitives so the gradient tape
    /// records every step of <c>(sqrt(x² + 1) - 1) / 2 + x</c>. Overrides the scalar
    /// element-by-element default which bypasses the tape entirely.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (GetType() == typeof(BentIdentityActivation<T>) && Engine.GetType() == typeof(CpuEngine)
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

        var squared = Engine.TensorMultiply(input, input);
        var plusOne = Engine.TensorAddScalar(squared, NumOps.One);
        var sqrt = Engine.TensorSqrt(plusOne);
        var minusOne = Engine.TensorSubtractScalar(sqrt, NumOps.One);
        var halved = Engine.TensorMultiplyScalar(minusOne, NumOps.FromDouble(0.5));
        return Engine.TensorAdd(halved, input);
    }

    private static Tensor<T> ComputeActivateDirectCpu(Tensor<T> input)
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
                Unsafe.Add(ref outRef, i) = 0.5 * (Math.Sqrt(x * x + 1.0) - 1.0) + x;
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = (float)(0.5 * (Math.Sqrt(x * x + 1.0) - 1.0) + x);
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the derivative of the Bent Identity function for a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The derivative value at the input point.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative measures how much the Bent Identity function's output changes
    /// when its input changes slightly. This is used during neural network training to determine
    /// how to adjust weights.
    /// 
    /// The derivative formula is: f'(x) = x / (2 * sqrt(x² + 1)) + 1
    /// 
    /// An important property is that this derivative is always greater than 1, which helps prevent
    /// the vanishing gradient problem during training.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // f'(x) = x / (2 * sqrt(x^2 + 1)) + 1
        T squarePlusOne = NumOps.Add(NumOps.Multiply(input, input), NumOps.One);
        T sqrtTerm = NumOps.Sqrt(squarePlusOne);
        T firstTerm = NumOps.Divide(input, NumOps.Multiply(NumOps.FromDouble(2), sqrtTerm));

        return NumOps.Add(firstTerm, NumOps.One);
    }

}
