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
/// Implements the Hard Sigmoid activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Hard Sigmoid is a simplified version of the standard Sigmoid function.
/// 
/// While the regular Sigmoid creates an S-shaped curve that smoothly transitions from 0 to 1,
/// the Hard Sigmoid uses straight lines to approximate this curve, making it:
/// 
/// 1. Computationally faster (uses simple math operations instead of exponentials)
/// 2. Less smooth but still useful for many neural network applications
/// 
/// The function works like this:
/// - If input = -1: output = 0
/// - If input = 1: output = 1
/// - If -1 &lt; input &lt; 1: output = (input + 1) / 2
/// 
/// This creates a straight line between (-1, 0) and (1, 1), with values clamped to the range [0, 1].
/// 
/// Hard Sigmoid is often used in mobile or embedded applications where computational
/// efficiency is important, or in certain types of recurrent neural networks.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.Gate)]
[ActivationTask(ActivationTask.RecurrentGating)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = false, IsBounded = true, IsDifferentiable = false, Cost = ComputeCost.Low)]
[BatchElementwiseActivation]
public class HardSigmoidActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// Indicates whether this activation function can operate on individual scalar values.
    /// </summary>
    /// <returns>Always returns true as Hard Sigmoid can be applied to individual values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the Hard Sigmoid activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value to transform.</param>
    /// <returns>The transformed value, constrained between 0 and 1.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms any input number into a value between 0 and 1:
    /// 
    /// 1. It adds 1 to the input
    /// 2. It multiplies the result by 0.5
    /// 3. It ensures the final value is between 0 and 1
    /// 
    /// For example:
    /// - If input = -2, output = 0
    /// - If input = 0, output = 0.5
    /// - If input = 2, output = 1
    /// 
    /// This creates a function that "squashes" any input into the range [0, 1],
    /// which is useful for representing probabilities or normalized values.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // Hard Sigmoid: max(0, min(1, (x + 1) / 2))
        T shifted = NumOps.Add(input, NumOps.One);
        T scaled = NumOps.Multiply(shifted, NumOps.FromDouble(0.5));
        T clamped = MathHelper.Max(NumOps.Zero, MathHelper.Min(NumOps.One, scaled));

        return clamped;
    }

    /// <summary>
    /// Applies HardSigmoid to a tensor via engine primitives so the gradient tape
    /// records every step. Decomposes <c>clip(0.5x + 0.5, 0, 1)</c> as
    /// <c>ReLU(0.5x + 0.5) - ReLU(0.5x - 0.5)</c>, which evaluates to the same
    /// piecewise-linear function while keeping every op on the tape.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (GetType() == typeof(HardSigmoidActivation<T>) && Engine.GetType() == typeof(CpuEngine)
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

        var half = NumOps.FromDouble(0.5);
        var scaled = Engine.TensorMultiplyScalar(input, half);                          // 0.5x
        var shiftedUp = Engine.TensorAddScalar(scaled, half);                           // 0.5x + 0.5
        var shiftedDown = Engine.TensorSubtractScalar(scaled, half);                    // 0.5x - 0.5
        var leftPiece = Engine.ReLU(shiftedUp);
        var rightPiece = Engine.ReLU(shiftedDown);
        return Engine.TensorSubtract(leftPiece, rightPiece);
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
                double v = 0.5 * Unsafe.Add(ref inRef, i) + 0.5;
                Unsafe.Add(ref outRef, i) = v <= 0.0 ? 0.0 : (v >= 1.0 ? 1.0 : v);
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                float v = 0.5f * Unsafe.Add(ref inRef, i) + 0.5f;
                Unsafe.Add(ref outRef, i) = v <= 0.0f ? 0.0f : (v >= 1.0f ? 1.0f : v);
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the derivative of the Hard Sigmoid function for a given input value.
    /// </summary>
    /// <param name="input">The input value at which to calculate the derivative.</param>
    /// <returns>The derivative value (0.5 if input is between -1 and 1, otherwise 0).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how much the output changes when the input changes slightly.
    /// 
    /// For Hard Sigmoid:
    /// - If input is between -1 and 1: derivative = 0.5 (the slope of the line)
    /// - Otherwise: derivative = 0 (flat regions have no change)
    /// 
    /// This information is crucial during neural network training, as it determines:
    /// - How much to adjust weights during backpropagation
    /// - Which neurons are actively learning (those with non-zero derivatives)
    /// 
    /// The Hard Sigmoid's derivative is simpler than regular Sigmoid's, making
    /// calculations faster during training.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // Derivative of Hard Sigmoid:
        // 0.5 if -1 < x < 1
        // 0 otherwise
        T minBound = NumOps.FromDouble(-1);
        T maxBound = NumOps.One;

        if (NumOps.GreaterThan(input, minBound) && NumOps.LessThan(input, maxBound))
        {
            return NumOps.FromDouble(0.5);
        }

        return NumOps.Zero;
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether HardSigmoid supports GPU-resident training.
    /// </summary>
    /// <value>True because HardSigmoid has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the HardSigmoid activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// HardSigmoid on GPU: output[i] = max(0, min(1, (input[i] + 1) / 2))
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        backend.Hardsigmoid(input, output, size);
    }

    #endregion
}
