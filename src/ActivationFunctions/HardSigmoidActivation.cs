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
/// <c>clamp(alpha · x + 0.5, 0, 1)</c>. The default slope of 1/6 is the function of MobileNetV3, PyTorch and the GPU
/// kernels; ONNX and older Keras versions default to 0.2.
/// </para>
/// <para>
/// <b>For Beginners:</b> The Hard Sigmoid replaces the S-shaped Sigmoid curve with straight lines, which is faster to
/// compute. With the default slope:
/// - an input of -3 or less gives 0
/// - an input of 3 or more gives 1
/// - in between, the output rises in a straight line, through 0.5 at 0
///
/// Hard Sigmoid is often used in mobile or embedded applications where computational
/// efficiency is important, or in certain types of recurrent neural networks.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.Gate)]
[ActivationTask(ActivationTask.RecurrentGating)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = false, IsBounded = true, IsDifferentiable = false, Cost = ComputeCost.Low)]
[BatchElementwiseActivation]
public class HardSigmoidActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <summary>The published slope, 1/6.</summary>
    private const double PublishedSlope = 1.0 / 6.0;

    private readonly double _alpha;

    /// <summary>Creates the function with the slope 1/6, as MobileNetV3 and PyTorch have it.</summary>
    public HardSigmoidActivation() : this(PublishedSlope)
    {
    }

    /// <summary>Creates the function with a slope of your choice.</summary>
    /// <param name="alpha">The slope of the middle part; positive.</param>
    public HardSigmoidActivation(double alpha)
    {
        if (double.IsNaN(alpha) || double.IsInfinity(alpha) || alpha <= 0)
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "The slope must be positive.");
        _alpha = alpha;
    }

    /// <summary>The slope of the middle part.</summary>
    public double Alpha => _alpha;

    // The fused and GPU kernels have the published slope built in.
    private bool HasPublishedSlope => Math.Abs(_alpha - PublishedSlope) < 1e-12;

    bool Fused.IFusedActivation.TryGetFusedActivation(out FusedActivationType type)
    {
        type = FusedActivationType.HardSigmoid;
        return HasPublishedSlope;
    }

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
    /// <b>For Beginners:</b> This method transforms any input number into a value between 0 and 1: it multiplies the
    /// input by the slope, adds 0.5, and cuts the result off at 0 and 1. With the default slope an input of 0 gives 0.5,
    /// 1.5 gives 0.75, and everything from 3 upwards gives 1.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        T scaled = NumOps.Add(NumOps.Multiply(input, NumOps.FromDouble(_alpha)), NumOps.FromDouble(0.5));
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
            return ComputeActivateDirectCpu(input, _alpha);
        }

        var half = NumOps.FromDouble(0.5);
        var scaled = Engine.TensorMultiplyScalar(input, NumOps.FromDouble(_alpha));     // alpha x
        var shiftedUp = Engine.TensorAddScalar(scaled, half);                           // alpha x + 0.5
        var shiftedDown = Engine.TensorSubtractScalar(scaled, half);                    // alpha x - 0.5
        var leftPiece = Engine.ReLU(shiftedUp);
        var rightPiece = Engine.ReLU(shiftedDown);
        return Engine.TensorSubtract(leftPiece, rightPiece);
    }

    private static Tensor<T> ComputeActivateDirectCpu(Tensor<T> input, double alpha)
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
                double v = alpha * Unsafe.Add(ref inRef, i) + 0.5;
                Unsafe.Add(ref outRef, i) = v <= 0.0 ? 0.0 : (v >= 1.0 ? 1.0 : v);
            }
        }
        else
        {
            float slope = (float)alpha;
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                float v = slope * Unsafe.Add(ref inRef, i) + 0.5f;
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
        double scaled = _alpha * NumOps.ToDouble(input) + 0.5;
        if (scaled > 0 && scaled < 1) return NumOps.FromDouble(_alpha);

        return NumOps.Zero;
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether HardSigmoid supports GPU-resident training.
    /// </summary>
    /// <value>True because HardSigmoid has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => HasPublishedSlope;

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
        if (!HasPublishedSlope) throw new NotSupportedException("The GPU kernel computes only the slope 1/6.");
        backend.Hardsigmoid(input, output, size);
    }

    #endregion
}
