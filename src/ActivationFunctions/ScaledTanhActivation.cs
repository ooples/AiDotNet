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
/// Implements the Scaled Hyperbolic Tangent (tanh) activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Scaled Tanh activation function is a parameterized version of the standard
/// hyperbolic tangent function. Like the standard tanh, it outputs values between -1 and 1, making
/// it useful for neural networks where you want the output to be centered around zero.
/// 
/// The mathematical formula is: f(x) = (1 - e^(-ßx)) / (1 + e^(-ßx))
/// 
/// This is equivalent to the standard tanh function when ß = 2, and has these key properties:
/// - Outputs values between -1 and 1
/// - Is symmetric around the origin (f(-x) = -f(x))
/// - The parameter ß (beta) controls the steepness of the curve
/// - When ß = 2, this is exactly equivalent to the standard tanh function
/// 
/// When to use it:
/// - When you need outputs centered around zero
/// - For hidden layers in many types of neural networks
/// - When dealing with data that naturally has both positive and negative values
/// - When you want to control the steepness of the activation function
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = true, Cost = ComputeCost.Medium)]
[BatchElementwiseActivation]
public class ScaledTanhActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// The steepness parameter that controls how quickly the function transitions between -1 and 1.
    /// </summary>
    private readonly T _beta;

    /// <summary>The steepness.</summary>
    internal T Beta => _beta;
    private readonly double _saturationThreshold;

    // Precomputed constants for the tensor hot path to avoid repeated NumOps.FromDouble
    // conversions and scalar arithmetic per Activate(Tensor<T>) call.
    private readonly T _halfBeta;
    private readonly T _negSaturationThreshold;
    private readonly T _posSaturationThreshold;

    /// <summary>
    /// Initializes a new instance of the ScaledTanhActivation class with the specified steepness parameter.
    /// </summary>
    /// <param name="beta">The steepness parameter. Higher values make the curve steeper. Default is 1.0.</param>
    /// <param name="saturationThreshold">
    /// When |beta*x| exceeds this value, tanh is clamped to ±1 to prevent exp() overflow.
    /// Default is 20.0, which gives tanh accuracy within 1e-17 of the true value.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The beta parameter controls how "steep" the S-curve of the function is.
    /// - A higher beta value (e.g., 2.0) makes the transition from -1 to 1 happen more quickly
    /// - A lower beta value (e.g., 0.5) makes the transition more gradual
    /// - When beta = 2.0, this function is exactly equivalent to the standard tanh function
    ///
    /// The default value of 1.0 works well for most applications, but you might adjust it if:
    /// - Your network is learning too slowly (try increasing beta)
    /// - Your network is unstable during training (try decreasing beta)
    /// </para>
    /// </remarks>
    public ScaledTanhActivation(double beta = 1.0, double saturationThreshold = 20.0)
    {
        _beta = NumOps.FromDouble(beta);
        _saturationThreshold = saturationThreshold;
        _halfBeta = NumOps.Multiply(_beta, NumOps.FromDouble(0.5));
        _negSaturationThreshold = NumOps.FromDouble(-saturationThreshold);
        _posSaturationThreshold = NumOps.FromDouble(saturationThreshold);
    }

    /// <summary>
    /// Indicates that this activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>Always returns true as Scaled Tanh can be applied to scalar values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the Scaled Tanh activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The activated output value between -1 and 1.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms an input value using the formula:
    /// f(x) = (1 - e^(-ßx)) / (1 + e^(-ßx))
    /// 
    /// No matter how large or small the input is, the output will always be between -1 and 1:
    /// - Large positive inputs produce values close to 1
    /// - Large negative inputs produce values close to -1
    /// - An input of 0 produces an output of 0
    /// 
    /// This "squashing" property makes the Scaled Tanh useful for normalizing outputs.
    /// When ß = 2, this function is mathematically identical to the standard tanh function.
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // f(x) = (1 - exp(-ßx)) / (1 + exp(-ßx))
        // This is equivalent to tanh(ßx/2), with the same saturation behavior.
        // For large positive ßx: exp(-ßx) → 0, result → 1
        // For large negative ßx: exp(-ßx) → ∞, result → -1
        double betaX = NumOps.ToDouble(NumOps.Multiply(_beta, input));
        if (betaX > _saturationThreshold)
            return NumOps.One;
        if (betaX < -_saturationThreshold)
            return NumOps.Negate(NumOps.One);

        T negBetaX = NumOps.Negate(NumOps.Multiply(_beta, input));
        T expNegBetaX = NumOps.Exp(negBetaX);
        T numerator = NumOps.Subtract(NumOps.One, expNegBetaX);
        T denominator = NumOps.Add(NumOps.One, expNegBetaX);

        return NumOps.Divide(numerator, denominator);
    }

    /// <summary>
    /// Applies ScaledTanh to a tensor via engine primitives so the gradient tape records
    /// every step. The formula <c>(1 - exp(-βx)) / (1 + exp(-βx))</c> is algebraically
    /// equivalent to <c>tanh(β*x/2)</c>, which is a single tape-tracked Engine.Tanh call
    /// after a scalar multiply.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (GetType() == typeof(ScaledTanhActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeActivateDirectCpu(input, NumOps.ToDouble(_halfBeta), _saturationThreshold);
        }

        var scaled = Engine.TensorMultiplyScalar(input, _halfBeta);
        // Match scalar path: clamp to saturation threshold to prevent overflow
        var clamped = Engine.TensorClamp(scaled, _negSaturationThreshold, _posSaturationThreshold);
        return Engine.Tanh(clamped);
    }

    private static Tensor<T> ComputeActivateDirectCpu(Tensor<T> input, double halfBeta, double threshold)
    {
        int n = input.Length;
        double negThreshold = -threshold;
        var output = TensorAllocator.Rent<T>(input._shape);
        var inSpan = input.AsSpan();
        var outSpan = output.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double v = halfBeta * Unsafe.Add(ref inRef, i);
                if (v < negThreshold) v = negThreshold;
                else if (v > threshold) v = threshold;
                Unsafe.Add(ref outRef, i) = Math.Tanh(v);
            }
        }
        else
        {
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                double v = halfBeta * Unsafe.Add(ref inRef, i);
                if (v < negThreshold) v = negThreshold;
                else if (v > threshold) v = threshold;
                Unsafe.Add(ref outRef, i) = (float)Math.Tanh(v);
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the derivative of the Scaled Tanh function for a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The derivative value at the input point.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative measures how much the Scaled Tanh function's output changes
    /// when its input changes slightly. This is used during neural network training to determine
    /// how to adjust weights.
    /// 
    /// The derivative formula is: f'(x) = (ß / 2) * (1 - f(x)²)
    /// 
    /// Key properties of this derivative:
    /// - It's highest at x = 0 (where the function is steepest)
    /// - It approaches zero for very large positive or negative inputs
    /// - This means the network learns most effectively from inputs near zero
    /// 
    /// The "vanishing gradient problem" can occur when inputs are very large in magnitude,
    /// causing very small derivatives that slow down learning.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // f'(x) = (ß / 2) * (1 - f(x)^2)
        T activationValue = Activate(input);
        T squaredActivation = NumOps.Multiply(activationValue, activationValue);
        T oneMinus = NumOps.Subtract(NumOps.One, squaredActivation);

        // (ß / 2) * (1 - f(x)^2)
        T half = NumOps.FromDouble(0.5);
        T scaledBeta = NumOps.Multiply(_beta, half);
        return NumOps.Multiply(scaledBeta, oneMinus);
    }

}
