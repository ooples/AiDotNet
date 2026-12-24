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
/// Implements the Randomized Rectified Linear Unit (RReLU) activation function.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// RReLU is a variation of the ReLU activation function that introduces randomness during training.
/// For positive inputs, it behaves like standard ReLU (returning the input unchanged).
/// For negative inputs, it multiplies the input by a random factor (alpha) between the specified lower and upper bounds.
/// </para>
/// <para>
/// <b>For Beginners:</b> RReLU (Randomized Rectified Linear Unit) is like a "smart filter" for neural networks.
/// When data is positive, it lets it pass through unchanged. When data is negative, instead of setting it to zero
/// (like regular ReLU), it reduces the value by multiplying it by a small random number. This randomness helps
/// prevent "dead neurons" (neurons that stop learning) and can improve the network's ability to learn.
/// During training, this random factor changes; during testing/inference, a fixed average value is used.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.Stochastic)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = false, IsDifferentiable = false, IsStochastic = true, Cost = ComputeCost.Low)]
public class RReLUActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// Random number generator used to create the alpha value during training.
    /// </summary>
    private readonly Random _random;

    /// <summary>
    /// The minimum value for the random alpha parameter.
    /// </summary>
    private readonly T _lowerBound;

    /// <summary>
    /// The maximum value for the random alpha parameter.
    /// </summary>
    private readonly T _upperBound;

    /// <summary>
    /// The current alpha value used to scale negative inputs.
    /// </summary>
    private T _alpha;

    /// <summary>The slope for negative inputs used outside training mode.</summary>
    internal T Alpha => _alpha;

    /// <summary>
    /// Indicates whether the activation function is in training mode (true) or inference mode (false).
    /// </summary>
    private bool _isTraining;

    /// <summary>Whether the slope is drawn at random for every value.</summary>
    internal bool IsTraining => _isTraining;

    /// <summary>
    /// Initializes a new instance of the RReLU activation function with specified bounds for the random alpha parameter.
    /// </summary>
    /// <param name="lowerBound">The lower bound for the random alpha parameter. Default is 1/8 (0.125).</param>
    /// <param name="upperBound">The upper bound for the random alpha parameter. Default is 1/3 (0.333...).</param>
    /// <remarks>
    /// <b>For Beginners:</b> This constructor sets up the RReLU function with boundaries for how much negative values
    /// will be reduced. The default values (1/8 to 1/3) are commonly used in practice and mean that negative values
    /// will be multiplied by a random number between 0.125 and 0.333, making them smaller but not zero.
    /// </remarks>
    public RReLUActivation(double lowerBound = 1.0 / 8, double upperBound = 1.0 / 3)
    {
        _random = RandomHelper.CreateSecureRandom();
        _lowerBound = NumOps.FromDouble(lowerBound);
        _upperBound = NumOps.FromDouble(upperBound);
        _alpha = NumOps.FromDouble((_random.NextDouble() * (upperBound - lowerBound)) + lowerBound);
        _isTraining = true;
    }

    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    /// <returns>Always returns true as RReLU supports scalar operations.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the RReLU activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value to activate.</param>
    /// <returns>
    /// The input value if it's greater than or equal to zero, 
    /// otherwise the input multiplied by a random alpha value.
    /// </returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method processes a single number through the RReLU function.
    /// If the number is positive or zero, it's returned unchanged.
    /// If the number is negative, it's multiplied by a small random value (during training)
    /// or by a fixed value (during testing/inference) to make it smaller but not zero.
    /// </remarks>
    public override T Activate(T input)
    {
        if (_isTraining)
        {
            _alpha = NumOps.Add(NumOps.Multiply(NumOps.FromDouble(_random.NextDouble()), NumOps.Subtract(_upperBound, _lowerBound)), _lowerBound);
        }

        if (NumOps.GreaterThanOrEquals(input, NumOps.Zero))
        {
            return input;
        }
        else
        {
            return NumOps.Multiply(_alpha, input);
        }
    }

    /// <summary>
    /// Applies RReLU to a tensor via engine primitives so the gradient tape records
    /// every step. Decomposes <c>RReLU(x) = ReLU(x) - α · ReLU(-x)</c> which matches
    /// x for x≥0 and α·x for x&lt;0. In training mode, α is freshly sampled from
    /// <c>U(lower, upper)</c>; in inference mode, α is the midpoint of the bounds
    /// per the PyTorch reference implementation.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        T alpha;
        if (_isTraining && (GraphMode.IsActive || GradientTape<T>.Current is not null))
        {
            // A scalar operand would stay the traced step's slope in a compiled plan; a per-step draw is redrawn.
            var slope = AiDotNet.Training.CompiledStepRandom<T>.Draw(new[] { 1 }, t =>
            {
                _alpha = DrawSlope();
                t.AsWritableSpan()[0] = _alpha;
            });
            return Engine.TensorSubtract(Engine.ReLU(input),
                Engine.TensorBroadcastMultiply(Engine.ReLU(Engine.TensorNegate(input)), slope));
        }

        if (_isTraining)
        {
            alpha = DrawSlope();
            _alpha = alpha;
        }
        else
        {
            alpha = NumOps.Divide(NumOps.Add(_lowerBound, _upperBound), NumOps.FromDouble(2.0));
        }

        if (GetType() == typeof(RReLUActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeActivateDirectCpu(input, NumOps.ToDouble(alpha));
        }

        var positivePart = Engine.ReLU(input);
        var negated = Engine.TensorNegate(input);
        var negativePart = Engine.ReLU(negated);
        var scaledNegative = Engine.TensorMultiplyScalar(negativePart, alpha);
        return Engine.TensorSubtract(positivePart, scaledNegative);
    }

    private T DrawSlope()
    {
        double lo = Convert.ToDouble(_lowerBound);
        double hi = Convert.ToDouble(_upperBound);
        return NumOps.FromDouble((_random.NextDouble() * (hi - lo)) + lo);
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
                double x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x >= 0.0 ? x : alpha * x;
            }
        }
        else
        {
            float alphaF = (float)alpha;
            ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
            for (int i = 0; i < n; i++)
            {
                float x = Unsafe.Add(ref inRef, i);
                Unsafe.Add(ref outRef, i) = x >= 0.0f ? x : alphaF * x;
            }
        }

        return output;
    }

    /// <summary>
    /// Calculates the derivative of the RReLU function for a single input value.
    /// </summary>
    /// <param name="input">The input value to calculate the derivative for.</param>
    /// <returns>1 if the input is greater than or equal to zero, otherwise the current alpha value.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> The derivative tells us how much the output changes when we slightly change the input.
    /// For RReLU, the derivative is 1 for positive inputs (meaning the output changes at the same rate as the input),
    /// and the alpha value for negative inputs (meaning the output changes at a reduced rate when the input changes).
    /// </remarks>
    public override T Derivative(T input)
    {
        if (NumOps.GreaterThanOrEquals(input, NumOps.Zero))
        {
            return NumOps.One;
        }
        else
        {
            return _alpha;
        }
    }

    /// <summary>
    /// Sets the activation function to either training or inference mode.
    /// </summary>
    /// <param name="isTraining">True to set to training mode, false to set to inference mode.</param>
    /// <remarks>
    /// <para>
    /// In training mode, a new random alpha value is generated for each activation.
    /// In inference mode, alpha is fixed to the average of the lower and upper bounds.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method lets you switch between two modes:
    /// - Training mode: Uses random values for processing negative inputs, which helps with learning
    /// - Inference mode (testing/production): Uses a fixed value (the average of your bounds) for consistency
    /// 
    /// You should typically use training mode when training your neural network and inference mode
    /// when using the trained network to make predictions.
    /// </para>
    /// </remarks>
    public void SetTrainingMode(bool isTraining)
    {
        _isTraining = isTraining;
        if (!_isTraining)
        {
            // Set alpha to the average of lower and upper bounds for inference
            _alpha = NumOps.Divide(NumOps.Add(_lowerBound, _upperBound), NumOps.FromDouble(2));
        }
    }

}
