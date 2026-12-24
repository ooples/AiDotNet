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
/// Implements the Parametric Rectified Linear Unit (PReLU) activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> PReLU is an improved version of the popular ReLU activation function.
/// 
/// While ReLU completely blocks negative values (turning them to zero), PReLU allows
/// a small portion of negative values to pass through, controlled by a parameter called "alpha".
/// 
/// How PReLU works:
/// - For positive inputs (x > 0): PReLU returns the input unchanged (just like ReLU)
/// - For negative inputs (x = 0): PReLU returns alpha * x (a scaled-down version of the input)
/// 
/// The alpha parameter is typically a small positive number (default 0.01). This "leakiness"
/// helps prevent a problem called "dying ReLU" where neurons can get stuck and stop learning.
/// 
/// PReLU can be thought of as a sloped line for negative inputs rather than a flat line at zero.
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.Parametric)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = false, HasLearnableParameters = true, IsDifferentiable = false, Cost = ComputeCost.Low)]
[BatchElementwiseActivation]
public class PReLUActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>
    /// The scaling factor applied to negative inputs.
    /// </summary>
    [AiDotNet.Training.StepSetting]
    private T _alpha;

    /// <summary>The slope for negative inputs.</summary>
    internal T Alpha => _alpha;

    /// <summary>
    /// Initializes a new instance of the PReLU activation function with the specified alpha value.
    /// </summary>
    /// <param name="alpha">The scaling factor for negative inputs. Default is 0.01.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The alpha parameter determines how much of negative inputs should "leak through".
    /// 
    /// - A value of 0 makes PReLU behave exactly like regular ReLU (no leakage)
    /// - A small value like 0.01 (default) allows a small portion of negative values to pass
    /// - A value of 1 would allow negative values to pass unchanged
    /// 
    /// Smaller alpha values (0.01-0.1) are most common in practice.
    /// </para>
    /// </remarks>
    public PReLUActivation(double alpha = 0.01)
    {
        _alpha = NumOps.FromDouble(alpha);
    }

    /// <summary>
    /// Determines if the activation function supports operations on individual scalar values.
    /// </summary>
    /// <returns>True, as PReLU can be applied to individual values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the PReLU activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>The activated output value using the PReLU function.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms a single number using the PReLU formula:
    /// 
    /// - If the input is positive (> 0): the output is the same as the input
    /// - If the input is negative (= 0): the output is alpha * input
    /// 
    /// For example, with the default alpha = 0.01:
    /// - Input of 5 ? Output of 5
    /// - Input of -5 ? Output of -0.05 (5 * 0.01)
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        // PReLU: max(0, x) + alpha * min(0, x)
        T positivepart = MathHelper.Max(NumOps.Zero, input);
        T negativepart = NumOps.Multiply(_alpha, MathHelper.Min(NumOps.Zero, input));

        return NumOps.Add(positivepart, negativepart);
    }

    /// <summary>
    /// Applies PReLU to a tensor via engine primitives so the gradient tape records
    /// every step. Decomposes <c>PReLU(x) = ReLU(x) - α · ReLU(-x)</c>, which matches
    /// x for x≥0 and α·x for x&lt;0. The α parameter flows through as a scalar multiply
    /// so gradients propagate correctly back to the input; α itself is stored as a
    /// scalar field and updated externally via <see cref="UpdateAlpha"/>.
    /// </summary>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (GetType() == typeof(PReLUActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeActivateDirectCpu(input, NumOps.ToDouble(_alpha));
        }

        var positivePart = Engine.ReLU(input);
        var negated = Engine.TensorNegate(input);
        var negativePart = Engine.ReLU(negated);
        var scaledNegative = Engine.TensorMultiplyScalar(negativePart, _alpha);
        return Engine.TensorSubtract(positivePart, scaledNegative);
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
    /// Calculates the derivative (gradient) of the PReLU function for a single input value.
    /// </summary>
    /// <param name="input">The input value at which to calculate the derivative.</param>
    /// <returns>The derivative value at the input point.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how much the PReLU function's output changes when we
    /// slightly change the input. This is essential for training neural networks.
    /// 
    /// For PReLU, the derivative is very simple:
    /// - If the input is positive (> 0): the derivative is 1
    /// - If the input is negative (= 0): the derivative is alpha
    /// 
    /// A derivative of 1 means the output changes at the same rate as the input.
    /// A derivative of alpha means the output changes at alpha times the rate of the input.
    /// 
    /// During training, this derivative helps determine how much to adjust each neuron's weights
    /// based on the errors the network makes.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        // Derivative of PReLU:
        // 1 if x > 0
        // alpha if x <= 0
        if (NumOps.GreaterThan(input, NumOps.Zero))
        {
            return NumOps.One;
        }

        return _alpha;
    }

    /// <summary>
    /// Updates the alpha parameter of the PReLU function.
    /// </summary>
    /// <param name="newAlpha">The new alpha value to use.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method allows you to change the alpha parameter after creating the PReLU function.
    /// 
    /// This can be useful when:
    /// - You want to experiment with different alpha values to see which works best
    /// - You're implementing a learning algorithm that adjusts alpha automatically during training
    /// - You need to fine-tune the network's behavior for specific inputs
    /// </para>
    /// </remarks>
    public void UpdateAlpha(T newAlpha)
    {
        _alpha = newAlpha;
    }

}
