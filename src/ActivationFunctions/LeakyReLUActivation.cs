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
/// Implements the Leaky Rectified Linear Unit (Leaky ReLU) activation function for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Leaky ReLU activation function is a variation of the standard ReLU function.
/// 
/// How it works:
/// - For positive inputs (x > 0): It returns the input unchanged (like a straight line)
/// - For negative inputs (x = 0): It returns a small fraction of the input (a * x)
/// 
/// The main advantage of Leaky ReLU over standard ReLU is that it never completely "turns off" 
/// neurons for negative inputs. Instead, it allows a small gradient to flow through, which helps
/// prevent the "dying ReLU" problem where neurons can stop learning during training.
/// 
/// Think of it like a water pipe that:
/// - Allows full flow when the input is positive
/// - Allows a small "leak" when the input is negative (controlled by the alpha parameter)
/// </para>
/// </remarks>
[ActivationCategory(ActivationCategory.General)]
[ActivationTask(ActivationTask.HiddenLayer)]
[ActivationProperty(IsMonotonic = true, ZeroPreserving = true, IsBounded = false, IsDifferentiable = true, Cost = ComputeCost.Low)]
[BatchElementwiseActivation]
public class LeakyReLUActivation<T> : ActivationFunctionBase<T>, Fused.IFusedActivation
{
    /// <inheritdoc/>
    // The fused LeakyReLU kernel hardcodes slope=0.01; only fuse when this
    // instance's alpha matches, else fall back so the result stays exact.
    // Tolerance is float-grade (1e-6), not 1e-12: when T is float the default
    // 0.01 round-trips through ToDouble as 0.009999999776, which differs from
    // the literal 0.01 by ~2.2e-10 — a 1e-12 guard would reject the *default*.
    bool Fused.IFusedActivation.TryGetFusedActivation(out AiDotNet.Tensors.Engines.FusedActivationType type)
    {
        type = AiDotNet.Tensors.Engines.FusedActivationType.LeakyReLU;
        return Math.Abs(NumOps.ToDouble(_alpha) - 0.01) < 1e-6;
    }

    /// <summary>
    /// The slope coefficient for negative input values.
    /// </summary>
    private readonly T _alpha;

    /// <summary>
    /// Gets the slope coefficient for negative input values.
    /// </summary>
    public T Alpha => _alpha;

    /// <summary>
    /// Initializes a new instance of the Leaky ReLU activation function with the specified alpha parameter.
    /// </summary>
    /// <param name="alpha">
    /// The slope coefficient for negative input values. Default value is 0.01.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The alpha parameter determines how much of the negative inputs "leak through":
    ///
    /// - With alpha = 0.01 (default), negative inputs are multiplied by 0.01 (reduced to 1% of their value)
    /// - With alpha = 0.1, negative inputs are multiplied by 0.1 (reduced to 10% of their value)
    /// - With alpha = 0.001, negative inputs are multiplied by 0.001 (reduced to 0.1% of their value)
    ///
    /// A larger alpha means more information flows through for negative inputs, which can help with learning
    /// but might make the network less focused on positive features. The default value of 0.01 works well
    /// for most applications, but you can adjust it based on your specific needs.
    /// </para>
    /// </remarks>
    public LeakyReLUActivation(double alpha = 0.01)
    {
        _alpha = NumOps.FromDouble(alpha);
    }

    /// <summary>
    /// Initializes a new instance of the Leaky ReLU activation function with the
    /// default slope (alpha = 0.01).
    /// </summary>
    /// <remarks>
    /// An explicit parameterless constructor is required so the layer
    /// (de)serialization layer, which reflectively reconstructs activation
    /// functions via <see cref="System.Activator"/>, can recreate this activation
    /// on a clone / load round-trip. A constructor with an all-defaulted parameter
    /// is not treated as parameterless by <c>Activator.CreateInstance(Type)</c>.
    /// </remarks>
    public LeakyReLUActivation() : this(0.01)
    {
    }

    /// <summary>
    /// Indicates whether this activation function can operate on individual scalar values.
    /// </summary>
    /// <returns>Always returns true as the Leaky ReLU function can be applied to individual values.</returns>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the Leaky ReLU activation function to a single value.
    /// </summary>
    /// <param name="input">The input value.</param>
    /// <returns>
    /// The input value if it's positive, or the input value multiplied by alpha if it's negative or zero.
    /// </returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method transforms an input value using the formula:
    /// 
    /// f(x) = x        if x > 0
    /// f(x) = a * x    if x = 0
    /// 
    /// For example, with the default a = 0.01:
    /// - Input of 5 ? Output of 5 (unchanged)
    /// - Input of 0 ? Output of 0
    /// - Input of -5 ? Output of -0.05 (5 * 0.01)
    /// </para>
    /// </remarks>
    public override T Activate(T input)
    {
        return NumOps.GreaterThan(input, NumOps.Zero) ? input : NumOps.Multiply(_alpha, input);
    }

    /// <summary>
    /// Applies the Leaky ReLU activation function to a vector of values.
    /// </summary>
    /// <param name="input">The input vector.</param>
    /// <returns>A new vector with the Leaky ReLU function applied to each element.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method applies the Leaky ReLU function to each value in a collection (vector)
    /// of inputs. It processes each number individually using the same rules as the single-value version.
    /// </remarks>
    public override Vector<T> Activate(Vector<T> input)
    {
        if (input.Length > 0 && CanUseDirectCpu())
        {
            int n = input.Length;
            var result = new Vector<T>(n);
            var inSpan = input.AsSpan();
            var outSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                double alpha = NumOps.ToDouble(_alpha);
                ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan));
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
                int i = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
                {
                    int vecCount = System.Numerics.Vector<double>.Count;
                    int lastVec = n - vecCount;
                    var vZero = System.Numerics.Vector<double>.Zero;
                    var vAlpha = new System.Numerics.Vector<double>(alpha);
                    for (; i <= lastVec; i += vecCount)
                    {
                        var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                        var mask = System.Numerics.Vector.GreaterThan(vx, vZero);
                        var vr = System.Numerics.Vector.ConditionalSelect(mask, vx, vAlpha * vx);
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                    }
                }
                for (; i < n; i++)
                {
                    double x = Unsafe.Add(ref inRef, i);
                    Unsafe.Add(ref outRef, i) = x > 0.0 ? x : alpha * x;
                }
            }
            else
            {
                float alpha = (float)NumOps.ToDouble(_alpha);
                ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan));
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
                int i = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
                {
                    int vecCount = System.Numerics.Vector<float>.Count;
                    int lastVec = n - vecCount;
                    var vZero = System.Numerics.Vector<float>.Zero;
                    var vAlpha = new System.Numerics.Vector<float>(alpha);
                    for (; i <= lastVec; i += vecCount)
                    {
                        var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                        var mask = System.Numerics.Vector.GreaterThan(vx, vZero);
                        var vr = System.Numerics.Vector.ConditionalSelect(mask, vx, vAlpha * vx);
                        Unsafe.WriteUnaligned(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                    }
                }
                for (; i < n; i++)
                {
                    float x = Unsafe.Add(ref inRef, i);
                    Unsafe.Add(ref outRef, i) = x > 0.0f ? x : alpha * x;
                }
            }

            return result;
        }

        return base.Activate(input);
    }

    /// <summary>
    /// Calculates the derivative (gradient) of the Leaky ReLU function for a single value.
    /// </summary>
    /// <param name="input">The input value at which to calculate the derivative.</param>
    /// <returns>1 if the input is positive, or alpha if the input is negative or zero.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The derivative tells us how much the output changes when we slightly change the input.
    /// This information is crucial during neural network training.
    /// 
    /// For the Leaky ReLU function, the derivative is very simple:
    /// - For positive inputs (x > 0): The derivative is 1 (output changes at the same rate as input)
    /// - For negative inputs (x = 0): The derivative is alpha (output changes at alpha times the rate of input)
    /// 
    /// Unlike some other activation functions, Leaky ReLU's derivative never becomes zero,
    /// which helps prevent neurons from "dying" during training.
    /// </para>
    /// </remarks>
    public override T Derivative(T input)
    {
        return NumOps.GreaterThan(input, NumOps.Zero) ? NumOps.One : _alpha;
    }

    /// <summary>
    /// Calculates the derivative (gradient) of the Leaky ReLU function for a vector of values.
    /// </summary>
    /// <param name="input">The input vector at which to calculate the derivative.</param>
    /// <returns>A diagonal matrix containing the derivatives for each input value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method calculates how the output vector changes when we slightly change each input value.
    ///
    /// The result is a special matrix called a "Jacobian matrix" where:
    /// - Values on the main diagonal (top-left to bottom-right) are the derivatives for each input
    /// - All other values are 0
    ///
    /// This diagonal structure indicates that each output is affected only by its corresponding input,
    /// with no cross-interactions between different elements.
    ///
    /// For Leaky ReLU, each diagonal value will be either:
    /// - 1 (for inputs > 0)
    /// - alpha (for inputs = 0)
    /// </para>
    /// </remarks>
    public override Matrix<T> Derivative(Vector<T> input)
    {
        return ElementwiseJacobian(input);
    }

    /// <summary>
    /// Applies the Leaky ReLU activation function to each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to activate.</param>
    /// <returns>A new tensor with the Leaky ReLU function applied to each element.</returns>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        return Engine.LeakyReLU(input, _alpha);
    }

    /// <summary>
    /// Calculates the derivative of the Leaky ReLU function for each element in a tensor.
    /// </summary>
    /// <param name="input">The input tensor to calculate the derivative for.</param>
    /// <returns>A new tensor containing the derivatives of the Leaky ReLU function for each input element.</returns>
    public override Tensor<T> Derivative(Tensor<T> input)
    {
        if (CanUseDirectCpu()
            && input.Length > 0
            && input is not SparseTensor<T>
            && input.IsContiguous
            && !input.HasPendingGpuData)
        {
            return ComputeDerivativeDirectCpu(input, NumOps.ToDouble(_alpha));
        }

        // x > 0: 1; otherwise alpha
        var engine = Engine;
        return engine.TensorWhere(
            engine.TensorGreaterThan(input, NumOps.Zero),
            engine.TensorOnesLike(input),
            engine.TensorFullLike(input, _alpha));
    }

    private bool CanUseDirectCpu()
    {
        return GetType() == typeof(LeakyReLUActivation<T>) && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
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
                var vZero = System.Numerics.Vector<double>.Zero;
                var vOne = System.Numerics.Vector<double>.One;
                var vAlpha = new System.Numerics.Vector<double>(alpha);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref inRef, i)));
                    var mask = System.Numerics.Vector.GreaterThan(vx, vZero);
                    var vr = System.Numerics.Vector.ConditionalSelect(mask, vOne, vAlpha);
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                Unsafe.Add(ref outRef, i) = Unsafe.Add(ref inRef, i) > 0.0 ? 1.0 : alpha;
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
                var vZero = System.Numerics.Vector<float>.Zero;
                var vOne = System.Numerics.Vector<float>.One;
                var vAlpha = new System.Numerics.Vector<float>(alphaF);
                for (; i <= lastVec; i += vecCount)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref inRef, i)));
                    var mask = System.Numerics.Vector.GreaterThan(vx, vZero);
                    var vr = System.Numerics.Vector.ConditionalSelect(mask, vOne, vAlpha);
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref outRef, i)), vr);
                }
            }
            for (; i < n; i++)
            {
                Unsafe.Add(ref outRef, i) = Unsafe.Add(ref inRef, i) > 0.0f ? 1.0f : alphaF;
            }
        }

        return output;
    }

    #region GPU Training Support

    /// <summary>
    /// Gets whether LeakyReLU supports GPU-resident training.
    /// </summary>
    /// <value>True because LeakyReLU has GPU kernels for both forward and backward passes.</value>
    public override bool SupportsGpuTraining => true;

    /// <summary>
    /// Applies the Leaky ReLU activation function on GPU.
    /// </summary>
    /// <param name="backend">The GPU backend to use for execution.</param>
    /// <param name="input">The input GPU buffer.</param>
    /// <param name="output">The output GPU buffer to store the activated values.</param>
    /// <param name="size">The number of elements to process.</param>
    /// <remarks>
    /// LeakyReLU on GPU: output[i] = input[i] > 0 ? input[i] : alpha * input[i]
    /// </remarks>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        float alpha = (float)NumOps.ToDouble(_alpha);
        backend.LeakyRelu(input, output, alpha, size);
    }

    #endregion
}
