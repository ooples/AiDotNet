using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Regularization;

/// <summary>
/// Implements L2 regularization (also known as Ridge), a technique that adds a penalty equal to the
/// square of the magnitude of coefficients.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The type of input data structure.</typeparam>
/// <typeparam name="TOutput">The type of output data structure.</typeparam>
/// <remarks>
/// <para>
/// L2 regularization adds a penalty term to the loss function equal to the sum of the squared values
/// of the model coefficients, multiplied by a regularization strength parameter. This encourages smaller,
/// more evenly distributed coefficient values, which helps prevent overfitting and improves model stability.
/// </para>
/// <para><b>For Beginners:</b> L2 regularization helps create smoother models by making all coefficients smaller.
/// 
/// Think of it like a gentle pull that shrinks all coefficients proportionally:
/// - It doesn't eliminate features entirely (unlike L1 regularization)
/// - It reduces the impact of all features by making their coefficients smaller
/// - It particularly penalizes large coefficient values
/// </para>
/// </remarks>
[ComponentType(ComponentType.Regularizer)]
[PipelineStage(PipelineStage.Training)]
public class L2Regularization<T, TInput, TOutput> : RegularizationBase<T, TInput, TOutput>
{
    /// <summary>The strength an L2 regularization created without options uses.</summary>
    internal const double DefaultStrength = 0.01;

    /// <summary>
    /// Initializes a new instance of the L2Regularization class with optional custom options.
    /// </summary>
    /// <param name="options">
    /// Configuration options for regularization including strength. If not provided,
    /// default values will be used (strength = 0.01).
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor creates an L2 regularization instance with the specified options or default values.
    /// For L2 regularization, the L1Ratio is always set to 0.0, as it represents pure L2 regularization.
    /// Note that the default strength for L2 regularization (0.01) is typically smaller than for L1
    /// because it's applied to squared values.
    /// </para>
    /// </remarks>
    public L2Regularization(RegularizationOptions? options = null) : base(options ?? new RegularizationOptions
    {
        Type = RegularizationType.L2,
        Strength = DefaultStrength,
        L1Ratio = 0.0  // For L2, this should always be 0.0
    })
    {
    }

    /// <summary>
    /// Adjusts the gradient vector to account for L2 regularization during optimization.
    /// </summary>
    /// <param name="gradient">The original gradient vector from the loss function.</param>
    /// <param name="coefficients">The current coefficient vector.</param>
    /// <returns>The regularized gradient vector.</returns>
    /// <remarks>
    /// <para>
    /// This method modifies the gradient vector during optimization to account for the L2 regularization
    /// penalty. It adds the derivative of the L2 penalty term (the coefficients multiplied by the regularization
    /// strength) to the original gradient, steering the optimization toward solutions with smaller coefficient values.
    /// </para>
    /// </remarks>
    /// <inheritdoc />
    /// <remarks>
    /// L2 gradient contribution: <c>gradient + λ · coefficients</c>.
    /// Override avoids the wrap/unwrap round-trip the base
    /// <see cref="RegularizationBase{T, TInput, TOutput}.Regularize(Vector{T}, Vector{T})"/>
    /// would take through <c>TOutput</c>, which matters in the
    /// gradient-based optimizer's per-batch hot loop where
    /// <c>Tensor&lt;T&gt;.ToVector()</c> would otherwise allocate an
    /// N-element copy on every step.
    /// </remarks>
    public override Vector<T> Regularize(Vector<T> gradient, Vector<T> coefficients)
    {
        if (CanUseDirectCpu() && gradient.Length == coefficients.Length)
        {
            var result = new Vector<T>(gradient.Length);
            AddScaledDirectCpu(gradient.AsSpan(), coefficients.AsSpan(), result.AsWritableSpan(), Options.Strength);
            return result;
        }

        var regularizationStrength = NumOps.FromDouble(Options.Strength);
        return gradient.Add(coefficients.Multiply(regularizationStrength));
    }

    /// <inheritdoc />
    public override TOutput Regularize(TOutput gradient, TOutput coefficients)
    {
        if (gradient is Vector<T> gradientVector && coefficients is Vector<T> coefficientVector)
        {
            if (CanUseDirectCpu() && gradientVector.Length == coefficientVector.Length)
            {
                var direct = new Vector<T>(gradientVector.Length);
                AddScaledDirectCpu(gradientVector.AsSpan(), coefficientVector.AsSpan(), direct.AsWritableSpan(), Options.Strength);
                return (TOutput)(object)direct;
            }

            var regularizationStrength = NumOps.FromDouble(Options.Strength);
            var result = gradientVector.Add(coefficientVector.Multiply(regularizationStrength));
            return (TOutput)(object)result;
        }
        else if (gradient is Tensor<T> gradientTensor && coefficients is Tensor<T> coefficientTensor)
        {
            if (CanUseDirectCpu()
                && gradientTensor is not SparseTensor<T>
                && coefficientTensor is not SparseTensor<T>
                && gradientTensor.IsContiguous
                && coefficientTensor.IsContiguous
                && !gradientTensor.HasPendingGpuData
                && !coefficientTensor.HasPendingGpuData
                && gradientTensor.Length == coefficientTensor.Length)
            {
                var pooled = TensorAllocator.Rent<T>(gradientTensor._shape);
                AddScaledDirectCpu(gradientTensor.AsSpan(), coefficientTensor.AsSpan(), pooled.AsWritableSpan(), Options.Strength);
                return (TOutput)(object)pooled;
            }

            var regularizationStrength = NumOps.FromDouble(Options.Strength);

            // Convert tensors to vectors for calculation
            var gradientFlattenedVector = gradientTensor.ToVector();
            var coefficientFlattenedVector = coefficientTensor.ToVector();

            // Apply regularization to gradient
            var result = gradientFlattenedVector.Add(coefficientFlattenedVector.Multiply(regularizationStrength));

            // Convert back to tensor with the same shape as the gradient tensor
            var resultTensor = Tensor<T>.FromVector(result);
            if (gradientTensor.Shape.Length > 1)
            {
                resultTensor = resultTensor.Reshape(gradientTensor._shape);
            }

            return (TOutput)(object)resultTensor;
        }

        throw new InvalidOperationException(
            $"Unsupported output types {typeof(TOutput).Name} for L2 regularization gradient. " +
            $"Supported types are Vector<{typeof(T).Name}> and Tensor<{typeof(T).Name}>.");
    }

    /// <summary>
    /// Applies L2 regularization to a matrix.
    /// </summary>
    /// <param name="data">The matrix data to regularize.</param>
    /// <returns>The regularized matrix data.</returns>
    /// <remarks>
    /// <para>
    /// This method implements L2 regularization for matrix data by uniformly shrinking all values.
    /// Each element is multiplied by a factor slightly less than 1, determined by the 
    /// regularization strength. This causes all values to become smaller, which helps
    /// prevent overfitting in the model.
    /// </para>
    /// </remarks>
    public override Matrix<T> Regularize(Matrix<T> data)
    {
        var regularizationStrength = NumOps.FromDouble(Options.Strength);
        var shrinkageFactor = ShrinkTowardZero(regularizationStrength);
        if (data.Rows == 0 || data.Columns == 0)
        {
            return new Matrix<T>(data.Rows, data.Columns);
        }

        if (CanUseDirectCpu())
        {
            var result = new Matrix<T>(data.Rows, data.Columns);
            // The typed factor matches the fallback's rounding: in float, 1 - strength is formed after the
            // strength is rounded to float, so a strength just below 1 shrinks to exactly zero on both paths.
            ScaleDirectCpu(data.AsSpan(), result.AsWritableSpan(), shrinkageFactor);
            return result;
        }

        // Through the tensor op, not MatrixMultiplyScalar: a GPU engine runs the matrix op through its float32
        // scale kernel whatever T is, which cost a double normal-equation matrix half its digits (and overflowed
        // entries above float.MaxValue). The tensor op keeps T's precision on every engine.
        return Engine.TensorMultiplyScalar(Tensor<T>.FromMatrix(data), shrinkageFactor).ToMatrix();
    }

    /// <summary>
    /// Applies L2 regularization to a vector.
    /// </summary>
    /// <param name="data">The vector data to regularize.</param>
    /// <returns>The regularized vector data.</returns>
    /// <remarks>
    /// <para>
    /// This method implements L2 regularization for vector data by uniformly shrinking all values.
    /// Each element is multiplied by a factor slightly less than 1, determined by the 
    /// regularization strength. This approach reduces the magnitude of all coefficients
    /// proportionally without eliminating any features entirely.
    /// </para>
    /// </remarks>
    public override Vector<T> Regularize(Vector<T> data)
    {
        var regularizationStrength = NumOps.FromDouble(Options.Strength);
        var shrinkageFactor = ShrinkTowardZero(regularizationStrength);
        if (data.Length == 0)
        {
            return new Vector<T>(0);
        }

        if (CanUseDirectCpu())
        {
            var result = new Vector<T>(data.Length);
            ScaleDirectCpu(data.AsSpan(), result.AsWritableSpan(), shrinkageFactor);
            return result;
        }

        return Engine.Multiply(data, shrinkageFactor);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static void AddScaledDirectCpu(ReadOnlySpan<T> gradSpan, ReadOnlySpan<T> coefSpan, Span<T> dstSpan, double strength)
    {
        int len = gradSpan.Length;
        if (len == 0) return;

        if (typeof(T) == typeof(double))
        {
            ref double g = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradSpan));
            ref double c = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefSpan));
            ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int width = System.Numerics.Vector<double>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= width)
            {
                var vStrength = new System.Numerics.Vector<double>(strength);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vg = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref g, i)));
                    var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref c, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref d, i)), vg + vc * vStrength);
                }
            }

            for (; i < len; i++) Unsafe.Add(ref d, i) = Unsafe.Add(ref g, i) + Unsafe.Add(ref c, i) * strength;
        }
        else
        {
            float s = (float)strength;
            ref float g = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradSpan));
            ref float c = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefSpan));
            ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int width = System.Numerics.Vector<float>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= width)
            {
                var vStrength = new System.Numerics.Vector<float>(s);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vg = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref g, i)));
                    var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref c, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref d, i)), vg + vc * vStrength);
                }
            }

            for (; i < len; i++) Unsafe.Add(ref d, i) = Unsafe.Add(ref g, i) + Unsafe.Add(ref c, i) * s;
        }
    }

    private static void ScaleDirectCpu(ReadOnlySpan<T> srcSpan, Span<T> dstSpan, T factor)
    {
        int len = srcSpan.Length;
        if (len == 0) return;

        if (typeof(T) == typeof(double))
        {
            ref double s = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            double f = Unsafe.As<T, double>(ref factor);
            int i = 0;
            int width = System.Numerics.Vector<double>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= width)
            {
                var vFactor = new System.Numerics.Vector<double>(f);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref s, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref d, i)), vs * vFactor);
                }
            }

            for (; i < len; i++) Unsafe.Add(ref d, i) = Unsafe.Add(ref s, i) * f;
        }
        else
        {
            float f = Unsafe.As<T, float>(ref factor);
            ref float s = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int width = System.Numerics.Vector<float>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= width)
            {
                var vFactor = new System.Numerics.Vector<float>(f);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref s, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref d, i)), vs * vFactor);
                }
            }

            for (; i < len; i++) Unsafe.Add(ref d, i) = Unsafe.Add(ref s, i) * f;
        }
    }
}
