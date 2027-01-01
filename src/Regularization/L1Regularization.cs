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
/// Implements L1 regularization (also known as Lasso), a technique that adds a penalty equal to the
/// absolute value of the magnitude of coefficients.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The type of input data structure.</typeparam>
/// <typeparam name="TOutput">The type of output data structure.</typeparam>
/// <remarks>
/// <para>
/// L1 regularization adds a penalty term to the loss function equal to the sum of the absolute values
/// of the model coefficients, multiplied by a regularization strength parameter. This encourages sparse
/// models by driving some coefficients to exactly zero, effectively performing feature selection.
/// </para>
/// <para><b>For Beginners:</b> L1 regularization helps create simpler models by completely removing less important features.
/// 
/// Think of it like a strict budget committee:
/// - It forces the model to focus only on the most important features
/// - Less important features get their coefficients reduced to exactly zero
/// - This means some features are completely eliminated from the model
/// </para>
/// </remarks>
[ComponentType(ComponentType.Regularizer)]
[PipelineStage(PipelineStage.Training)]
public class L1Regularization<T, TInput, TOutput> : RegularizationBase<T, TInput, TOutput>
{
    /// <summary>
    /// Initializes a new instance of the L1Regularization class with optional custom options.
    /// </summary>
    /// <param name="options">
    /// Configuration options for regularization including strength. If not provided,
    /// default values will be used (strength = 0.1).
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor creates an L1 regularization instance with the specified options or default values.
    /// For L1 regularization, the L1Ratio is always set to 1.0, as it represents pure L1 regularization.
    /// </para>
    /// </remarks>
    public L1Regularization(RegularizationOptions? options = null)
        : base(options ?? new RegularizationOptions
        {
            Type = RegularizationType.L1,
            Strength = 0.1, // Default L1 regularization strength
            L1Ratio = 1.0  // For L1, this should always be 1.0
        })
    {
    }

    /// <summary>
    /// Adjusts the gradient vector to account for L1 regularization during optimization.
    /// </summary>
    /// <param name="gradient">The original gradient vector from the loss function.</param>
    /// <param name="coefficients">The current coefficient vector.</param>
    /// <returns>The regularized gradient vector.</returns>
    /// <remarks>
    /// <para>
    /// This method modifies the gradient vector during optimization to account for the L1 regularization
    /// penalty. It adds the subdifferential of the L1 norm (the sign of each coefficient multiplied by
    /// the regularization strength) to the original gradient, steering the optimization toward sparse solutions.
    /// </para>
    /// </remarks>
    /// <inheritdoc />
    /// <remarks>
    /// L1 gradient contribution: <c>gradient + λ · sign(coefficients)</c>
    /// (subdifferential of <c>‖θ‖₁</c>). Override avoids the wrap/unwrap
    /// round-trip the base
    /// <see cref="RegularizationBase{T, TInput, TOutput}.Regularize(Vector{T}, Vector{T})"/>
    /// would take through <c>TOutput</c> on the optimizer's hot path.
    /// </remarks>
    public override Vector<T> Regularize(Vector<T> gradient, Vector<T> coefficients)
    {
        if (CanUseDirectCpu() && gradient.Length == coefficients.Length)
        {
            var result = new Vector<T>(gradient.Length);
            AddL1GradDirectCpu(gradient.AsSpan(), coefficients.AsSpan(), result.AsWritableSpan(), Options.Strength);
            return result;
        }

        var regularizationStrength = NumOps.FromDouble(Options.Strength);
        return gradient.Add(coefficients.Transform(c =>
            NumOps.Multiply(regularizationStrength, NumOps.SignOrZero(c))));
    }

    /// <inheritdoc />
    public override TOutput Regularize(TOutput gradient, TOutput coefficients)
    {
        if (gradient is Vector<T> gradientVector && coefficients is Vector<T> coefficientVector)
        {
            if (CanUseDirectCpu() && gradientVector.Length == coefficientVector.Length)
            {
                var direct = new Vector<T>(gradientVector.Length);
                AddL1GradDirectCpu(gradientVector.AsSpan(), coefficientVector.AsSpan(), direct.AsWritableSpan(), Options.Strength);
                return (TOutput)(object)direct;
            }

            var regularizationStrength = NumOps.FromDouble(Options.Strength);
            var result = gradientVector.Add(coefficientVector.Transform(c =>
                NumOps.Multiply(regularizationStrength, NumOps.SignOrZero(c))
            ));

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
                AddL1GradDirectCpu(gradientTensor.AsSpan(), coefficientTensor.AsSpan(), pooled.AsWritableSpan(), Options.Strength);
                return (TOutput)(object)pooled;
            }
            var regularizationStrength = NumOps.FromDouble(Options.Strength);
            var gradientFlattenedVector = gradientTensor.ToVector();
            var coefficientFlattenedVector = coefficientTensor.ToVector();

            var result = gradientFlattenedVector.Add(coefficientFlattenedVector.Transform(c =>
                NumOps.Multiply(regularizationStrength, NumOps.SignOrZero(c))
            ));

            // Convert back to tensor with the same shape as the gradient tensor
            var resultTensor = Tensor<T>.FromVector(result);
            if (gradientTensor.Shape.Length > 1)
            {
                resultTensor = resultTensor.Reshape(gradientTensor._shape);
            }

            return (TOutput)(object)resultTensor;
        }

        throw new InvalidOperationException(
            $"Unsupported output types {typeof(TOutput).Name} for L1 regularization gradient. " +
            $"Supported types are Vector<{typeof(T).Name}> and Tensor<{typeof(T).Name}>.");
    }

    /// <summary>
    /// Applies L1 regularization to a matrix.
    /// </summary>
    /// <param name="data">The matrix data to regularize.</param>
    /// <returns>The regularized matrix data.</returns>
    /// <remarks>
    /// <para>
    /// This method applies L1 regularization to a matrix by performing soft thresholding on each element.
    /// Elements with absolute values less than the regularization strength are set to zero,
    /// while those above the threshold are shrunk toward zero by the regularization strength amount.
    /// </para>
    /// </remarks>
    public override Matrix<T> Regularize(Matrix<T> data)
    {
        if (CanUseDirectCpu())
        {
            var result = new Matrix<T>(data.Rows, data.Columns);
            SoftThresholdDirectCpu(data.AsSpan(), result.AsWritableSpan(), Options.Strength);
            return result;
        }

        // sign(x) · max(|x| − strength, 0) for every entry, as engine ops.
        var regularizationStrength = NumOps.FromDouble(Options.Strength);
        return RegularizationMath.SoftThreshold(data, regularizationStrength, NumOps.One);
    }

    /// <summary>
    /// Applies L1 regularization to a vector.
    /// </summary>
    /// <param name="data">The vector data to regularize.</param>
    /// <returns>The regularized vector data.</returns>
    /// <remarks>
    /// <para>
    /// This method implements the soft thresholding operation for L1 regularization on vector data.
    /// Elements with absolute values less than the regularization strength are set to zero,
    /// while those above the threshold are shrunk toward zero by the regularization strength amount.
    /// </para>
    /// </remarks>
    public override Vector<T> Regularize(Vector<T> data)
    {
        if (CanUseDirectCpu())
        {
            var result = new Vector<T>(data.Length);
            SoftThresholdDirectCpu(data.AsSpan(), result.AsWritableSpan(), Options.Strength);
            return result;
        }

        // sign(x) · max(|x| − strength, 0) for every entry, as engine ops.
        var regularizationStrength = NumOps.FromDouble(Options.Strength);
        return RegularizationMath.SoftThreshold(data, regularizationStrength);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static void AddL1GradDirectCpu(ReadOnlySpan<T> gradSpan, ReadOnlySpan<T> coefSpan, Span<T> dstSpan, double strength)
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
                var vZero = System.Numerics.Vector<double>.Zero;
                var vStrength = new System.Numerics.Vector<double>(strength);
                var vNegStrength = new System.Numerics.Vector<double>(-strength);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vg = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref g, i)));
                    var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref c, i)));
                    var penalty = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vc, vZero),
                        vStrength,
                        System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.LessThan(vc, vZero),
                            vNegStrength,
                            vZero));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref d, i)), vg + penalty);
                }
            }

            for (; i < len; i++)
            {
                double cv = Unsafe.Add(ref c, i);
                double penalty = cv > 0.0 ? strength : (cv < 0.0 ? -strength : 0.0);
                Unsafe.Add(ref d, i) = Unsafe.Add(ref g, i) + penalty;
            }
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
                var vZero = System.Numerics.Vector<float>.Zero;
                var vStrength = new System.Numerics.Vector<float>(s);
                var vNegStrength = new System.Numerics.Vector<float>(-s);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vg = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref g, i)));
                    var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref c, i)));
                    var penalty = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vc, vZero),
                        vStrength,
                        System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.LessThan(vc, vZero),
                            vNegStrength,
                            vZero));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref d, i)), vg + penalty);
                }
            }

            for (; i < len; i++)
            {
                float cv = Unsafe.Add(ref c, i);
                float penalty = cv > 0.0f ? s : (cv < 0.0f ? -s : 0.0f);
                Unsafe.Add(ref d, i) = Unsafe.Add(ref g, i) + penalty;
            }
        }
    }

    private static void SoftThresholdDirectCpu(ReadOnlySpan<T> srcSpan, Span<T> dstSpan, double strength)
    {
        int len = srcSpan.Length;
        if (len == 0) return;

        if (typeof(T) == typeof(double))
        {
            ref double s = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int width = System.Numerics.Vector<double>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= width)
            {
                var vZero = System.Numerics.Vector<double>.Zero;
                var vStrength = new System.Numerics.Vector<double>(strength);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref s, i)));
                    var vAbs = System.Numerics.Vector.Abs(vv);
                    var vMag = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vAbs, vStrength),
                        vAbs - vStrength,
                        vZero);
                    var vRes = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vv, vZero),
                        vMag,
                        System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.LessThan(vv, vZero),
                            -vMag,
                            vZero));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref d, i)), vRes);
                }
            }

            for (; i < len; i++)
            {
                double v = Unsafe.Add(ref s, i);
                double abs = Math.Abs(v);
                double mag = abs > strength ? abs - strength : 0.0;
                Unsafe.Add(ref d, i) = v > 0.0 ? mag : (v < 0.0 ? -mag : 0.0);
            }
        }
        else
        {
            float st = (float)strength;
            ref float s = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int width = System.Numerics.Vector<float>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= width)
            {
                var vZero = System.Numerics.Vector<float>.Zero;
                var vStrength = new System.Numerics.Vector<float>(st);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref s, i)));
                    var vAbs = System.Numerics.Vector.Abs(vv);
                    var vMag = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vAbs, vStrength),
                        vAbs - vStrength,
                        vZero);
                    var vRes = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vv, vZero),
                        vMag,
                        System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.LessThan(vv, vZero),
                            -vMag,
                            vZero));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref d, i)), vRes);
                }
            }

            for (; i < len; i++)
            {
                float v = Unsafe.Add(ref s, i);
                float abs = Math.Abs(v);
                float mag = abs > st ? abs - st : 0.0f;
                Unsafe.Add(ref d, i) = v > 0.0f ? mag : (v < 0.0f ? -mag : 0.0f);
            }
        }
    }
}
