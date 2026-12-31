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
/// Implements Elastic Net regularization, a hybrid approach that combines L1 (Lasso) and L2 (Ridge) regularization techniques.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The type of input data structure.</typeparam>
/// <typeparam name="TOutput">The type of output data structure.</typeparam>
/// <remarks>
/// <para>
/// Elastic Net regularization provides the benefits of both L1 and L2 regularization methods. It helps prevent overfitting
/// by penalizing large coefficient values, while also encouraging sparsity (more coefficients set to zero) when appropriate.
/// The L1Ratio parameter controls the balance between L1 and L2 regularization.
/// </para>
/// <para><b>For Beginners:</b> Elastic Net is like having two different tools to prevent your model from becoming too complex.
/// 
/// Think of it like this:
/// - L1 (Lasso) regularization tends to completely eliminate less important features (setting them to zero)
/// - L2 (Ridge) regularization keeps all features but makes them smaller overall
/// - Elastic Net lets you blend these two approaches for the best of both worlds
/// </para>
/// </remarks>
[ComponentType(ComponentType.Regularizer)]
[PipelineStage(PipelineStage.Training)]
public class ElasticNetRegularization<T, TInput, TOutput> : RegularizationBase<T, TInput, TOutput>
{
    /// <summary>
    /// Initializes a new instance of the ElasticNetRegularization class with optional custom options.
    /// </summary>
    /// <param name="options">
    /// Configuration options for regularization including strength and L1 ratio. If not provided,
    /// default values will be used (strength = 0.1, L1 ratio = 0.5).
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor creates an Elastic Net regularization instance with the specified options or default values.
    /// The L1 ratio determines the balance between L1 and L2 regularization, with values ranging from 0 (pure L2) to 1 (pure L1).
    /// </para>
    /// </remarks>
    public ElasticNetRegularization(RegularizationOptions? options = null) : base(options ?? new RegularizationOptions
    {
        Type = RegularizationType.ElasticNet,
        Strength = 0.1, // Default Elastic Net regularization strength
        L1Ratio = 0.5  // Default balance between L1 and L2
    })
    {
    }

    /// <summary>
    /// Adjusts the gradient vector to account for Elastic Net regularization during optimization.
    /// </summary>
    /// <param name="gradient">The original gradient vector from the loss function.</param>
    /// <param name="coefficients">The current coefficient vector.</param>
    /// <returns>The regularized gradient vector.</returns>
    /// <remarks>
    /// <para>
    /// This method modifies the gradient vector during optimization to account for the Elastic Net regularization
    /// penalty. It adds the derivative of the Elastic Net penalty term with respect to the coefficients to the
    /// original gradient, steering the optimization toward solutions with appropriate regularization.
    /// </para>
    /// </remarks>
    /// <inheritdoc />
    /// <remarks>
    /// Elastic-Net gradient contribution: combines L1 and L2 terms via
    /// <see cref="ElasticRegularizationOptions.L1Ratio"/>. Override
    /// avoids the wrap/unwrap round-trip the base
    /// <see cref="RegularizationBase{T, TInput, TOutput}.Regularize(Vector{T}, Vector{T})"/>
    /// would take through <c>TOutput</c> on the optimizer's hot path.
    /// </remarks>
    public override Vector<T> Regularize(Vector<T> gradient, Vector<T> coefficients)
    {
        if (CanUseDirectCpu() && gradient.Length == coefficients.Length)
        {
            var result = new Vector<T>(gradient.Length);
            AddElasticGradDirectCpu(gradient.AsSpan(), coefficients.AsSpan(), result.AsWritableSpan(), Options.Strength, Options.L1Ratio);
            return result;
        }

        var regularizationStrength = NumOps.FromDouble(Options.Strength);
        var l1Ratio = NumOps.FromDouble(Options.L1Ratio);
        var l2Ratio = NumOps.FromDouble(1 - Options.L1Ratio);
        return gradient.Add(coefficients.Transform(c =>
        {
            var l1Part = NumOps.Multiply(regularizationStrength, NumOps.Multiply(l1Ratio, NumOps.SignOrZero(c)));
            var l2Part = NumOps.Multiply(regularizationStrength, NumOps.Multiply(l2Ratio, c));
            return NumOps.Add(l1Part, l2Part);
        }));
    }

    /// <inheritdoc />
    public override TOutput Regularize(TOutput gradient, TOutput coefficients)
    {
        if (gradient is Vector<T> gradientVector && coefficients is Vector<T> coefficientVector)
        {
            if (CanUseDirectCpu() && gradientVector.Length == coefficientVector.Length)
            {
                var direct = new Vector<T>(gradientVector.Length);
                AddElasticGradDirectCpu(gradientVector.AsSpan(), coefficientVector.AsSpan(), direct.AsWritableSpan(), Options.Strength, Options.L1Ratio);
                return (TOutput)(object)direct;
            }

            var regularizationStrength = NumOps.FromDouble(Options.Strength);
            var l1Ratio = NumOps.FromDouble(Options.L1Ratio);
            var l2Ratio = NumOps.FromDouble(1 - Options.L1Ratio);
            var result = gradientVector.Add(coefficientVector.Transform(c =>
            {
                var l1Part = NumOps.Multiply(regularizationStrength, NumOps.Multiply(l1Ratio, NumOps.SignOrZero(c)));
                var l2Part = NumOps.Multiply(regularizationStrength, NumOps.Multiply(l2Ratio, c));
                return NumOps.Add(l1Part, l2Part);
            }));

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
                AddElasticGradDirectCpu(gradientTensor.AsSpan(), coefficientTensor.AsSpan(), pooled.AsWritableSpan(), Options.Strength, Options.L1Ratio);
                return (TOutput)(object)pooled;
            }

            var regularizationStrength = NumOps.FromDouble(Options.Strength);
            var l1Ratio = NumOps.FromDouble(Options.L1Ratio);
            var l2Ratio = NumOps.FromDouble(1 - Options.L1Ratio);

            // Convert tensors to vectors for calculation
            var gradientFlattenedVector = gradientTensor.ToVector();
            var coefficientFlattenedVector = coefficientTensor.ToVector();

            // Apply regularization to gradient
            var result = gradientFlattenedVector.Add(coefficientFlattenedVector.Transform(c =>
            {
                var l1Part = NumOps.Multiply(regularizationStrength, NumOps.Multiply(l1Ratio, NumOps.SignOrZero(c)));
                var l2Part = NumOps.Multiply(regularizationStrength, NumOps.Multiply(l2Ratio, c));
                return NumOps.Add(l1Part, l2Part);
            }));

            // Convert back to tensor with the same shape as the gradient tensor
            var resultTensor = Tensor<T>.FromVector(result);
            if (gradientTensor.Shape.Length > 1)
            {
                resultTensor = resultTensor.Reshape(gradientTensor._shape);
            }

            return (TOutput)(object)resultTensor;
        }

        throw new InvalidOperationException(
            $"Unsupported output types {typeof(TOutput).Name} for Elastic Net regularization gradient. " +
            $"Supported types are Vector<{typeof(T).Name}> and Tensor<{typeof(T).Name}>.");
    }

    /// <summary>
    /// Applies Elastic Net regularization to a matrix.
    /// </summary>
    /// <param name="data">The matrix data to regularize.</param>
    /// <returns>The regularized matrix data.</returns>
    /// <remarks>
    /// <para>
    /// This method implements Elastic Net regularization for matrix data by applying a combination of L1 and L2 penalties.
    /// The L1 component promotes sparsity (more zeros), while the L2 component shrinks all values.
    /// The L1Ratio parameter controls the balance between these two effects.
    /// </para>
    /// </remarks>
    public override Matrix<T> Regularize(Matrix<T> data)
    {
        if (CanUseDirectCpu())
        {
            var result = new Matrix<T>(data.Rows, data.Columns);
            ElasticShrinkDirectCpu(data.AsSpan(), result.AsWritableSpan(), ElasticL1Threshold(), ElasticL2Shrink());
            return result;
        }

        var regularizationStrength = NumOps.FromDouble(Options.Strength);
        var l1Ratio = NumOps.FromDouble(Options.L1Ratio);
        var l2Ratio = NumOps.FromDouble(1 - Options.L1Ratio);

        // Step 1: L1 soft thresholding; step 2: L2 shrinkage of the L1 result. Both as engine ops.
        var l2ShrinkageFactor = ShrinkTowardZero(NumOps.Multiply(regularizationStrength, l2Ratio));
        return RegularizationMath.SoftThreshold(data, NumOps.Multiply(regularizationStrength, l1Ratio), l2ShrinkageFactor);
    }

    /// <summary>
    /// Applies Elastic Net regularization to a vector.
    /// </summary>
    /// <param name="data">The vector data to regularize.</param>
    /// <returns>The regularized vector data.</returns>
    /// <remarks>
    /// <para>
    /// This method implements Elastic Net regularization for vector data by applying a combination of L1 and L2 penalties.
    /// The L1 component promotes sparsity by potentially setting some elements to zero, while the L2 component 
    /// shrinks all values proportionally. The L1Ratio parameter (between 0 and 1) controls the balance between these effects.
    /// </para>
    /// </remarks>
    public override Vector<T> Regularize(Vector<T> data)
    {
        if (CanUseDirectCpu())
        {
            var result = new Vector<T>(data.Length);
            ElasticShrinkDirectCpu(data.AsSpan(), result.AsWritableSpan(), ElasticL1Threshold(), ElasticL2Shrink());
            return result;
        }

        var regularizationStrength = NumOps.FromDouble(Options.Strength);
        var l1Ratio = NumOps.FromDouble(Options.L1Ratio);
        var l2Ratio = NumOps.FromDouble(1 - Options.L1Ratio);

        // Step 1: L1 soft thresholding; step 2: L2 shrinkage of the L1 result. Both as engine ops.
        var l2ShrinkageFactor = ShrinkTowardZero(NumOps.Multiply(regularizationStrength, l2Ratio));
        if (data.Length == 0)
        {
            return new Vector<T>(0);
        }

        var l1Result = RegularizationMath.SoftThreshold(data, NumOps.Multiply(regularizationStrength, l1Ratio));
        return AiDotNetEngine.Current.Multiply(l1Result, l2ShrinkageFactor);
    }

    // The threshold and shrink factor are formed in T exactly as the fallback forms them, so float rounding of
    // the strength (for example a strength just below 1 rounding to 1f) gives the same zero boundary on both paths.
    private T ElasticL1Threshold()
        => NumOps.Multiply(NumOps.FromDouble(Options.Strength), NumOps.FromDouble(Options.L1Ratio));

    private T ElasticL2Shrink()
        => ShrinkTowardZero(NumOps.Multiply(NumOps.FromDouble(Options.Strength), NumOps.FromDouble(1 - Options.L1Ratio)));

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static void AddElasticGradDirectCpu(
        ReadOnlySpan<T> gradSpan, ReadOnlySpan<T> coefSpan, Span<T> dstSpan, double strength, double l1Ratio)
    {
        int len = gradSpan.Length;
        if (len == 0) return;

        double l1Coeff = strength * l1Ratio;
        double l2Coeff = strength * (1.0 - l1Ratio);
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
                var vL1 = new System.Numerics.Vector<double>(l1Coeff);
                var vNegL1 = new System.Numerics.Vector<double>(-l1Coeff);
                var vL2 = new System.Numerics.Vector<double>(l2Coeff);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vg = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref g, i)));
                    var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref c, i)));
                    var l1 = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vc, vZero),
                        vL1,
                        System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.LessThan(vc, vZero),
                            vNegL1,
                            vZero));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref d, i)), vg + l1 + vL2 * vc);
                }
            }

            for (; i < len; i++)
            {
                double cv = Unsafe.Add(ref c, i);
                double l1 = cv > 0.0 ? l1Coeff : (cv < 0.0 ? -l1Coeff : 0.0);
                Unsafe.Add(ref d, i) = Unsafe.Add(ref g, i) + l1 + l2Coeff * cv;
            }
        }
        else
        {
            float l1F = (float)l1Coeff;
            float l2F = (float)l2Coeff;
            ref float g = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradSpan));
            ref float c = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefSpan));
            ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int width = System.Numerics.Vector<float>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= width)
            {
                var vZero = System.Numerics.Vector<float>.Zero;
                var vL1 = new System.Numerics.Vector<float>(l1F);
                var vNegL1 = new System.Numerics.Vector<float>(-l1F);
                var vL2 = new System.Numerics.Vector<float>(l2F);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vg = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref g, i)));
                    var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref c, i)));
                    var l1 = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vc, vZero),
                        vL1,
                        System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.LessThan(vc, vZero),
                            vNegL1,
                            vZero));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref d, i)), vg + l1 + vL2 * vc);
                }
            }

            for (; i < len; i++)
            {
                float cv = Unsafe.Add(ref c, i);
                float l1 = cv > 0.0f ? l1F : (cv < 0.0f ? -l1F : 0.0f);
                Unsafe.Add(ref d, i) = Unsafe.Add(ref g, i) + l1 + l2F * cv;
            }
        }
    }

    private static void ElasticShrinkDirectCpu(ReadOnlySpan<T> srcSpan, Span<T> dstSpan, T threshold, T shrink)
    {
        int len = srcSpan.Length;
        if (len == 0) return;

        if (typeof(T) == typeof(double))
        {
            ref double s = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            double l1Thresh = Unsafe.As<T, double>(ref threshold);
            double l2Shrink = Unsafe.As<T, double>(ref shrink);
            int i = 0;
            int width = System.Numerics.Vector<double>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= width)
            {
                var vZero = System.Numerics.Vector<double>.Zero;
                var vThresh = new System.Numerics.Vector<double>(l1Thresh);
                var vShrink = new System.Numerics.Vector<double>(l2Shrink);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref s, i)));
                    var vAbs = System.Numerics.Vector.Abs(vv);
                    var vMag = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vAbs, vThresh),
                        vAbs - vThresh,
                        vZero);
                    var vL1 = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vv, vZero),
                        vMag,
                        System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.LessThan(vv, vZero),
                            -vMag,
                            vZero));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref d, i)), vL1 * vShrink);
                }
            }

            for (; i < len; i++)
            {
                double v = Unsafe.Add(ref s, i);
                double abs = Math.Abs(v);
                double mag = abs > l1Thresh ? abs - l1Thresh : 0.0;
                double l1Res = v > 0.0 ? mag : (v < 0.0 ? -mag : 0.0);
                Unsafe.Add(ref d, i) = l1Res * l2Shrink;
            }
        }
        else
        {
            float threshF = Unsafe.As<T, float>(ref threshold);
            float shrinkF = Unsafe.As<T, float>(ref shrink);
            ref float s = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            int i = 0;
            int width = System.Numerics.Vector<float>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= width)
            {
                var vZero = System.Numerics.Vector<float>.Zero;
                var vThresh = new System.Numerics.Vector<float>(threshF);
                var vShrink = new System.Numerics.Vector<float>(shrinkF);
                int limit = len - width;
                for (; i <= limit; i += width)
                {
                    var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref s, i)));
                    var vAbs = System.Numerics.Vector.Abs(vv);
                    var vMag = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vAbs, vThresh),
                        vAbs - vThresh,
                        vZero);
                    var vL1 = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(vv, vZero),
                        vMag,
                        System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.LessThan(vv, vZero),
                            -vMag,
                            vZero));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref d, i)), vL1 * vShrink);
                }
            }

            for (; i < len; i++)
            {
                float v = Unsafe.Add(ref s, i);
                float abs = Math.Abs(v);
                float mag = abs > threshF ? abs - threshF : 0.0f;
                float l1Res = v > 0.0f ? mag : (v < 0.0f ? -mag : 0.0f);
                Unsafe.Add(ref d, i) = l1Res * shrinkF;
            }
        }
    }
}
