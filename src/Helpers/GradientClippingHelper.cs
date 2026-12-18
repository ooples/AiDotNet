using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Helpers;

/// <summary>
/// Provides gradient clipping utilities to prevent exploding gradients during training.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> During neural network training, gradients tell us how to adjust
/// weights. Sometimes gradients become extremely large ("exploding gradients"), which can
/// destabilize training. Gradient clipping limits the magnitude of gradients to keep
/// training stable.
///
/// There are two main approaches:
/// - **Clip by Value**: Limits each gradient element to a range (e.g., -1 to 1)
/// - **Clip by Norm**: Scales the entire gradient vector if its norm exceeds a threshold
///
/// The "by norm" approach is generally preferred as it preserves gradient direction.
/// </para>
/// </remarks>
public static class GradientClippingHelper
{
    /// <summary>
    /// Default maximum gradient norm for clipping.
    /// </summary>
    public const double DefaultMaxNorm = 1.0;

    /// <summary>
    /// Default maximum gradient value for value clipping.
    /// </summary>
    public const double DefaultMaxValue = 1.0;

    /// <summary>Scaled L2 norm shared by every clipping path; avoids squaring the largest magnitude.</summary>
    private static double L2Norm<T>(Vector<T> gradients, INumericOperations<T> ops)
    {
        if (gradients.Length == 0) return 0.0;
        if (typeof(T) == typeof(double)) return L2NormDouble(gradients.AsSpan());
        if (typeof(T) == typeof(float)) return L2NormFloat(gradients.AsSpan());
        return L2Norm(Tensor<T>.FromVector(gradients), ops);
    }

    private static double L2Norm<T>(Tensor<T> gradients, INumericOperations<T> ops)
    {
        if (gradients.Length == 0) return 0.0;
        if (AiDotNetEngine.Current is CpuEngine && !GraphMode.IsActive && gradients is not SparseTensor<T> && gradients.IsContiguous)
        {
            if (typeof(T) == typeof(double)) return L2NormDouble(gradients.AsSpan());
            if (typeof(T) == typeof(float)) return L2NormFloat(gradients.AsSpan());
        }

        // Reductions must not overflow merely because a Half vector has more than 65504 elements.
        if (typeof(T) == typeof(Half) || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16))
            return L2Norm(gradients.Cast<float>(), MathHelper.GetNumericOperations<float>());

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var magnitudes = engine.TensorAbs(gradients);
        T maxMagnitude = engine.TensorMaxValue(magnitudes);
        double m = ops.ToDouble(maxMagnitude);
        if (!(m > 0.0) || double.IsInfinity(m))
            return ops.ToDouble(engine.TensorSum(magnitudes));

        // Use division, not multiplication by 1/m: the reciprocal of a finite subnormal can overflow.
        var scaled = engine.TensorDivide(magnitudes, engine.TensorFullLike(magnitudes, maxMagnitude));
        double scaledSum = ops.ToDouble(engine.TensorSum(engine.TensorMultiply(scaled, scaled)));
        return m * Math.Sqrt(scaledSum);
    }

    /// <summary>Combines norms without forming their squares at the original magnitude.</summary>
    private static double CombineNorms(double first, double second)
    {
        if (double.IsNaN(first) || double.IsNaN(second)) return double.NaN;
        double larger = Math.Max(first, second);
        if (larger == 0 || double.IsInfinity(larger)) return larger;
        double ratio = Math.Min(first, second) / larger;
        return larger * Math.Sqrt(1 + ratio * ratio);
    }

    /// <summary>
    /// Clamps every element to [min, max] while letting NaN through unchanged, as the scalar
    /// MathHelper.Clamp comparison chain does.
    /// </summary>
    private static Tensor<T> ClampKeepingNaN<T>(Tensor<T> values, T min, T max)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        return engine.TensorWhere(engine.TensorIsNan(values), values, engine.TensorClamp(values, min, max));
    }

    /// <summary>
    /// Clips by global L2 norm with PyTorch's <c>clip_grad_norm_</c> coefficient, <c>maxNorm / (norm + 1e-6)</c>.
    /// </summary>
    /// <remarks>
    /// The optimizer's vector step uses this rather than <see cref="ClipByNorm{T}(Vector{T}?, double)"/> so it
    /// scales exactly as the tape step and the fused compiled plan do: the textbook <c>maxNorm / norm</c> differs from
    /// them by <c>1e-6 / norm</c>, a 1e-4 relative gap on a gradient of norm 0.01, so the same options trained
    /// different weights through Optimize than through Train.
    /// </remarks>
    internal static Vector<T> ClipByNormPyTorchCoefficient<T>(Vector<T> gradients, double maxNorm)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        double norm = L2Norm(gradients, numOps);
        if (IsUnusableNorm(norm, nameof(ClipByNormPyTorchCoefficient)) || norm <= maxNorm || norm <= 0.0)
            return gradients;
        return gradients.Multiply(numOps.FromDouble(maxNorm / (norm + 1e-6)));
    }

    /// <summary>True when a norm cannot be used to scale, having reported why.</summary>
    /// <remarks>
    /// The non-finite branch used to return the gradients untouched and say nothing. Its caller in
    /// this codebase, GradientBasedOptimizerBase.ApplyGradientClipping, has no guard of its own, so a
    /// poisoned step went straight into the update with no signal that the safeguard had declined to
    /// act. Clipping cannot repair gradients that are already non-finite -- but it can say so.
    /// </remarks>
    private static bool IsUnusableNorm(double norm, string operation)
    {
        if (!double.IsNaN(norm) && !double.IsInfinity(norm)) return false;

        System.Diagnostics.Trace.TraceWarning(
            $"AiDotNet.GradientClippingHelper.{operation}: gradient norm is {norm}, so the gradients " +
            "were left unclipped. They are already non-finite before clipping; scaling by a degenerate " +
            "factor would turn that into silently zeroed or NaN updates.");

        return true;
    }

    /// <summary>
    /// Clips gradient values to a specified range [-maxValue, maxValue].
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradients">The gradient vector to clip.</param>
    /// <param name="maxValue">Maximum absolute value for any gradient element.</param>
    /// <returns>A new vector with clipped gradients.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the simplest form of gradient clipping.
    /// Each gradient value is independently limited to the range [-maxValue, maxValue].
    /// For example, with maxValue=1.0, a gradient of 5.0 becomes 1.0, and -3.0 becomes -1.0.
    /// </para>
    /// </remarks>
    public static Vector<T>? ClipByValue<T>(Vector<T>? gradients, double maxValue = DefaultMaxValue)
    {
        if (gradients == null) return null;

        if (typeof(T) == typeof(double))
        {
            return ClampDouble(gradients, -maxValue, maxValue);
        }

        if (typeof(T) == typeof(float))
        {
            return ClampFloat(gradients, (float)(-maxValue), (float)maxValue);
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        T maxVal = numOps.FromDouble(maxValue);
        T minVal = numOps.FromDouble(-maxValue);

        return ClampKeepingNaN(Tensor<T>.FromVector(gradients), minVal, maxVal).ToVector();
    }

    /// <summary>
    /// Clips gradient values to a specified range [-maxValue, maxValue] in place.
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradients">The gradient vector to clip (modified in place).</param>
    /// <param name="maxValue">Maximum absolute value for any gradient element.</param>
    public static void ClipByValueInPlace<T>(Vector<T> gradients, double maxValue = DefaultMaxValue)
    {
        if (gradients == null) return;

        if (typeof(T) == typeof(double))
        {
            ClampInPlaceDouble(gradients.AsWritableSpan(), -maxValue, maxValue);
            return;
        }

        if (typeof(T) == typeof(float))
        {
            ClampInPlaceFloat(gradients.AsWritableSpan(), (float)(-maxValue), (float)maxValue);
            return;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        T maxVal = numOps.FromDouble(maxValue);
        T minVal = numOps.FromDouble(-maxValue);

        ClampKeepingNaN(Tensor<T>.FromVector(gradients), minVal, maxVal).AsSpan()
            .CopyTo(gradients.AsWritableSpan());
    }

    /// <summary>
    /// Clips gradients by their L2 norm (global norm clipping).
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradients">The gradient vector to clip.</param>
    /// <param name="maxNorm">Maximum L2 norm for the gradient vector.</param>
    /// <returns>A new vector with clipped gradients.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the preferred gradient clipping method.
    /// Instead of clipping each value independently, we look at the total "length"
    /// (norm) of the gradient vector. If it exceeds maxNorm, we scale the entire
    /// vector down proportionally.
    ///
    /// This preserves the direction of the gradient while limiting its magnitude,
    /// which typically leads to better training behavior.
    ///
    /// Formula: if ||g|| > maxNorm, then g = g * (maxNorm / ||g||)
    /// </para>
    /// </remarks>
    public static Vector<T>? ClipByNorm<T>(Vector<T>? gradients, double maxNorm = DefaultMaxNorm)
    {
        if (gradients == null) return null;

        var numOps = MathHelper.GetNumericOperations<T>();

        // ACCUMULATE IN DOUBLE, NOT IN T. Summing squares in T overflows for a
        // large float gradient vector: norm becomes +Infinity, the threshold test
        // below PASSES, scale becomes maxNorm/Infinity = 0, and any non-finite
        // element then yields Infinity * 0 = NaN -- so enabling clipping POISONED
        // the gradients that it was turned on to protect. Measured on
        // TableTransformer: green without clipping, "L2 distance = NaN ... collapsed
        // to a uniform-output state" with it. The tape-path clipper in
        // GradientBasedOptimizerBase already accumulates in double and guards the
        // non-finite cases; this is the same computation and needs the same care.
        double norm = L2Norm(gradients, numOps);

        // A norm that is zero or non-finite has no meaningful direction to
        // preserve, so scaling is skipped rather than applied with a degenerate
        // factor. Returning the gradients untouched leaves the caller exactly as
        // well off as clipping being disabled.
        // `norm <= 0.0` rather than `norm == 0.0`: the norm is a square root of a sum of squares, so
        // it is never negative, which makes the two tests equivalent here -- without the exact
        // float-equality that CodeQL flags. The clause is not redundant with `norm <= maxNorm`; it is
        // what stops a caller-supplied negative maxNorm from producing a -Infinity scale.
        if (IsUnusableNorm(norm, nameof(ClipByNorm)) || norm <= maxNorm || norm <= 0.0)
        {
            return gradients.Clone();
        }

        // Scale gradients
        T scale = numOps.FromDouble(maxNorm / norm);
        return AiDotNetEngine.Current.Multiply(gradients, scale);
    }

    /// <summary>
    /// Clips gradients by their L2 norm in place.
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradients">The gradient vector to clip (modified in place).</param>
    /// <param name="maxNorm">Maximum L2 norm for the gradient vector.</param>
    /// <returns>True if clipping was applied, false otherwise.</returns>
    public static bool ClipByNormInPlace<T>(Vector<T> gradients, double maxNorm = DefaultMaxNorm)
    {
        if (gradients == null) return false;

        var numOps = MathHelper.GetNumericOperations<T>();

        // Accumulated in double for the reason given in ClipByNorm above: a T-typed
        // sum of squares overflows on large float gradients, and the resulting
        // Infinity norm turns clipping into a NaN generator instead of a safeguard.
        double norm = L2Norm(gradients, numOps);

        // No meaningful direction to preserve -- leave the gradients alone.
        // See ClipByNorm above for why this is `norm <= 0.0` and not `norm == 0.0`.
        if (IsUnusableNorm(norm, nameof(ClipByNormInPlace)) || norm <= maxNorm || norm <= 0.0)
        {
            return false;
        }

        // Scale gradients in place
        if (typeof(T) == typeof(double))
        {
            ScaleInPlaceDouble(gradients.AsWritableSpan(), maxNorm / norm);
            return true;
        }

        if (typeof(T) == typeof(float))
        {
            ScaleInPlaceFloat(gradients.AsWritableSpan(), (float)(maxNorm / norm));
            return true;
        }

        T scale = numOps.FromDouble(maxNorm / norm);
        AiDotNetEngine.Current.Multiply(gradients, scale).AsSpan().CopyTo(gradients.AsWritableSpan());

        return true;
    }

    /// <summary>
    /// Clips gradients by global norm across multiple gradient vectors.
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradientsList">List of gradient vectors to clip together.</param>
    /// <param name="maxNorm">Maximum global L2 norm.</param>
    /// <returns>A list of clipped gradient vectors.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> When training a neural network with multiple layers,
    /// each layer has its own gradients. Global norm clipping computes the norm across
    /// ALL gradients and scales them all together. This ensures consistent clipping
    /// behavior across the entire network.
    /// </para>
    /// </remarks>
    public static List<Vector<T>>? ClipByGlobalNorm<T>(List<Vector<T>>? gradientsList, double maxNorm = DefaultMaxNorm)
    {
        if (gradientsList == null || gradientsList.Count == 0)
            return gradientsList;

        var numOps = MathHelper.GetNumericOperations<T>();

        // Compute global L2 norm
        double globalNorm = 0.0;
        foreach (var gradients in gradientsList)
        {
            if (gradients == null) continue;
            globalNorm = CombineNorms(globalNorm, L2Norm(gradients, numOps));
        }

        // If global norm is below threshold, or is not a number that can scale anything, return clones.
        // Nulls are dropped here, exactly as the scaling path below drops them: the two paths used to
        // disagree -- this one preserved a null as a null entry, the other skipped it -- so the length
        // of the returned list depended on whether clipping happened to fire, and a caller indexing it
        // against its layers got a different answer each way.
        if (IsUnusableNorm(globalNorm, nameof(ClipByGlobalNorm)) || globalNorm <= maxNorm)
        {
            var clones = new List<Vector<T>>(gradientsList.Count);
            foreach (var gradients in gradientsList)
            {
                if (gradients == null) continue;
                clones.Add(gradients.Clone());
            }

            return clones;
        }

        // Scale all gradients
        T scale = numOps.FromDouble(maxNorm / globalNorm);
        var clippedList = new List<Vector<T>>(gradientsList.Count);
        foreach (var gradients in gradientsList)
        {
            if (gradients == null)
            {
                continue;
            }

            clippedList.Add(AiDotNetEngine.Current.Multiply(gradients, scale));
        }

        return clippedList;
    }

    /// <summary>
    /// Clips tensor gradients by their L2 norm.
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradients">The gradient tensor to clip.</param>
    /// <param name="maxNorm">Maximum L2 norm.</param>
    /// <returns>A new tensor with clipped gradients.</returns>
    public static Tensor<T>? ClipByNorm<T>(Tensor<T>? gradients, double maxNorm = DefaultMaxNorm)
    {
        if (gradients == null) return null;

        var numOps = MathHelper.GetNumericOperations<T>();

        // Compute L2 norm
        double norm = L2Norm(gradients, numOps);

        // If norm is below threshold, or cannot scale anything, return clone
        if (IsUnusableNorm(norm, nameof(ClipByNorm)) || norm <= maxNorm)
        {
            return (Tensor<T>)gradients.Clone();
        }

        // Scale gradients
        T scale = numOps.FromDouble(maxNorm / norm);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AiDotNetEngine.Current.TensorMultiplyScalar(gradients, scale);
    }

    /// <summary>
    /// Computes the L2 norm of a gradient vector.
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradients">The gradient vector.</param>
    /// <returns>The L2 norm.</returns>
    public static T ComputeNorm<T>(Vector<T> gradients)
    {
        if (gradients == null)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            return numOps.Zero;
        }

        var ops = MathHelper.GetNumericOperations<T>();

        // Double accumulation for the reason given on L2Norm. AreGradientsExploding and
        // ClipAdaptive both build on this, so a T-typed sum that overflowed made the explosion
        // DETECTOR report on its own overflow rather than on the gradients.
        return ops.FromDouble(L2Norm(gradients, ops));
    }

    /// <summary>
    /// Computes the global L2 norm across multiple gradient vectors.
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradientsList">List of gradient vectors.</param>
    /// <returns>The global L2 norm.</returns>
    public static T ComputeGlobalNorm<T>(List<Vector<T>> gradientsList)
    {
        var numOps = MathHelper.GetNumericOperations<T>();

        if (gradientsList == null || gradientsList.Count == 0)
            return numOps.Zero;

        double globalNorm = 0.0;
        foreach (var gradients in gradientsList)
        {
            if (gradients == null) continue;
            globalNorm = CombineNorms(globalNorm, L2Norm(gradients, numOps));
        }

        return numOps.FromDouble(globalNorm);
    }

    /// <summary>
    /// Applies adaptive gradient clipping based on parameter norm.
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradients">The gradient vector.</param>
    /// <param name="parameters">The corresponding parameter vector.</param>
    /// <param name="clipRatio">Ratio threshold for clipping (e.g., 0.01 means gradient norm should not exceed 1% of parameter norm).</param>
    /// <returns>Clipped gradients.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Adaptive gradient clipping (AGC) scales the clipping threshold
    /// based on the magnitude of the parameters themselves. This is useful because large parameters
    /// can tolerate larger gradients without destabilizing, while small parameters need tighter
    /// gradient bounds.
    ///
    /// This technique was introduced in the NFNet paper and can help train very deep networks
    /// without batch normalization.
    /// </para>
    /// </remarks>
    public static Vector<T>? ClipAdaptive<T>(Vector<T>? gradients, Vector<T>? parameters, double clipRatio = 0.01)
    {
        if (gradients == null || parameters == null)
            return gradients;

        if (gradients.Length != parameters.Length)
            throw new ArgumentException("Gradients and parameters must have the same length");

        var numOps = MathHelper.GetNumericOperations<T>();

        // Compute parameter norm
        T paramNorm = ComputeNorm(parameters);
        T gradNorm = ComputeNorm(gradients);

        // Compute adaptive threshold
        T clipRatioT = numOps.FromDouble(clipRatio);
        T maxGradNorm = numOps.Multiply(paramNorm, clipRatioT);

        // Ensure minimum threshold
        T minThreshold = numOps.FromDouble(1e-3);
        if (numOps.LessThan(maxGradNorm, minThreshold))
            maxGradNorm = minThreshold;

        // Clip if needed
        if (!numOps.GreaterThan(gradNorm, maxGradNorm))
            return gradients.Clone();

        T scale = numOps.Divide(maxGradNorm, gradNorm);
        return AiDotNetEngine.Current.Multiply(gradients, scale);
    }

    /// <summary>
    /// Detects if gradients are exploding (have very large values).
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradients">The gradient vector to check.</param>
    /// <param name="threshold">Threshold for considering gradients as exploding.</param>
    /// <returns>True if gradients appear to be exploding.</returns>
    public static bool AreGradientsExploding<T>(Vector<T> gradients, double threshold = 1e6)
    {
        if (gradients == null) return false;

        var numOps = MathHelper.GetNumericOperations<T>();
        T norm = ComputeNorm(gradients);

        return numOps.GreaterThan(norm, numOps.FromDouble(threshold)) ||
               NumericalStabilityHelper.ContainsNaN(gradients) ||
               NumericalStabilityHelper.ContainsInfinity(gradients);
    }

    /// <summary>
    /// Detects if gradients are vanishing (have very small values).
    /// </summary>
    /// <typeparam name="T">The numeric type.</typeparam>
    /// <param name="gradients">The gradient vector to check.</param>
    /// <param name="threshold">Threshold for considering gradients as vanishing.</param>
    /// <returns>True if gradients appear to be vanishing.</returns>
    public static bool AreGradientsVanishing<T>(Vector<T> gradients, double threshold = 1e-7)
    {
        if (gradients == null) return true;

        var numOps = MathHelper.GetNumericOperations<T>();
        T norm = ComputeNorm(gradients);

        return numOps.LessThan(norm, numOps.FromDouble(threshold));
    }

    private static double L2NormDouble<T>(ReadOnlySpan<T> span)
    {
        int n = span.Length;
        ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
        double maxMag = 0.0;
        for (int i = 0; i < n; i++)
        {
            double v = Math.Abs(Unsafe.Add(ref r, i));
            if (double.IsNaN(v)) return double.NaN;
            if (v > maxMag) maxMag = v;
        }

        if (maxMag == 0.0 || double.IsInfinity(maxMag)) return maxMag;

        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int j = 0;
        int limit = n - 3;
        for (; j < limit; j += 4)
        {
            double q0 = Math.Abs(Unsafe.Add(ref r, j)) / maxMag;
            double q1 = Math.Abs(Unsafe.Add(ref r, j + 1)) / maxMag;
            double q2 = Math.Abs(Unsafe.Add(ref r, j + 2)) / maxMag;
            double q3 = Math.Abs(Unsafe.Add(ref r, j + 3)) / maxMag;
            s0 += q0 * q0;
            s1 += q1 * q1;
            s2 += q2 * q2;
            s3 += q3 * q3;
        }

        for (; j < n; j++)
        {
            double q = Math.Abs(Unsafe.Add(ref r, j)) / maxMag;
            s0 += q * q;
        }

        return maxMag * Math.Sqrt((s0 + s1) + (s2 + s3));
    }

    private static double L2NormFloat<T>(ReadOnlySpan<T> span)
    {
        int n = span.Length;
        ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
        double maxMag = 0.0;
        for (int i = 0; i < n; i++)
        {
            double v = Math.Abs((double)Unsafe.Add(ref r, i));
            if (double.IsNaN(v)) return double.NaN;
            if (v > maxMag) maxMag = v;
        }

        if (maxMag == 0.0 || double.IsInfinity(maxMag)) return maxMag;

        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int j = 0;
        int limit = n - 3;
        for (; j < limit; j += 4)
        {
            double q0 = Math.Abs((double)Unsafe.Add(ref r, j)) / maxMag;
            double q1 = Math.Abs((double)Unsafe.Add(ref r, j + 1)) / maxMag;
            double q2 = Math.Abs((double)Unsafe.Add(ref r, j + 2)) / maxMag;
            double q3 = Math.Abs((double)Unsafe.Add(ref r, j + 3)) / maxMag;
            s0 += q0 * q0;
            s1 += q1 * q1;
            s2 += q2 * q2;
            s3 += q3 * q3;
        }

        for (; j < n; j++)
        {
            double q = Math.Abs((double)Unsafe.Add(ref r, j)) / maxMag;
            s0 += q * q;
        }

        return maxMag * Math.Sqrt((s0 + s1) + (s2 + s3));
    }

    private static Vector<T> ClampDouble<T>(Vector<T> source, double min, double max)
    {
        int n = source.Length;
        var result = new Vector<T>(n);
        if (n == 0) return result;
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(source.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        for (int i = 0; i < n; i++)
        {
            double v = Unsafe.Add(ref src, i);
            if (v < min) v = min;
            else if (v > max) v = max;
            Unsafe.Add(ref dst, i) = v;
        }

        return result;
    }

    private static Vector<T> ClampFloat<T>(Vector<T> source, float min, float max)
    {
        int n = source.Length;
        var result = new Vector<T>(n);
        if (n == 0) return result;
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(source.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        for (int i = 0; i < n; i++)
        {
            float v = Unsafe.Add(ref src, i);
            if (v < min) v = min;
            else if (v > max) v = max;
            Unsafe.Add(ref dst, i) = v;
        }

        return result;
    }

    private static void ClampInPlaceDouble<T>(Span<T> span, double min, double max)
    {
        int n = span.Length;
        ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
        for (int i = 0; i < n; i++)
        {
            ref double cell = ref Unsafe.Add(ref r, i);
            double v = cell;
            if (v < min) cell = min;
            else if (v > max) cell = max;
        }
    }

    private static void ClampInPlaceFloat<T>(Span<T> span, float min, float max)
    {
        int n = span.Length;
        ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
        for (int i = 0; i < n; i++)
        {
            ref float cell = ref Unsafe.Add(ref r, i);
            float v = cell;
            if (v < min) cell = min;
            else if (v > max) cell = max;
        }
    }

    private static void ScaleInPlaceDouble<T>(Span<T> span, double scale)
    {
        int n = span.Length;
        ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
        for (int i = 0; i < n; i++)
        {
            Unsafe.Add(ref r, i) *= scale;
        }
    }

    private static void ScaleInPlaceFloat<T>(Span<T> span, float scale)
    {
        int n = span.Length;
        ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
        for (int i = 0; i < n; i++)
        {
            Unsafe.Add(ref r, i) *= scale;
        }
    }
}
