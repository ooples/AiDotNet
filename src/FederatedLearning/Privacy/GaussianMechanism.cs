using AiDotNet.Extensions;
using AiDotNet.FederatedLearning.Infrastructure;

namespace AiDotNet.FederatedLearning.Privacy;

/// <summary>Clipping and Gaussian noise shared by the differential-privacy mechanisms.</summary>
internal static class GaussianMechanism<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    internal static void ValidateBudget(double epsilon, double delta)
    {
        if (!DifferentialPrivacyMath.IsPositiveFinite(epsilon))
        {
            throw new ArgumentException("Epsilon must be positive and finite.", nameof(epsilon));
        }

        if (!(delta > 0.0 && delta < 1.0))
        {
            throw new ArgumentException("Delta must be in (0, 1).", nameof(delta));
        }
    }

    /// <summary>
    /// The largest L2 distance between two vectors that were both clipped to <paramref name="clipNorm"/>: they can point in
    /// opposite directions. This is the sensitivity when one contribution is replaced by any other.
    /// </summary>
    internal static double ReplacementSensitivity(double clipNorm) => 2.0 * clipNorm;

    /// <summary><paramref name="values"/> scaled to L2 norm at most <paramref name="clipNorm"/>.</summary>
    /// <exception cref="ArgumentException">An entry is NaN or infinite: such a vector cannot be bounded.</exception>
    internal static Vector<T> Clip(Vector<T> values, double clipNorm)
    {
        // The norm and the factor stay in double: in Half a norm above 65504 would be infinite and the factor 0.
        double norm = FederatedTensorMath<T>.ScaledNorm(values);
        if (double.IsNaN(norm) || double.IsInfinity(norm))
        {
            throw new ArgumentException("The values must be finite: a NaN or infinite entry cannot be clipped.", nameof(values));
        }

        return norm > clipNorm
            ? FederatedTensorMath<T>.Scale(values.AsTensor(), clipNorm / norm).ToVector()
            : values.Clone();
    }

    /// <summary>
    /// <paramref name="values"/> plus Gaussian noise that makes a query of the given L2 sensitivity
    /// (<paramref name="epsilon"/>, <paramref name="delta"/>)-differentially private. The caller guarantees the sensitivity.
    /// </summary>
    internal static Vector<T> AddNoise(Vector<T> values, double sensitivity, double epsilon, double delta, Random random)
    {
        double sigma = sensitivity * DifferentialPrivacyMath.GaussianNoiseMultiplier(epsilon, delta);
        var noise = new double[values.Length];
        for (int i = 0; i < noise.Length; i++)
        {
            noise[i] = sigma * random.NextGaussian();
        }

        var noisy = values.Clone();
        var target = noisy.AsWritableSpan();
        NumOps.Add(target, ConversionsHelper.FromDoubles<T>(noise), target);
        return noisy;
    }
}
