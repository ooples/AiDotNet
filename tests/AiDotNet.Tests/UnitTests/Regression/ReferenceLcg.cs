using System;

namespace AiDotNet.Tests.UnitTests;

/// <summary>
/// The Park-Miller minimal-standard generator (multiplier 48271, modulus 2^31 - 1) with a Box-Muller normal, used to
/// build test data that a Python reference script reproduces bit for bit (integer arithmetic, then one division).
/// </summary>
internal sealed class ReferenceLcg
{
    private long _state;

    public ReferenceLcg(long seed)
    {
        _state = seed;
    }

    /// <summary>A uniform draw in (0, 1).</summary>
    public double Uniform()
    {
        _state = _state * 48271 % 2147483647;
        return _state / 2147483647.0;
    }

    /// <summary>A standard normal draw: sqrt(-2 ln u1) cos(2 pi u2).</summary>
    public double Normal()
    {
        double u1 = Uniform();
        double u2 = Uniform();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    /// <summary>R-squared of <paramref name="predicted"/> against <paramref name="actual"/>.</summary>
    public static double RSquared(double[] actual, double[] predicted)
    {
        double mean = 0;
        foreach (double v in actual) mean += v;
        mean /= actual.Length;
        double residual = 0, total = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            residual += (actual[i] - predicted[i]) * (actual[i] - predicted[i]);
            total += (actual[i] - mean) * (actual[i] - mean);
        }

        return 1 - residual / total;
    }
}
