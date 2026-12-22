namespace AiDotNet.TimeSeries;

/// <summary>Normal draws and quantiles in double precision, for forecast intervals.</summary>
internal static class NormalDistribution
{
    /// <summary>A standard normal draw (Box-Muller).</summary>
    internal static double Sample(Random random)
    {
        // 1 - u is in (0, 1], so the logarithm is finite.
        double radius = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble()));
        return radius * Math.Cos(2.0 * Math.PI * random.NextDouble());
    }

    /// <summary>The multiplier z for which a standard normal lies within ±z with the given probability.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The probability is not strictly between 0 and 1.</exception>
    internal static double TwoSidedQuantile(double confidence)
    {
        if (!(confidence > 0.0) || !(confidence < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(confidence), confidence, "The confidence must be between 0 and 1.");
        }

        return Quantile(0.5 + confidence / 2.0);
    }

    /// <summary>The quantile of the standard normal distribution (Wichura 1988, algorithm AS 241, PPND16).</summary>
    internal static double Quantile(double p)
    {
        double q = p - 0.5;
        if (Math.Abs(q) <= 0.425)
        {
            double r = 0.180625 - q * q;
            return q * Rational(r,
                3.3871328727963666080, 1.3314166789178437745e+2, 1.9715909503065514427e+3, 1.3731693765509461125e+4,
                4.5921953931549871457e+4, 6.7265770927008700853e+4, 3.3430575583588128105e+4, 2.5090809287301226727e+3,
                4.2313330701600911252e+1, 6.8718700749205790830e+2, 5.3941960214247511077e+3, 2.1213794301586595867e+4,
                3.9307895800092710610e+4, 2.8729085735721942674e+4, 5.2264952788528545610e+3);
        }

        double tail = Math.Sqrt(-Math.Log(q < 0.0 ? p : 1.0 - p));
        double value = tail <= 5.0
            ? Rational(tail - 1.6,
                1.42343711074968357734, 4.63033784615654529590, 5.76949722146069140550, 3.64784832476320460504,
                1.27045825245236838258, 2.41780725177450611770e-1, 2.27238449892691845833e-2, 7.74545014278341407640e-4,
                2.05319162663775882187, 1.67638483018380384940, 6.89767334985100004550e-1, 1.48103976427480074590e-1,
                1.51986665636164571966e-2, 5.47593808499534494600e-4, 1.05075007164441684324e-9)
            : Rational(tail - 5.0,
                6.65790464350110377720, 5.46378491116411436990, 1.78482653991729133580, 2.96560571828504891230e-1,
                2.65321895265761230930e-2, 1.24266094738807843860e-3, 2.71155556874348757815e-5, 2.01033439929228813265e-7,
                5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2, 7.86869131145613259100e-4,
                1.84631831751005468180e-5, 1.42151175831644588870e-7, 2.04426310338993978564e-15);
        return q < 0.0 ? -value : value;
    }

    /// <summary>The linearly interpolated quantile of ascending values (numpy's default).</summary>
    internal static double SortedQuantile(double[] sorted, double probability)
    {
        double position = probability * (sorted.Length - 1);
        int below = Math.Max(0, Math.Min(sorted.Length - 1, (int)Math.Floor(position)));
        int above = Math.Min(sorted.Length - 1, below + 1);
        return sorted[below] + (position - below) * (sorted[above] - sorted[below]);
    }

    /// <summary>
    /// The probability that a standard normal value is at most <paramref name="x"/> (Hart 1968, algorithm 5666, as given by
    /// West 2005; accurate to double precision).
    /// </summary>
    /// <param name="x">The value.</param>
    /// <returns>The probability.</returns>
    internal static double Cumulative(double x)
    {
        double z = Math.Abs(x);
        if (z > 37.0) return x > 0.0 ? 1.0 : 0.0;

        double tail;
        if (z < 7.07106781186547)
        {
            double above = (((((3.52624965998911e-2 * z + 0.700383064443688) * z + 6.37396220353165) * z + 33.912866078383) * z
                + 112.079291497871) * z + 221.213596169931) * z + 220.206867912376;
            double below = ((((((8.83883476483184e-2 * z + 1.75566716318264) * z + 16.064177579207) * z + 86.7807322029461) * z
                + 296.564248779674) * z + 637.333633378831) * z + 793.826512519948) * z + 440.413735824752;
            tail = Math.Exp(-0.5 * z * z) * above / below;
        }
        else
        {
            tail = Math.Exp(-0.5 * z * z) / (z + 1.0 / (z + 2.0 / (z + 3.0 / (z + 4.0 / (z + 0.65))))) / 2.506628274631;
        }

        return x > 0.0 ? 1.0 - tail : tail;
    }

    // (a0 + a1 r + … + a7 r⁷) / (1 + b1 r + … + b7 r⁷)
    private static double Rational(
        double r, double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
        double b1, double b2, double b3, double b4, double b5, double b6, double b7)
        => (((((((a7 * r + a6) * r + a5) * r + a4) * r + a3) * r + a2) * r + a1) * r + a0)
            / (((((((b7 * r + b6) * r + b5) * r + b4) * r + b3) * r + b2) * r + b1) * r + 1.0);
}
