using AiDotNet.Distributions;

namespace AiDotNet.GaussianProcesses;

/// <summary>What a prior adds to the log marginal likelihood.</summary>
internal static class ParameterPriors
{
    /// <summary>Whether training can start from <paramref name="value"/>.</summary>
    internal static bool Allows(IParametricDistribution<double> prior, double value) => IsUsable(prior.LogPdf(value));

    // The distributions give the smallest or largest number for the logarithm of 0 or of infinity.
    private static bool IsUsable(double logDensity) => Math.Abs(logDensity) < double.MaxValue;

    /// <summary>
    /// The log density at a value above 0 and its slope there, from differences, because the interface has no derivative.
    /// </summary>
    /// <returns>Negative infinity and slope 0 where the density is 0.</returns>
    internal static (double LogDensity, double Slope) At(IParametricDistribution<double> prior, double value)
    {
        double here = prior.LogPdf(value);
        if (!IsUsable(here)) return (double.NegativeInfinity, 0.0);

        double step = 1e-3 * value;
        double farBelow = prior.LogPdf(value - 2.0 * step), below = prior.LogPdf(value - step);
        double above = prior.LogPdf(value + step), farAbove = prior.LogPdf(value + 2.0 * step);
        if (IsUsable(farBelow) && IsUsable(below) && IsUsable(above) && IsUsable(farAbove))
            return (here, (farBelow - 8.0 * below + 8.0 * above - farAbove) / (12.0 * step));

        // Next to the end of the range only one side can be used.
        step = 1e-7 * value;
        above = prior.LogPdf(value + step);
        below = prior.LogPdf(value - step);
        return (here, IsUsable(above) ? (above - here) / step : IsUsable(below) ? (here - below) / step : 0.0);
    }
}
