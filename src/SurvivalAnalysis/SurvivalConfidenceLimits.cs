using AiDotNet.Helpers;

namespace AiDotNet.SurvivalAnalysis;

/// <summary>Pointwise confidence limits of a survival curve.</summary>
internal static class SurvivalConfidenceLimits
{
    /// <summary>
    /// The limits on the scale log(-log S), which always stay between 0 and 1.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The delta method gives v = log(-log S) the variance Var(log S) / (log S)². Limits v ± z·se become
    /// S^exp(±z·se) on the scale of S. Var(log S) is Greenwood's sum of d / (r (r - d)) over the event times so far.
    /// </para>
    /// <para>
    /// References: M. Greenwood (1926), "The natural duration of cancer"; J. D. Kalbfleisch, R. L. Prentice (1980), "The
    /// Statistical Analysis of Failure Time Data"; J. P. Klein, M. L. Moeschberger (2003), "Survival Analysis", 4.3.
    /// </para>
    /// </remarks>
    /// <param name="survival">The curve at one time, above 0 and below 1. At 0 and 1 the scale is infinite.</param>
    /// <param name="variance">Greenwood's sum, the variance of log S.</param>
    /// <param name="level">The confidence level, for example 0.95.</param>
    /// <returns>The lower and the upper limit.</returns>
    internal static (double Lower, double Upper) LogLog(double survival, double variance, double level)
    {
        if (!(survival > 0 && survival < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(survival), survival,
                "Log-log limits exist only where the curve is above 0 and below 1.");
        }

        if (!(variance >= 0) || double.IsInfinity(variance))
        {
            throw new ArgumentOutOfRangeException(nameof(variance), variance, "The variance must be finite and not negative.");
        }

        if (!(level > 0 && level < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(level), level, "The confidence level must be between 0 and 1.");
        }

        double z = -StatisticalSpecialFunctions.InverseNormal(0.5 * (1 - level));
        double logSurvival = Math.Log(survival);
        double halfWidth = z * Math.Sqrt(variance) / -logSurvival;
        return (Math.Exp(logSurvival * Math.Exp(halfWidth)), Math.Exp(logSurvival * Math.Exp(-halfWidth)));
    }
}
