using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// The pointwise confidence limits of a survival curve and of a cumulative hazard.
/// </summary>
/// <remarks>
/// The formulas are those of Klein and Moeschberger, Survival Analysis (2003), chapter 4, and of the R package survival.
/// </remarks>
internal static class SurvivalConfidenceLimits
{
    /// <summary>
    /// Greenwood's sum of d / (n (n - d)) up to each time: the variance of log S.
    /// </summary>
    internal static double[] Greenwood(double[] atRisk, double[] events)
    {
        var sums = new double[atRisk.Length];
        double sum = 0.0;
        for (int i = 0; i < sums.Length; i++)
        {
            double n = atRisk[i], d = events[i];
            if (d > 0.0) sum += n > d ? d / (n * (n - d)) : double.PositiveInfinity;
            sums[i] = sum;
        }

        return sums;
    }

    /// <summary>
    /// The limits of a non-increasing survival curve, given the variance of its logarithm at each step.
    /// </summary>
    /// <remarks>
    /// Where the curve is 0 the formulas have no value. The curve can't rise again, so the upper limit of the step before
    /// still holds there; the lower limit is 0.
    /// </remarks>
    internal static (double[] Lower, double[] Upper) Survival(
        double[] survival, double[] variance, double level, SurvivalIntervalType type)
    {
        double z = StatisticalSpecialFunctions.InverseNormal(0.5 + (0.5 * level));
        var lower = new double[survival.Length];
        var upper = new double[survival.Length];
        for (int i = 0; i < survival.Length; i++)
        {
            double s = survival[i];
            if (s >= 1.0)
            {
                lower[i] = upper[i] = 1.0;
            }
            else if (!(s > 0.0) || double.IsInfinity(variance[i]))
            {
                upper[i] = i > 0 ? upper[i - 1] : 1.0;
            }
            else
            {
                (lower[i], upper[i]) = SurvivalAt(s, z * Math.Sqrt(variance[i]), type);
            }
        }

        return (lower, upper);
    }

    private static (double Lower, double Upper) SurvivalAt(double s, double width, SurvivalIntervalType type)
    {
        switch (type)
        {
            case SurvivalIntervalType.Log:
                return (s * Math.Exp(-width), Math.Min(1.0, s * Math.Exp(width)));
            case SurvivalIntervalType.Logit:
                double logit = Math.Log(s / (1.0 - s));
                double shift = width / (1.0 - s);
                return (Logistic(logit - shift), Logistic(logit + shift));
            case SurvivalIntervalType.ArcSine:
                double angle = Math.Asin(Math.Sqrt(s));
                double turn = 0.5 * width * Math.Sqrt(s / (1.0 - s));
                return (SquaredSine(Math.Max(0.0, angle - turn)), SquaredSine(Math.Min(0.5 * Math.PI, angle + turn)));
            case SurvivalIntervalType.Plain:
                return (Math.Max(0.0, s * (1.0 - width)), Math.Min(1.0, s * (1.0 + width)));
            default:
                double logS = Math.Log(s);
                return (Math.Pow(s, Math.Exp(-width / logS)), Math.Pow(s, Math.Exp(width / logS)));
        }
    }

    private static double Logistic(double value) => 1.0 / (1.0 + Math.Exp(-value));

    private static double SquaredSine(double angle) => Math.Sin(angle) * Math.Sin(angle);

    /// <summary>The limits of a cumulative hazard, given its variance at each step.</summary>
    internal static (double[] Lower, double[] Upper) CumulativeHazard(
        double[] hazard, double[] variance, double level, HazardIntervalType type)
    {
        double z = StatisticalSpecialFunctions.InverseNormal(0.5 + (0.5 * level));
        var lower = new double[hazard.Length];
        var upper = new double[hazard.Length];
        for (int i = 0; i < hazard.Length; i++)
        {
            double h = hazard[i];
            if (h > 0.0) (lower[i], upper[i]) = HazardAt(h, z * Math.Sqrt(variance[i]), type);
        }

        return (lower, upper);
    }

    private static (double Lower, double Upper) HazardAt(double h, double width, HazardIntervalType type)
    {
        switch (type)
        {
            case HazardIntervalType.Plain:
                return (Math.Max(0.0, h - width), h + width);
            case HazardIntervalType.ArcSine:
                double angle = Math.Asin(Math.Exp(-0.5 * h));
                double turn = 0.5 * width / Math.Sqrt(Math.Exp(h) - 1.0);
                return (-2.0 * Math.Log(Math.Sin(Math.Min(0.5 * Math.PI, angle + turn))),
                    angle > turn ? -2.0 * Math.Log(Math.Sin(angle - turn)) : double.PositiveInfinity);
            default:
                double factor = Math.Exp(width / h);
                return (h / factor, h * factor);
        }
    }
}
