using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// A seasonal ARIMA model (p, d, q)(P, D, Q) without a constant, as X-13ARIMA-SEATS fits it.
/// </summary>
internal sealed class SeasonalArima
{
    private SeasonalArima(int period, int d, int seasonalD, ArimaMaximumLikelihood.Result fit)
    {
        Period = period;
        D = d;
        SeasonalD = seasonalD;
        Ar = fit.Ar;
        SeasonalAr = fit.SeasonalAr;
        Ma = fit.Ma;
        SeasonalMa = fit.SeasonalMa;
        LogLikelihood = fit.LogLikelihood;
    }

    /// <summary>A model with given coefficients: AR polynomials 1 - φB - …, MA polynomials 1 + θB + ….</summary>
    internal SeasonalArima(int period, double[] ar, int d, double[] ma, double[] seasonalAr, int seasonalD, double[] seasonalMa)
        : this(period, d, seasonalD, new ArimaMaximumLikelihood.Result { Ar = ar, Ma = ma, SeasonalAr = seasonalAr, SeasonalMa = seasonalMa })
    {
    }

    internal int Period { get; }

    internal int D { get; }

    internal int SeasonalD { get; }

    internal double[] Ar { get; }

    internal double[] SeasonalAr { get; }

    internal double[] Ma { get; }

    internal double[] SeasonalMa { get; }

    internal double LogLikelihood { get; }

    /// <summary>Fits the model by exact maximum likelihood; null when that isn't possible.</summary>
    internal static SeasonalArima? Fit(
        double[] series, int period, (int P, int D, int Q) regular, (int P, int D, int Q) seasonal, int maxIterations, double tolerance)
    {
        double[] changes = series;
        for (int i = 0; i < regular.D; i++) changes = ArimaEstimation.Difference(changes, 1);
        for (int i = 0; i < seasonal.D; i++) changes = ArimaEstimation.Difference(changes, period);
        if (changes.Length <= regular.P + regular.Q + (seasonal.P + seasonal.Q) * Math.Max(period, 1) + 1) return null;
        ArmaFit start = ArimaEstimation.FitArma(
            changes, ArimaEstimation.Lags(regular.P, seasonal.P, period), ArimaEstimation.Lags(regular.Q, seasonal.Q, period),
            constant: false, maxIterations, tolerance);
        ArimaMaximumLikelihood.Result? fit = ArimaMaximumLikelihood.Fit(
            changes, start.Ar.Take(regular.P).ToArray(), start.Ar.Skip(regular.P).ToArray(),
            start.Ma.Take(regular.Q).ToArray(), start.Ma.Skip(regular.Q).ToArray(), period, constant: false, maxIterations, tolerance);
        return fit is null ? null : new SeasonalArima(period, regular.D, seasonal.D, fit);
    }

    /// <summary>
    /// The AICC of the model for the series and for its logarithms, both on the scale of the series; null when a fit fails.
    /// </summary>
    internal static (double Plain, double Log)? TransformationCriteria(
        double[] series, int period, (int P, int D, int Q) regular, (int P, int D, int Q) seasonal, int maxIterations, double tolerance)
    {
        double[] logs = Array.ConvertAll(series, Math.Log);
        SeasonalArima? plain = Fit(series, period, regular, seasonal, maxIterations, tolerance);
        SeasonalArima? log = Fit(logs, period, regular, seasonal, maxIterations, tolerance);
        if (plain is null || log is null) return null;

        // The density of the values is that of their logarithms divided by the values.
        int lost = regular.D + seasonal.D * period;
        double parameters = 1.0 + regular.P + regular.Q + seasonal.P + seasonal.Q, n = series.Length - lost;
        double penalty = 2.0 * parameters * n / (n - parameters - 1.0);
        return (penalty - 2.0 * plain.LogLikelihood, penalty - 2.0 * (log.LogLikelihood - logs.Skip(lost).Sum()));
    }

    /// <summary>
    /// Whether logarithms suit the series, by X-13's rule: yes, unless the model without them is better by more than 2.
    /// </summary>
    internal static bool PrefersLogarithms((double Plain, double Log) criteria) => criteria.Plain - criteria.Log >= -2.0;
}
