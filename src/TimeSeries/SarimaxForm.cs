namespace AiDotNet.TimeSeries;

/// <summary>The orders of a seasonal ARIMA model and its polynomials, multiplied out and differenced.</summary>
internal sealed class SarimaxForm
{
    internal SarimaxForm(int p, int d, int q, int seasonalP, int seasonalD, int seasonalQ, int period)
    {
        bool seasonal = period >= 2;
        P = p;
        D = d;
        Q = q;
        SeasonalP = seasonal ? seasonalP : 0;
        SeasonalD = seasonal ? seasonalD : 0;
        SeasonalQ = seasonal ? seasonalQ : 0;
        Period = seasonal ? period : 0;
        States = Math.Max(P + SeasonalP * Period, Q + SeasonalQ * Period + 1);
        Degree = D + SeasonalD * Period;
    }

    internal int P { get; }
    internal int D { get; }
    internal int Q { get; }
    internal int SeasonalP { get; }
    internal int SeasonalD { get; }
    internal int SeasonalQ { get; }
    internal int Period { get; }

    /// <summary>The size of the ARMA part of the state: max(p + sP, q + sQ + 1).</summary>
    internal int States { get; }

    /// <summary>The number of values the differencing uses up: d + sD.</summary>
    internal int Degree { get; }

    internal int Coefficients => P + Q + SeasonalP + SeasonalQ;

    /// <summary>
    /// The coefficients of (1 + sign·Σ a_i L^i)(1 + sign·Σ b_j L^(sj)) - 1 times sign, padded to the state size: with
    /// sign -1 the autoregressive weights on the lags, with sign +1 the moving-average ones.
    /// </summary>
    internal double[] Product(double[] regular, double[] seasonal, double sign)
    {
        var weights = new double[States];
        for (int i = 0; i < regular.Length; i++) weights[i] += regular[i];
        for (int j = 0; j < seasonal.Length; j++)
        {
            int lag = (j + 1) * Period;
            weights[lag - 1] += seasonal[j];
            for (int i = 0; i < regular.Length; i++) weights[lag + i] += sign * regular[i] * seasonal[j];
        }

        return weights;
    }

    /// <summary>Applies (1 - L)^d (1 - L^s)^D; the result is shorter by <see cref="Degree"/>.</summary>
    internal double[] Difference(double[] series)
    {
        double[] result = series;
        for (int k = 0; k < SeasonalD; k++) result = Difference(result, Period);
        for (int k = 0; k < D; k++) result = Difference(result, 1);
        return result;
    }

    private static double[] Difference(double[] series, int lag)
    {
        var result = new double[Math.Max(series.Length - lag, 0)];
        for (int t = 0; t < result.Length; t++) result[t] = series[t + lag] - series[t];
        return result;
    }
}
