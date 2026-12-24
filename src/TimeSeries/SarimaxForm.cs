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

    /// <summary>
    /// How many of the <see cref="Degree"/> levels the differencing uses up can be told from the observed values. Two values
    /// one season apart, for example, say nothing about the seasons in between when those are never observed.
    /// </summary>
    internal int KnownLevels(bool[] seen)
    {
        // What the differencing removes: for each place in the season a polynomial of degree below D, and the powers of time
        // from D on that they all share.
        int phases = SeasonalD > 0 ? Period : 1, known = 0;
        double Power(int t, int power) => Math.Pow(seen.Length < 2 ? 0.0 : 2.0 * t / (seen.Length - 1.0) - 1.0, power);
        double[][] shared = Enumerable.Range(SeasonalD, D)
            .Select(power => Enumerable.Range(0, seen.Length).Select(t => seen[t] ? Power(t, power) : 0.0).ToArray()).ToArray();
        double[] sizes = Array.ConvertAll(shared, column => column.Sum(value => value * value));
        var directions = new List<(int First, int Step, double[] Values)>();

        bool Add(double[] column, double size, int first, int step)
        {
            // Twice, because one pass of Gram and Schmidt leaves rounding of the size of what it removes.
            for (int pass = 0; pass < 2; pass++)
            {
                foreach (var (from, by, direction) in directions)
                {
                    if (by > 1 && step > 1 && from != first) continue;
                    double along = 0.0;
                    for (int t = from; t < column.Length; t += by) along += direction[t] * column[t];
                    for (int t = from; t < column.Length; t += by) column[t] -= along * direction[t];
                }
            }

            double left = column.Sum(value => value * value);
            if (!(left > 1e-20 * size)) return false;
            directions.Add((first, step, Array.ConvertAll(column, value => value / Math.Sqrt(left))));
            return true;
        }

        for (int phase = 0; phase < phases; phase++)
        {
            for (int power = 0; power < SeasonalD; power++)
            {
                var column = new double[seen.Length];
                for (int t = phase; t < seen.Length; t += phases) if (seen[t]) column[t] = Power(t, power);
                if (Add(column, column.Sum(value => value * value), phase, phases)) known++;
            }
        }

        for (int k = 0; k < shared.Length; k++) if (Add(shared[k], sizes[k], 0, 1)) known++;
        return known;
    }

    private static double[] Difference(double[] series, int lag)
    {
        var result = new double[Math.Max(series.Length - lag, 0)];
        for (int t = 0; t < result.Length; t++) result[t] = series[t + lag] - series[t];
        return result;
    }
}
