namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// The classical decomposition by moving averages, computed as statsmodels' <c>seasonal_decompose</c>: the trend is a filter of
/// the series, the season the mean of each phase of what the trend leaves, centred on zero (additive) or one
/// (multiplicative), and the residual the rest.
/// </summary>
internal static class MovingAverageDecomposition
{
    /// <summary>Splits <paramref name="y"/>. Trend and residual are NaN where the filter reaches past the series, unless
    /// <paramref name="extrapolateTrend"/> is positive.</summary>
    internal static (double[] Trend, double[] Seasonal, double[] Residual) Split(
        double[] y, int period, double[]? filter, bool twoSided, int extrapolateTrend, bool multiplicative)
    {
        int n = y.Length;
        double[] trend = Filter(y, filter ?? SeasonalAverage(period), twoSided);
        bool[] filled = trend.Select(double.IsNaN).ToArray();
        if (extrapolateTrend > 0)
        {
            Extrapolate(trend, Math.Min(extrapolateTrend, n - 1) + 1);
        }

        var sums = new double[period];
        var counts = new int[period];
        for (int t = 0; t < n; t++)
        {
            if (double.IsNaN(trend[t])) continue;
            // The observations are positive, so a ratio to a trend below zero has no meaning. statsmodels divides by it and
            // returns seasonal factors that are wrong everywhere.
            if (multiplicative && (trend[t] <= 0.0 || double.IsInfinity(trend[t])))
            {
                string reason = filled[t]
                    ? "ExtrapolateTrend continues the trend there along a straight line. Set it to 0"
                    : "The weights of the filter give this value. Use weights that are not negative and not all zero";
                throw new ArgumentException(
                    $"A multiplicative trend must be finite and positive, but is {trend[t]} at index {t}. {reason}, or use AdditiveDecomposition.");
            }
            sums[t % period] += multiplicative ? y[t] / trend[t] : y[t] - trend[t];
            counts[t % period]++;
        }

        double mean = 0;
        for (int p = 0; p < period; p++)
        {
            if (counts[p] == 0)
            {
                throw new ArgumentException(
                    $"The trend filter leaves no trend value at phase {p} of the seasonal period {period}. Use a longer series, a shorter filter, or ExtrapolateTrend.");
            }

            sums[p] /= counts[p];
            if (multiplicative && (sums[p] == 0.0 || double.IsInfinity(sums[p]) || double.IsNaN(sums[p])))
                throw new ArgumentException($"The trend filter gives no finite nonzero seasonal factor at phase {p}.", nameof(filter));
            mean += sums[p] / period;
        }

        if (multiplicative && (mean == 0.0 || double.IsInfinity(mean) || double.IsNaN(mean)))
            throw new ArgumentException("The trend filter gives no finite nonzero seasonal mean.", nameof(filter));

        var seasonal = new double[n];
        var residual = new double[n];
        for (int t = 0; t < n; t++)
        {
            double phase = sums[t % period];
            seasonal[t] = multiplicative ? phase / mean : phase - mean;
            residual[t] = multiplicative ? y[t] / seasonal[t] / trend[t] : y[t] - trend[t] - seasonal[t];
        }

        return (trend, seasonal, residual);
    }

    /// <summary>The filter that averages one full period: an even period takes half of the points one half period away.</summary>
    private static double[] SeasonalAverage(int period)
    {
        bool even = period % 2 == 0;
        var weights = new double[even ? period + 1 : period];
        for (int k = 0; k < weights.Length; k++)
        {
            weights[k] = (even && (k == 0 || k == period) ? 0.5 : 1.0) / period;
        }

        return weights;
    }

    // The first weight belongs to the newest point, as in statsmodels' convolution_filter.
    private static double[] Filter(double[] y, double[] weights, bool twoSided)
    {
        int n = y.Length, length = weights.Length;
        if (Array.Exists(weights, weight => double.IsNaN(weight) || double.IsInfinity(weight)))
            throw new ArgumentException("The trend filter must contain only finite weights.", nameof(weights));
        if (length > n)
        {
            throw new ArgumentException($"The trend filter has {length} weights, but the series only {n} values.");
        }

        int first = twoSided ? (length + 1) / 2 - 1 : length - 1;
        var trend = new double[n];
        for (int t = 0; t < n; t++)
        {
            int newest = t - first + length - 1;
            if (t < first || newest >= n)
            {
                trend[t] = double.NaN;
                continue;
            }

            double sum = 0;
            for (int k = 0; k < length; k++) sum += weights[k] * y[newest - k];
            trend[t] = sum;
        }

        return trend;
    }

    // Straight lines through the `points` values next to each end. The line at the far end leaves the last value out, as
    // statsmodels does.
    private static void Extrapolate(double[] trend, int points)
    {
        int front = Array.FindIndex(trend, value => !double.IsNaN(value));
        int back = Array.FindLastIndex(trend, value => !double.IsNaN(value));
        (double slope, double level) = Line(trend, front, front + Math.Min(points, back - front));
        for (int t = 0; t < front; t++) trend[t] = level + slope * (t - front);
        int start = Math.Max(front, back - points);
        (slope, level) = Line(trend, start, back);
        for (int t = back + 1; t < trend.Length; t++) trend[t] = level + slope * (t - start);
    }

    /// <summary>The least-squares line through values[from..to), with its level at <paramref name="from"/>; a single value gives a flat line.</summary>
    private static (double Slope, double Level) Line(double[] values, int from, int to)
    {
        int count = to - from;
        if (count < 2)
        {
            return (0.0, values[from]);
        }

        double middle = (count - 1) / 2.0, mean = 0, cross = 0, square = 0;
        for (int i = 0; i < count; i++) mean += values[from + i] / count;
        for (int i = 0; i < count; i++)
        {
            cross += (i - middle) * (values[from + i] - mean);
            square += (i - middle) * (i - middle);
        }

        double slope = cross / square;
        return (slope, mean - slope * middle);
    }
}
