using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>Prophet's predictions and intervals from fitted coefficients, one set or many draws of them.</summary>
internal sealed class ProphetForecaster
{
    private readonly ProphetDesign _design;
    private readonly bool[] _multiplicative;
    // Every set: the rate, the offset, the changes of rate, the feature coefficients and the noise.
    private readonly double[][] _draws;

    internal ProphetForecaster(ProphetDesign design, double[][] draws)
    {
        (_design, _draws, _multiplicative) = (design, draws, design.Multiplicative());
    }

    private int FirstFeature => ProphetPosterior.FirstChange + _design.Changepoints.Length;

    /// <summary>The prediction and its parts, in the units of the series.</summary>
    internal sealed class Parts
    {
        internal double[] Value = Array.Empty<double>();
        internal double[] Trend = Array.Empty<double>();
    }

    /// <summary>
    /// Predicts the rows. With several draws every part is averaged over them, as prophet does. The multiplicative effects
    /// scale the trend above the floor, which is the curve that was fitted (prophet 1.6.0 scales the floor as well).
    /// </summary>
    internal Parts Predict(ProphetDesign.Rows rows)
    {
        int n = rows.Time.Length;
        double[] trend = new double[n], share = new double[n], added = new double[n];
        foreach (double[] draw in _draws)
        {
            double[] path = ProphetPosterior.Trend(_design.Growth, rows.Time, rows.Capacity, _design.Changepoints, draw);
            for (int i = 0; i < n; i++) trend[i] += path[i] / _draws.Length;
        }

        for (int c = 0; c < _multiplicative.Length; c++)
        {
            double coefficient = 0.0;
            foreach (double[] draw in _draws) coefficient += draw[FirstFeature + c] / _draws.Length;
            double[] sum = _multiplicative[c] ? share : added, feature = rows.Features[c];
            for (int i = 0; i < n; i++) sum[i] += coefficient * feature[i];
        }

        var parts = new Parts { Value = new double[n], Trend = new double[n] };
        for (int i = 0; i < n; i++)
        {
            parts.Trend[i] = trend[i] * _design.Scale + rows.Floor[i];
            parts.Value[i] = (trend[i] * (1.0 + share[i]) + added[i]) * _design.Scale + rows.Floor[i];
        }

        return parts;
    }

    /// <summary>
    /// The range that holds the given share of simulated values. A simulation adds noise to every row, and changes the
    /// rate after the training data as often and as much as it changed within it.
    /// </summary>
    /// <remarks>
    /// This is the simulation of prophet's <c>sample_model</c>. By default prophet 1.6.0 uses a faster approximation that
    /// lets the rate change only at the requested times, spread evenly.
    /// </remarks>
    internal (double[] Lower, double[] Upper) Intervals(ProphetDesign.Rows rows, double width, int samples, int seed)
    {
        int n = rows.Time.Length;
        double end = n == 0 ? 0.0 : rows.Time.Max();
        int perDraw = Math.Max(1, (int)Math.Ceiling(samples / (double)_draws.Length));
        int count = perDraw * _draws.Length;
        int changes = _design.Changepoints.Length;

        // The changes of rate after the training data: a Poisson process with as many per unit of time as there are changepoints.
        var futureTimes = new double[count][];
        var futureChanges = new double[count][];
        for (int s = 0; s < count; s++)
        {
            var random = RandomHelper.CreateSeededRandom(unchecked(seed * 16807 + s));
            var times = new List<double>();
            var sizes = new List<double>();
            double spread = 1e-8;
            for (int j = 0; j < changes; j++) spread += Math.Abs(_draws[s / perDraw][ProphetPosterior.FirstChange + j]) / changes;
            if (_design.Growth != ProphetGrowth.Flat)
            {
                for (double t = 1.0 - Math.Log(1.0 - random.NextDouble()) / changes; t < end; t -= Math.Log(1.0 - random.NextDouble()) / changes)
                {
                    times.Add(t);
                    double u = random.NextDouble() - 0.5;
                    sizes.Add(-spread * Math.Sign(u) * Math.Log(1.0 - 2.0 * Math.Abs(u)));
                }
            }

            futureTimes[s] = times.ToArray();
            futureChanges[s] = sizes.ToArray();
        }

        double[] lower = new double[n], upper = new double[n];
        var noise = RandomHelper.CreateSeededRandom(unchecked(seed * 48271 + 1));
        // The rows in the order of time, so that every simulation only has to move forward.
        int[] order = Enumerable.Range(0, n).OrderBy(i => rows.Time[i]).ToArray();
        var next = new int[count];
        double[] rate = new double[count], offset = new double[count], values = new double[count];
        double[] time = new double[1], capacity = new double[rows.Capacity.Length == 0 ? 0 : 1];
        foreach (int i in order)
        {
            time[0] = rows.Time[i];
            if (capacity.Length > 0) capacity[0] = rows.Capacity[i];
            for (int d = 0; d < _draws.Length; d++)
            {
                double[] draw = _draws[d];
                double share = 0.0, added = 0.0;
                for (int c = 0; c < _multiplicative.Length; c++)
                {
                    double effect = draw[FirstFeature + c] * rows.Features[c][i];
                    if (_multiplicative[c]) share += effect;
                    else added += effect;
                }

                double linear = LinearTrend(draw, time[0]);
                double sigma = draw[draw.Length - 1];
                for (int s = d * perDraw; s < (d + 1) * perDraw; s++)
                {
                    for (; next[s] < futureTimes[s].Length && futureTimes[s][next[s]] < time[0]; next[s]++)
                    {
                        rate[s] += futureChanges[s][next[s]];
                        offset[s] -= futureChanges[s][next[s]] * futureTimes[s][next[s]];
                    }

                    double trend = linear + rate[s] * time[0] + offset[s];
                    if (_design.Growth == ProphetGrowth.Logistic) trend = capacity[0] * ProphetPosterior.Logistic(trend);
                    values[s] = trend * (1.0 + share) + added + sigma * NormalDistribution.Sample(noise);
                }
            }

            var sorted = (double[])values.Clone();
            Array.Sort(sorted);
            lower[i] = Percentile(sorted, 0.5 * (1.0 - width)) * _design.Scale + rows.Floor[i];
            upper[i] = Percentile(sorted, 0.5 * (1.0 + width)) * _design.Scale + rows.Floor[i];
        }

        return (lower, upper);
    }

    // The trend before the logistic curve is applied to it.
    private double LinearTrend(double[] draw, double time)
    {
        if (_design.Growth == ProphetGrowth.Flat) return draw[ProphetPosterior.Offset];
        double value = _design.Growth == ProphetGrowth.Linear
            ? draw[ProphetPosterior.Rate] * time + draw[ProphetPosterior.Offset]
            : draw[ProphetPosterior.Rate] * (time - draw[ProphetPosterior.Offset]);
        for (int j = 0; j < _design.Changepoints.Length; j++)
        {
            if (time > _design.Changepoints[j]) value += draw[ProphetPosterior.FirstChange + j] * (time - _design.Changepoints[j]);
        }

        return value;
    }

    // numpy's percentile: linear between the two nearest order statistics.
    private static double Percentile(double[] sorted, double share)
    {
        double place = share * (sorted.Length - 1);
        int below = (int)Math.Floor(place);
        return below + 1 >= sorted.Length ? sorted[sorted.Length - 1] : sorted[below] + (place - below) * (sorted[below + 1] - sorted[below]);
    }
}
