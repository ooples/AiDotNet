using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>Prophet's predictions and intervals from fitted coefficients, one set or many draws of them.</summary>
internal sealed class ProphetForecaster
{
    private readonly ProphetDesign _design;
    private readonly bool[] _multiplicative;
    // Every set: the rate, the offset, the changes of rate, the feature coefficients and the noise.
    private readonly double[][] _draws;
    // Whether to predict as prophet 1.6.0 does by default, with the two differences from its fit and its simulation.
    private readonly bool _asProphet;
    // The rows, one after another, of the lower triangular factor of the coefficients' precision; empty to take the fitted
    // curve as known.
    private readonly double[] _curvature;

    internal ProphetForecaster(ProphetDesign design, double[][] draws, bool asProphet = false, double[]? curvature = null)
    {
        (_design, _draws, _multiplicative, _asProphet) = (design, draws, design.Multiplicative(), asProphet);
        _curvature = curvature ?? Array.Empty<double>();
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
    /// scale the trend above the floor, which is the curve that was fitted; prophet 1.6.0 scales the floor as well.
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
            parts.Value[i] = (trend[i] * (1.0 + share[i]) + added[i]) * _design.Scale + Base(rows.Floor[i], share[i]);
        }

        return parts;
    }

    /// <summary>
    /// The range that holds the given share of simulated values. A simulation adds noise to every row, and changes the
    /// rate after the training data as often and as much as it changed within it.
    /// </summary>
    /// <remarks>
    /// This is the simulation of prophet's <c>sample_model</c>. By default prophet 1.6.0 uses a faster approximation
    /// (<c>sample_model_vectorized</c>) that lets the rate change only at the requested times, taken as evenly spaced.
    /// </remarks>
    internal (double[] Lower, double[] Upper) Intervals(ProphetDesign.Rows rows, double width, int samples, int seed)
    {
        int n = rows.Time.Length;
        double end = n == 0 ? 0.0 : rows.Time.Max();
        int perDraw = Math.Max(1, (int)Math.Ceiling(samples / (double)_draws.Length));
        int count = perDraw * _draws.Length;
        if (_asProphet) return GridIntervals(rows, width, count, perDraw, seed);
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
                    sizes.Add(Laplace(random, spread));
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
                (double share, double added) = Effects(draw, rows, i);
                double linear = LinearTrend(draw, time[0]);
                double sigma = Noise(draw, rows, i, share);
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

            (lower[i], upper[i]) = Range(values, width, _design.Scale, rows.Floor[i]);
        }

        return (lower, upper);
    }

    // The part of a prediction the floor contributes.
    private double Base(double floor, double share) => _asProphet ? floor * (1.0 + share) : floor;

    // The standard deviation of a value around the simulated curve: the noise and, when it is asked for, the uncertainty of
    // the fitted curve at the row, g'·inverse(L·L')·g with g the change of the curve with each coefficient. An interval looks
    // at one row at a time, so both can be drawn together.
    private double Noise(double[] draw, ProphetDesign.Rows rows, int row, double share)
    {
        double sigma = draw[draw.Length - 1];
        if (_curvature.Length == 0) return sigma;
        double time = rows.Time[row], level = LinearTrend(draw, time), slope = 1.0 + share;
        bool flat = _design.Growth == ProphetGrowth.Flat, logistic = _design.Growth == ProphetGrowth.Logistic;
        if (logistic)
        {
            double part = ProphetPosterior.Logistic(level);
            level = rows.Capacity[row] * part;
            slope *= level * (1.0 - part);
        }

        var change = new double[draw.Length - 1];
        change[ProphetPosterior.Rate] = flat ? 0.0 : slope * (logistic ? time - draw[ProphetPosterior.Offset] : time);
        change[ProphetPosterior.Offset] = logistic ? -draw[ProphetPosterior.Rate] * slope : slope;
        for (int j = 0; j < _design.Changepoints.Length && !flat; j++)
        {
            change[ProphetPosterior.FirstChange + j] = slope * Math.Max(0.0, time - _design.Changepoints[j]);
        }

        for (int c = 0; c < _multiplicative.Length; c++)
        {
            change[FirstFeature + c] = rows.Features[c][row] * (_multiplicative[c] ? level : 1.0);
        }

        double variance = sigma * sigma;
        for (int a = 0, start = 0; a < change.Length; start += ++a)
        {
            for (int c = 0; c < a; c++) change[a] -= _curvature[start + c] * change[c];
            change[a] /= _curvature[start + a];
            variance += change[a] * change[a];
        }

        return Math.Sqrt(variance);
    }

    private (double Share, double Added) Effects(double[] draw, ProphetDesign.Rows rows, int row)
    {
        double share = 0.0, added = 0.0;
        for (int c = 0; c < _multiplicative.Length; c++)
        {
            double effect = draw[FirstFeature + c] * rows.Features[c][row];
            if (_multiplicative[c]) share += effect;
            else added += effect;
        }

        return (share, added);
    }

    private static (double Lower, double Upper) Range(double[] values, double width, double scale, double floor)
    {
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        return (Percentile(sorted, 0.5 * (1.0 - width)) * scale + floor, Percentile(sorted, 0.5 * (1.0 + width)) * scale + floor);
    }

    // One simulated trend of the approximation: its rate, for a logistic trend the correction of its offset, and the change
    // of rate drawn at the row before.
    private struct GridPath
    {
        internal double Rate, Offset, Shift;
    }

    /// <summary>
    /// The intervals of prophet 1.6.0's default approximation, reproduced as it is: the rows after the training data are
    /// taken as evenly spaced, the rate can change at each of them, and half of a change waits for the next row.
    /// </summary>
    private (double[] Lower, double[] Upper) GridIntervals(ProphetDesign.Rows rows, double width, int count, int perDraw, int seed)
    {
        int n = rows.Time.Length;
        bool logistic = _design.Growth == ProphetGrowth.Logistic;
        int[] order = Enumerable.Range(0, n).OrderBy(i => rows.Time[i]).ToArray();
        int[] future = order.Where(i => rows.Time[i] > 1.0).ToArray();
        double step = future.Length > 1
            ? (rows.Time[future[future.Length - 1]] - rows.Time[future[0]]) / (future.Length - 1)
            : 1.0 / (_design.TrainingRows - 1);
        double likelihood = _design.Growth == ProphetGrowth.Flat ? 0.0 : _design.Changepoints.Length * step;

        var paths = new GridPath[count];
        var spread = new double[_draws.Length];
        for (int d = 0; d < _draws.Length; d++)
        {
            int changes = _design.Changepoints.Length;
            for (int j = 0; j < changes; j++) spread[d] += Math.Abs(_draws[d][ProphetPosterior.FirstChange + j]) / changes;
            spread[d] += 1e-8;
            GridPath start = logistic && step > 0.0 && future.Length > 0 ? LogisticHistory(_draws[d], step) : default;
            for (int s = d * perDraw; s < (d + 1) * perDraw; s++) paths[s] = start;
        }

        double[] lower = new double[n], upper = new double[n], values = new double[count];
        var random = RandomHelper.CreateSeededRandom(unchecked(seed * 48271 + 1));
        double[] time = new double[1], capacity = new double[logistic ? 1 : 0];
        foreach (int i in order)
        {
            double t = time[0] = rows.Time[i];
            if (logistic) capacity[0] = rows.Capacity[i];
            for (int d = 0; d < _draws.Length; d++)
            {
                double[] draw = _draws[d];
                int from = d * perDraw, to = from + perDraw;
                double center = ProphetPosterior.Trend(_design.Growth, time, capacity, _design.Changepoints, draw)[0];
                for (int s = from; s < to; s++) values[s] = 0.0;
                if (t > 1.0 && likelihood > 0.0)
                {
                    double mean = 0.0;
                    for (int s = from; s < to; s++)
                    {
                        ref GridPath path = ref paths[s];
                        double shift = random.NextDouble() < likelihood ? Laplace(random, spread[d]) : 0.0;
                        double change = 0.5 * (path.Shift + shift);
                        path.Shift = shift;
                        if (logistic)
                        {
                            Turn(ref path, change, t, draw[ProphetPosterior.Offset]);
                            values[s] = capacity[0] * ProphetPosterior.Logistic(path.Rate * (t - draw[ProphetPosterior.Offset] - path.Offset));
                            mean += values[s] / perDraw;
                        }
                        else
                        {
                            path.Rate += change;
                            path.Offset += path.Rate;
                            values[s] = path.Offset * step;
                        }
                    }

                    if (logistic) center -= mean;
                }

                (double share, double added) = Effects(draw, rows, i);
                double floor = Base(rows.Floor[i], share) / _design.Scale, sigma = Noise(draw, rows, i, share);
                for (int s = from; s < to; s++)
                {
                    values[s] = (center + values[s]) * (1.0 + share) + added + sigma * NormalDistribution.Sample(random) + floor;
                }
            }

            (lower[i], upper[i]) = Range(values, width, _design.Scale, 0.0);
        }

        return (lower, upper);
    }

    // The approximation follows a logistic trend from the start of the training data, with every change of rate moved to the
    // next point of its even grid.
    private GridPath LogisticHistory(double[] draw, double step)
    {
        var path = new GridPath { Rate = draw[ProphetPosterior.Rate] };
        int points = (int)Math.Ceiling((1.0 + step) / step), next = 0;
        for (int g = 0; g < points && next < _design.Changepoints.Length; g++)
        {
            // Of several changes that fall between two points prophet keeps the last.
            double change = 0.0;
            for (; next < _design.Changepoints.Length && _design.Changepoints[next] < g * step; next++)
            {
                change = draw[ProphetPosterior.FirstChange + next];
            }

            Turn(ref path, change, g * step, draw[ProphetPosterior.Offset]);
        }

        return path;
    }

    // Changes the rate of a logistic trend and moves its offset so that the trend does not jump.
    private static void Turn(ref GridPath path, double change, double time, double offset)
    {
        double rate = path.Rate + change;
        if (change != 0.0 && rate != 0.0) path.Offset += (time - offset - path.Offset) * (1.0 - path.Rate / rate);
        path.Rate = rate;
    }

    private static double Laplace(Random random, double scale)
    {
        double u = random.NextDouble() - 0.5;
        return -scale * Math.Sign(u) * Math.Log(1.0 - 2.0 * Math.Abs(u));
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
