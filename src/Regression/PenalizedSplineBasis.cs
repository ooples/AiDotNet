namespace AiDotNet.Regression;

/// <summary>
/// B-splines on equally spaced knots over the range of the training data (Eilers and Marx 1996, "Flexible smoothing with
/// B-splines and penalties"). Outside that range each spline continues along its tangent.
/// </summary>
internal static class PenalizedSplineBasis
{
    /// <summary>Writes the values of all splines at <paramref name="value"/> to <paramref name="row"/>.</summary>
    /// <param name="value">Where to evaluate the splines.</param>
    /// <param name="low">The smallest training value.</param>
    /// <param name="high">The largest training value.</param>
    /// <param name="degree">The degree of the splines.</param>
    /// <param name="row">Receives one value per spline; they add up to 1.</param>
    /// <param name="offset">Where the values start in <paramref name="row"/>.</param>
    /// <param name="count">The number of splines, more than <paramref name="degree"/>.</param>
    public static void Evaluate(double value, double low, double high, int degree, double[] row, int offset, int count)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentOutOfRangeException(nameof(value), value, "Spline features must be finite.");
        int intervals = count - degree;

        // Position on a scale where the inner knots are 0, 1, ..., intervals. A constant feature sits at the first knot.
        double position = high > low ? (value - low) / (high - low) * intervals : 0.0;
        double inside = Math.Max(0.0, Math.Min(intervals, position));
        int interval = Math.Min((int)inside, intervals - 1);
        var values = Local(inside - interval, degree);
        double outside = position - inside;
        if (outside != 0.0 && degree > 0)
        {
            // The derivative of a B-spline on unit knots is the difference of two splines one degree lower.
            var lower = Local(inside - interval, degree - 1);
            for (int k = 0; k <= degree; k++)
            {
                double slope = (k > 0 ? lower[k - 1] : 0.0) - (k < degree ? lower[k] : 0.0);
                values[k] += outside * slope;
            }
        }

        Array.Clear(row, offset, count);
        for (int k = 0; k <= degree; k++) row[offset + interval + k] = values[k];
    }

    /// <summary>The degree + 1 splines that are not zero at a fraction of an interval, by the Cox-de Boor recursion.</summary>
    private static double[] Local(double fraction, int degree)
    {
        var values = new double[degree + 1];
        values[0] = 1.0;
        for (int d = 1; d <= degree; d++)
        {
            double saved = 0.0;
            for (int r = 0; r < d; r++)
            {
                double share = values[r] / d;
                values[r] = saved + (r + 1 - fraction) * share;
                saved = (fraction + d - r - 1) * share;
            }

            values[d] = saved;
        }

        return values;
    }

    /// <summary>The rows of the order-th differences of neighbouring coefficients, for one feature.</summary>
    public static double[][] Differences(int count, int order)
    {
        var rows = Enumerable.Range(0, count).Select(i =>
        {
            var row = new double[count];
            row[i] = 1.0;
            return row;
        }).ToArray();
        for (int o = 0; o < order; o++)
        {
            rows = Enumerable.Range(0, rows.Length - 1)
                .Select(i => rows[i + 1].Zip(rows[i], (next, current) => next - current).ToArray()).ToArray();
        }

        return rows;
    }
}
