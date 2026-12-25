namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Curves through the extrema of a series, evaluated at the times 0, 1, 2, ... They are those SciPy gives.
/// </summary>
internal static class EnvelopeSpline
{
    /// <summary>Evaluates the curve through the points (x, y), x rising, at 0 ... count - 1, all within the range of x.</summary>
    public static double[] Evaluate(EMDEnvelopeType kind, double[] x, double[] y, int count)
    {
        int n = x.Length;
        if (n == 1) return Enumerable.Repeat(y[0], count).ToArray();
        if (n == 2) return Hermite(x, y, new[] { Slope(x, y, 0), Slope(x, y, 0) }, count);
        return kind switch
        {
            EMDEnvelopeType.Cubic => Hermite(x, y, n == 3 ? Natural(x, y) : NotAKnot(x, y), count),
            EMDEnvelopeType.Akima => Hermite(x, y, Akima(x, y), count),
            EMDEnvelopeType.Pchip => Hermite(x, y, Pchip(x, y), count),
            EMDEnvelopeType.CubicHermite => Hermite(x, y, Gradient(x, y), count),
            EMDEnvelopeType.Linear => Linear(x, y, count),
            EMDEnvelopeType.Quadratic => Quadratic(x, y, count),
            _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unknown kind of envelope."),
        };
    }

    private static double Slope(double[] x, double[] y, int i) => (y[i + 1] - y[i]) / (x[i + 1] - x[i]);

    private static double[] Hermite(double[] x, double[] y, double[] slopes, int count)
    {
        var result = new double[count];
        for (int t = 0, i = 0; t < count; t++)
        {
            while (i < x.Length - 2 && t >= x[i + 1]) i++;
            double h = x[i + 1] - x[i], u = t - x[i], secant = (y[i + 1] - y[i]) / h;
            double bend = (slopes[i] + slopes[i + 1] - 2.0 * secant) / h;
            result[t] = y[i] + u * (slopes[i] + u * ((secant - slopes[i]) / h - bend + u * bend / h));
        }

        return result;
    }

    private static double[] Linear(double[] x, double[] y, int count)
    {
        var result = new double[count];
        for (int t = 0, i = 0; t < count; t++)
        {
            while (i < x.Length - 2 && t >= x[i + 1]) i++;
            result[t] = y[i] + (t - x[i]) * Slope(x, y, i);
        }

        return result;
    }

    /// <summary>Slopes of the spline whose second derivative is 0 at both ends.</summary>
    private static double[] Natural(double[] x, double[] y)
    {
        int n = x.Length;
        double[] below = new double[n], middle = new double[n], above = new double[n], right = new double[n];
        (middle[0], above[0], right[0]) = (2.0, 1.0, 3.0 * Slope(x, y, 0));
        (below[n - 1], middle[n - 1], right[n - 1]) = (1.0, 2.0, 3.0 * Slope(x, y, n - 2));
        Inner(x, y, below, middle, above, right);
        return Tridiagonal(below, middle, above, right);
    }

    /// <summary>Slopes of the spline whose first two and last two pieces are the same polynomial.</summary>
    private static double[] NotAKnot(double[] x, double[] y)
    {
        int n = x.Length;
        double[] below = new double[n], middle = new double[n], above = new double[n], right = new double[n];
        double first = x[1] - x[0], second = x[2] - x[1], both = x[2] - x[0];
        (middle[0], above[0]) = (second, both);
        right[0] = ((first + 2.0 * both) * second * Slope(x, y, 0) + first * first * Slope(x, y, 1)) / both;
        double last = x[n - 1] - x[n - 2], before = x[n - 2] - x[n - 3];
        both = x[n - 1] - x[n - 3];
        (middle[n - 1], below[n - 1]) = (before, both);
        right[n - 1] = (last * last * Slope(x, y, n - 3) + (2.0 * both + last) * before * Slope(x, y, n - 2)) / both;
        Inner(x, y, below, middle, above, right);
        return Tridiagonal(below, middle, above, right);
    }

    /// <summary>The conditions that the second derivative is continuous at the inner points.</summary>
    private static void Inner(double[] x, double[] y, double[] below, double[] middle, double[] above, double[] right)
    {
        for (int i = 1; i < x.Length - 1; i++)
        {
            double left = x[i] - x[i - 1], next = x[i + 1] - x[i];
            (below[i], middle[i], above[i]) = (next, 2.0 * (left + next), left);
            right[i] = 3.0 * (next * Slope(x, y, i - 1) + left * Slope(x, y, i));
        }
    }

    /// <summary>Solves a tridiagonal system with partial pivoting; the arrays are overwritten.</summary>
    private static double[] Tridiagonal(double[] below, double[] middle, double[] above, double[] right)
    {
        int n = middle.Length;
        var second = new double[n];
        for (int i = 0; i < n - 1; i++)
        {
            if (Math.Abs(below[i + 1]) > Math.Abs(middle[i]))
            {
                (middle[i], below[i + 1]) = (below[i + 1], middle[i]);
                (above[i], middle[i + 1]) = (middle[i + 1], above[i]);
                (second[i], above[i + 1]) = (above[i + 1], 0.0);
                (right[i], right[i + 1]) = (right[i + 1], right[i]);
            }

            double factor = below[i + 1] / middle[i];
            middle[i + 1] -= factor * above[i];
            above[i + 1] -= factor * second[i];
            right[i + 1] -= factor * right[i];
        }

        for (int i = n - 1; i >= 0; i--)
        {
            if (i + 1 < n) right[i] -= above[i] * right[i + 1];
            if (i + 2 < n) right[i] -= second[i] * right[i + 2];
            right[i] /= middle[i];
        }

        return right;
    }

    /// <summary>Akima (1970): slopes weighted by how little the neighbouring secants bend.</summary>
    private static double[] Akima(double[] x, double[] y)
    {
        int n = x.Length;
        var secants = new double[n + 3];
        for (int i = 0; i < n - 1; i++) secants[i + 2] = Slope(x, y, i);
        secants[1] = 2.0 * secants[2] - secants[3];
        secants[0] = 2.0 * secants[1] - secants[2];
        secants[n + 1] = 2.0 * secants[n] - secants[n - 1];
        secants[n + 2] = 2.0 * secants[n + 1] - secants[n];
        double[] weights = Enumerable.Range(0, n)
            .Select(i => Math.Abs(secants[i + 3] - secants[i + 2]) + Math.Abs(secants[i + 1] - secants[i])).ToArray();
        double negligible = 1e-9 * weights.Max();
        return Enumerable.Range(0, n).Select(i => weights[i] > negligible
            ? (Math.Abs(secants[i + 3] - secants[i + 2]) * secants[i + 1] + Math.Abs(secants[i + 1] - secants[i]) * secants[i + 2]) / weights[i]
            : 0.5 * (secants[i + 3] + secants[i])).ToArray();
    }

    /// <summary>Fritsch and Butland (1984): slopes that never overshoot the points.</summary>
    private static double[] Pchip(double[] x, double[] y)
    {
        int n = x.Length;
        var slopes = new double[n];
        for (int i = 1; i < n - 1; i++)
        {
            double left = x[i] - x[i - 1], next = x[i + 1] - x[i], a = Slope(x, y, i - 1), b = Slope(x, y, i);
            if (Math.Sign(a) != Math.Sign(b) || a == 0.0) continue;
            double w1 = 2.0 * next + left, w2 = next + 2.0 * left;
            slopes[i] = (w1 + w2) / (w1 / a + w2 / b);
        }

        double End(double h0, double h1, double m0, double m1)
        {
            double d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
            if (Math.Sign(d) != Math.Sign(m0)) return 0.0;
            return Math.Sign(m0) != Math.Sign(m1) && Math.Abs(d) > 3.0 * Math.Abs(m0) ? 3.0 * m0 : d;
        }

        slopes[0] = End(x[1] - x[0], x[2] - x[1], Slope(x, y, 0), Slope(x, y, 1));
        slopes[n - 1] = End(x[n - 1] - x[n - 2], x[n - 2] - x[n - 3], Slope(x, y, n - 2), Slope(x, y, n - 3));
        return slopes;
    }

    /// <summary>The slopes of the parabolas through neighbouring points; at the ends the first and last secant.</summary>
    private static double[] Gradient(double[] x, double[] y)
    {
        int n = x.Length;
        var slopes = new double[n];
        for (int i = 1; i < n - 1; i++)
        {
            double left = x[i] - x[i - 1], next = x[i + 1] - x[i];
            slopes[i] = (left * Slope(x, y, i) + next * Slope(x, y, i - 1)) / (left + next);
        }

        (slopes[0], slopes[n - 1]) = (Slope(x, y, 0), Slope(x, y, n - 2));
        return slopes;
    }

    /// <summary>
    /// The quadratic spline whose pieces meet halfway between the points, except next to the ends. The unknowns are the
    /// coefficients of its B-splines, of which three reach each point.
    /// </summary>
    private static double[] Quadratic(double[] x, double[] y, int count)
    {
        int n = x.Length;
        var knots = new double[n + 3];
        for (int i = 0; i < 3; i++) (knots[i], knots[n + i]) = (x[0], x[n - 1]);
        for (int i = 3; i < n; i++) knots[i] = 0.5 * (x[i - 2] + x[i - 1]);

        // The three B-splines that are not zero at a time in [knots[k], knots[k + 1]): numbers k - 2, k - 1 and k.
        (double A, double B, double C) Basis(double t, int k)
        {
            double wide = (t - knots[k]) / (knots[k + 1] - knots[k]);
            double left = (t - knots[k - 1]) / (knots[k + 1] - knots[k - 1]), right = (t - knots[k]) / (knots[k + 2] - knots[k]);
            double a = (1.0 - left) * (1.0 - wide), c = right * wide;
            return (a, 1.0 - a - c, c);
        }

        double[] below = new double[n], middle = new double[n], above = new double[n], right = (double[])y.Clone();
        (middle[0], middle[n - 1]) = (1.0, 1.0);
        for (int i = 1, k = 2; i < n - 1; i++)
        {
            while (k < n - 1 && x[i] >= knots[k + 1]) k++;
            (double a, double b, double c) = Basis(x[i], k);
            if (k == i + 1) (below[i], middle[i], above[i]) = (a, b, c);
            else throw new InvalidOperationException("The points of the envelope are not in order.");
        }

        double[] weights = Tridiagonal(below, middle, above, right);
        var result = new double[count];
        for (int t = 0, k = 2; t < count; t++)
        {
            while (k < n - 1 && t >= knots[k + 1]) k++;
            (double a, double b, double c) = Basis(t, k);
            result[t] = a * weights[k - 2] + b * weights[k - 1] + c * weights[k];
        }

        return result;
    }
}
