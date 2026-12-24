namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Splits a series into components by the seasonal ARIMA model that describes it, with the method of SEATS.
/// </summary>
/// <remarks>
/// <para>
/// The spectrum of the model is split by the roots of its autoregressive side: roots at frequency zero make the trend, roots at
/// the seasonal frequencies the season, others a short-lived transitory component (Hillmer and Tiao, 1982; Burman, 1980). Each
/// component gives as much white noise as it can to the irregular one, the canonical split. The components are then the best
/// linear estimates given the series, the Wiener-Kolmogorov filter of the series extended by its forecasts in both directions.
/// </para>
/// <para>
/// A polynomial a0 + a1 B + … is an array [a0, a1, …]. A spectrum c0 + 2 c1 cos(w) + 2 c2 cos(2w) + … is an array [c0, c1, c2, …].
/// </para>
/// </remarks>
internal sealed class SeatsFilters
{
    // SEATS moves roots this close to 1 away: an autoregressive one to 1, which is one more difference, and a moving-average
    // one to 0.99, so that the filters die out. The manual gives 0.99 as the limit, but the program changes them from 0.97 on.
    private const double NearOne = 0.97;
    private const double LargestMovingAverageRoot = 0.99;

    private static readonly double[] One = { 1.0 };

    private readonly double[] _movingAverage;
    private readonly double[] _full;

    private SeatsFilters(double[] movingAverage, double[] full)
    {
        _movingAverage = movingAverage;
        _full = full;
    }

    /// <summary>The trend, followed by its forecasts.</summary>
    internal double[] Trend { get; private set; } = Array.Empty<double>();

    /// <summary>The season, followed by its forecasts; null when the model has none.</summary>
    internal double[]? Seasonal { get; private set; }

    /// <summary>The transitory component, followed by its forecasts; null when the model has none.</summary>
    internal double[]? Transitory { get; private set; }

    /// <summary>Splits the series, or returns null when the model has no valid split: its irregular component would need a negative variance.</summary>
    /// <param name="series">The series.</param>
    /// <param name="model">The model, with at least one difference.</param>
    /// <param name="horizon">How many values to forecast.</param>
    /// <param name="rootLimit">The size from which on an autoregressive root belongs to the trend or the season.</param>
    /// <param name="tolerance">How far from a seasonal frequency a root of the season may be, in degrees.</param>
    internal static SeatsFilters? Split(double[] series, SeasonalArima model, int horizon, double rootLimit, double tolerance)
    {
        int period = model.Period;
        double[] trend = One, season = One, transitory = One;
        for (int i = 0; i < model.D + model.SeasonalD; i++) trend = Times(trend, new[] { 1.0, -1.0 });
        for (int i = 0; i < model.SeasonalD; i++) season = Times(season, Enumerable.Repeat(1.0, period).ToArray());

        foreach ((double re, double im) in Roots(Polynomial(model.Ar, -1.0)))
        {
            double size = Math.Sqrt(re * re + im * im), angle = Math.Atan2(Math.Abs(im), re) * 180.0 / Math.PI;
            bool real = im == 0.0;
            if (real && size > NearOne) size = 1.0;
            double[] factor = real ? new[] { 1.0, -Math.Sign(re) * size } : new[] { 1.0, -2.0 * re, size * size };
            bool seasonal = period >= 2 && Enumerable.Range(1, period / 2).Any(j => Math.Abs(angle - 360.0 * j / period) <= tolerance);
            if (size < rootLimit) transitory = Times(transitory, factor);
            else if (real && re > 0.0) trend = Times(trend, factor);
            else if (seasonal) season = Times(season, factor);
            else transitory = Times(transitory, factor);
        }

        foreach ((double re, double im) in Roots(Polynomial(model.SeasonalAr, -1.0)))
        {
            if (im == 0.0 && re > 0.0)
            {
                // 1 - r^s B^s = (1 - r B)(1 + r B + … + r^(s-1) B^(s-1)).
                double root = re > NearOne ? 1.0 : Math.Pow(re, 1.0 / period);
                if (root < rootLimit)
                {
                    transitory = Times(transitory, Spread(new[] { 1.0, -re }, period));
                    continue;
                }

                trend = Times(trend, new[] { 1.0, -root });
                season = Times(season, Enumerable.Range(0, period).Select(j => Math.Pow(root, j)).ToArray());
            }
            else
            {
                double[] factor = im == 0.0 ? new[] { 1.0, -re } : new[] { 1.0, -2.0 * re, re * re + im * im };
                transitory = Times(transitory, Spread(factor, period));
            }
        }

        double[] movingAverage = Times(Damped(model.Ma), Spread(Damped(model.SeasonalMa), period));
        double[][] sides = { trend, season, transitory };
        (double[][] parts, double[] rest) = PartialFractions(Spectrum(movingAverage), sides);

        // What the denominators can't hold is a moving average, which is transitory too, except for its white noise.
        if (rest.Length > 1)
        {
            parts[2] = Plus(parts[2], TimesSpectra(rest, Spectrum(transitory)));
            rest = new[] { 0.0 };
        }

        double noise = rest[0];
        for (int i = 0; i < parts.Length; i++)
        {
            if (parts[i].All(v => v == 0.0)) continue;
            double least = Minimum(parts[i], Spectrum(sides[i]), period);
            parts[i] = Plus(parts[i], Array.ConvertAll(Spectrum(sides[i]), v => -least * v));
            noise += least;
        }

        if (!(noise >= 0.0)) return null;

        // The model lives on changes, so the level only costs precision.
        double level = series.Average();
        var split = new SeatsFilters(movingAverage, Times(trend, Times(season, transitory)));
        double[] centred = Array.ConvertAll(series, v => v - level);
        double[]? Component(int which, double[] others) => parts[which].All(v => v == 0.0)
            ? null
            : split.Estimate(centred, horizon, parts[which], sides[which], others);
        split.Trend = Array.ConvertAll(Component(0, Times(season, transitory)) ?? new double[series.Length + horizon], v => v + level);
        split.Seasonal = Component(1, Times(trend, transitory));
        split.Transitory = Component(2, Times(trend, season));
        return split;
    }

    /// <summary>
    /// The estimate of one component: x with θ(B) θ(F) x = q(B, F) o(B) o(F) y, where q is its share of the spectrum, o the
    /// autoregressive side of the others and F = 1 / B.
    /// </summary>
    private double[] Estimate(double[] series, int horizon, double[] share, double[] own, double[] others)
    {
        double[] numerator = TimesSpectra(share, Spectrum(others));
        double[] denominator = Spectrum(_movingAverage);

        // Far outside the series the component follows its own autoregression, up to a part that dies out like the moving average.
        double[] decay = Times(own, _movingAverage);
        int order = _movingAverage.Length - 1, width = decay.Length - 1, reach = numerator.Length - 1;
        int margin = horizon + reach + 2 * (order + _full.Length);
        double[] later = Forecast(series, margin + reach);
        double[] earlier = Forecast(Enumerable.Reverse(series).ToArray(), margin + reach);
        double[] y = Enumerable.Reverse(earlier).Concat(series).Concat(later).ToArray();

        int n = series.Length + 2 * margin;
        var right = new double[n];
        for (int t = 0; t < n; t++)
        {
            double sum = numerator[0] * y[t + reach];
            for (int k = 1; k <= reach; k++) sum += numerator[k] * (y[t + reach - k] + y[t + reach + k]);
            right[t] = sum;
        }

        if (order > 0)
        {
            var rows = new double[n][];
            for (int t = 0; t < n; t++)
            {
                var row = new double[2 * width + 1];
                if (t < order || t >= n - order)
                {
                    for (int k = 0; k <= width; k++) row[t < order ? width + k : width - k] = decay[k];
                    right[t] = 0.0;
                }
                else
                {
                    for (int k = -order; k <= order; k++) row[width + k] = denominator[Math.Abs(k)];
                }

                rows[t] = row;
            }

            SolveBanded(rows, right, width);
        }

        return right.Skip(margin).Take(series.Length + horizon).ToArray();
    }

    /// <summary>The best forecasts of the next values, from the changes the autoregressive side leaves.</summary>
    private double[] Forecast(double[] series, int steps)
    {
        int lags = _full.Length - 1, order = _movingAverage.Length - 1, n = series.Length - lags;
        var changes = new double[n];
        for (int t = 0; t < n; t++)
        {
            for (int k = 0; k <= lags; k++) changes[t] += _full[k] * series[t + lags - k];
        }

        // The covariances of the changes reach only as far as the moving average.
        double[] covariance = Spectrum(_movingAverage);
        double[] weights = SolveCovariance(covariance, changes);
        var values = new double[lags + steps];
        Array.Copy(series, series.Length - lags, values, 0, lags);
        for (int h = 1; h <= steps; h++)
        {
            double value = 0.0;
            for (int k = h; k <= order && k - h < n; k++) value += covariance[k] * weights[n - 1 - (k - h)];
            for (int k = 1; k <= lags; k++) value -= _full[k] * values[lags + h - 1 - k];
            values[lags + h - 1] = value;
        }

        return values.Skip(lags).ToArray();
    }

    private static double[] SolveCovariance(double[] covariance, double[] right)
    {
        // Cholesky factors of the band matrix, row by row; factor[t][k] stands k places before the diagonal.
        int n = right.Length, order = covariance.Length - 1;
        var factor = new double[n][];
        var x = (double[])right.Clone();
        for (int t = 0; t < n; t++)
        {
            var row = new double[order + 1];
            for (int k = Math.Min(order, t); k >= 0; k--)
            {
                double sum = covariance[k];
                for (int j = k + 1; j <= order && j <= t; j++) sum -= row[j] * (k == 0 ? row[j] : factor[t - k][j - k]);
                row[k] = k == 0 ? Math.Sqrt(sum) : sum / factor[t - k][0];
            }

            factor[t] = row;
            for (int k = 1; k <= order && k <= t; k++) x[t] -= row[k] * x[t - k];
            x[t] /= row[0];
        }

        for (int t = n - 1; t >= 0; t--)
        {
            x[t] /= factor[t][0];
            for (int k = 1; k <= order && k <= t; k++) x[t - k] -= factor[t][k] * x[t];
        }

        return x;
    }

    /// <summary>
    /// Solves a system with <paramref name="width"/> diagonals on each side by elimination with row exchanges.
    /// rows[t][width + k] belongs to the unknown t + k. The solution replaces the right side.
    /// </summary>
    private static void SolveBanded(double[][] rows, double[] right, int width)
    {
        int n = rows.Length;
        for (int t = 0; t < n; t++)
        {
            // Store each row from its first unknown on. An exchange puts at most 2 * width others after it.
            var row = new double[2 * width + 1];
            int first = Math.Max(0, t - width);
            for (int column = first; column <= Math.Min(n - 1, t + width); column++) row[column - first] = rows[t][width + column - t];
            rows[t] = row;
        }

        // Row t starts at its first unknown; every elimination step moves the rows below by one.
        for (int t = 0; t < n; t++)
        {
            int last = Math.Min(n - 1, t + width), pivot = t;
            for (int r = t + 1; r <= last; r++)
            {
                if (Math.Abs(rows[r][0]) > Math.Abs(rows[pivot][0])) pivot = r;
            }

            (rows[t], rows[pivot]) = (rows[pivot], rows[t]);
            (right[t], right[pivot]) = (right[pivot], right[t]);
            double[] top = rows[t];
            for (int r = t + 1; r <= last; r++)
            {
                double[] row = rows[r];
                double factor = row[0] / top[0];
                for (int k = 1; k < row.Length; k++) row[k - 1] = row[k] - factor * top[k];
                row[row.Length - 1] = 0.0;
                right[r] -= factor * right[t];
            }
        }

        for (int t = n - 1; t >= 0; t--)
        {
            double sum = right[t];
            for (int k = 1; k <= 2 * width && t + k < n; k++) sum -= rows[t][k] * right[t + k];
            right[t] = sum / rows[t][0];
        }
    }

    /// <summary>
    /// Splits numerator / (|d1|² |d2|² …) into the sum of q1 / |d1|² + q2 / |d2|² + … and a polynomial in cos(w).
    /// </summary>
    private static (double[][] Parts, double[] Rest) PartialFractions(double[] numerator, double[][] sides)
    {
        int[] degrees = sides.Select(side => side.Length - 1).ToArray();
        int total = degrees.Sum(), top = numerator.Length - 1;
        int extra = top >= total ? top - total + 1 : 0, size = total + extra;
        var matrix = new double[size, size + 1];
        for (int r = 0; r < size && r <= top; r++) matrix[r, size] = numerator[r];

        double[] all = sides.Aggregate(One, Times);
        int column = 0;
        for (int i = 0; i <= sides.Length; i++)
        {
            double[] others = i == sides.Length ? all : sides.Where((_, j) => j != i).Aggregate(One, Times);
            double[] spectrum = Spectrum(others);
            for (int k = 0; k < (i == sides.Length ? extra : degrees[i]); k++)
            {
                // The unknown is the coefficient of 1 or cos(k w).
                var unit = new double[k + 1];
                unit[k] = 1.0;
                double[] effect = TimesSpectra(unit, spectrum);
                for (int r = 0; r < effect.Length && r < size; r++) matrix[r, column] = effect[r];
                column++;
            }
        }

        double[] solution = SolveDense(matrix);
        var parts = new double[sides.Length][];
        int next = 0;
        for (int i = 0; i < sides.Length; i++)
        {
            parts[i] = degrees[i] == 0 ? new[] { 0.0 } : solution.Skip(next).Take(degrees[i]).ToArray();
            next += degrees[i];
        }

        return (parts, extra == 0 ? new[] { 0.0 } : solution.Skip(next).ToArray());
    }

    private static double[] SolveDense(double[,] matrix)
    {
        int n = matrix.GetLength(0);
        for (int t = 0; t < n; t++)
        {
            int pivot = t;
            for (int r = t + 1; r < n; r++)
            {
                if (Math.Abs(matrix[r, t]) > Math.Abs(matrix[pivot, t])) pivot = r;
            }

            for (int c = t; c <= n; c++) (matrix[t, c], matrix[pivot, c]) = (matrix[pivot, c], matrix[t, c]);
            for (int r = t + 1; r < n; r++)
            {
                double factor = matrix[r, t] / matrix[t, t];
                for (int c = t; c <= n; c++) matrix[r, c] -= factor * matrix[t, c];
            }
        }

        var x = new double[n];
        for (int t = n - 1; t >= 0; t--)
        {
            double sum = matrix[t, n];
            for (int c = t + 1; c < n; c++) sum -= matrix[t, c] * x[c];
            x[t] = sum / matrix[t, t];
        }

        return x;
    }

    /// <summary>The smallest value of a spectrum numerator / denominator over all frequencies.</summary>
    private static double Minimum(double[] numerator, double[] denominator, int period)
    {
        double Value(double w)
        {
            double below = At(denominator, w);
            return below > 1e-13 * denominator[0] ? At(numerator, w) / below : double.PositiveInfinity;
        }

        // Between two seasonal frequencies, where the spectrum is infinite, lies one valley.
        int steps = 100 * Math.Max(period, 12);
        double[] grid = Enumerable.Range(0, steps + 1).Select(i => Value(Math.PI * i / steps)).ToArray();
        double least = grid.Min();
        double golden = (Math.Sqrt(5.0) - 1.0) / 2.0;
        for (int i = 0; i <= steps; i++)
        {
            double left = i > 0 ? grid[i - 1] : double.PositiveInfinity, right = i < steps ? grid[i + 1] : double.PositiveInfinity;
            if (double.IsInfinity(grid[i]) || grid[i] > left || grid[i] > right) continue;
            double from = Math.PI * Math.Max(0, i - 1) / steps, to = Math.PI * Math.Min(steps, i + 1) / steps;
            double a = to - golden * (to - from), b = from + golden * (to - from), atA = Value(a), atB = Value(b);
            for (int step = 0; step < 60; step++)
            {
                if (atA < atB)
                {
                    (to, b, atB) = (b, a, atA);
                    a = to - golden * (to - from);
                    atA = Value(a);
                }
                else
                {
                    (from, a, atA) = (a, b, atB);
                    b = from + golden * (to - from);
                    atB = Value(b);
                }
            }

            least = Math.Min(least, Math.Min(atA, atB));
        }

        return least;
    }

    private static double At(double[] spectrum, double w)
    {
        double sum = spectrum[0];
        for (int k = 1; k < spectrum.Length; k++) sum += 2.0 * spectrum[k] * Math.Cos(k * w);
        return sum;
    }

    /// <summary>The moving-average polynomial with its real roots close to 1 moved away from it.</summary>
    private static double[] Damped(double[] coefficients)
    {
        double[] polynomial = Polynomial(coefficients, 1.0);
        (double Re, double Im)[] roots = Roots(polynomial);
        if (!roots.Any(root => root.Im == 0.0 && Math.Abs(root.Re) > NearOne)) return polynomial;
        return roots.Aggregate(One, (product, root) => Times(product, root.Im != 0.0
            ? new[] { 1.0, -2.0 * root.Re, root.Re * root.Re + root.Im * root.Im }
            : new[] { 1.0, Math.Abs(root.Re) > NearOne ? -Math.Sign(root.Re) * LargestMovingAverageRoot : -root.Re }));
    }

    private static double[] Polynomial(double[] coefficients, double sign) => One.Concat(coefficients.Select(c => sign * c)).ToArray();

    /// <summary>The polynomial in B^s instead of B.</summary>
    private static double[] Spread(double[] polynomial, int period)
    {
        if (polynomial.Length == 1) return polynomial;
        var spread = new double[(polynomial.Length - 1) * period + 1];
        for (int i = 0; i < polynomial.Length; i++) spread[i * period] = polynomial[i];
        return spread;
    }

    private static double[] Times(double[] a, double[] b)
    {
        var product = new double[a.Length + b.Length - 1];
        for (int i = 0; i < a.Length; i++)
        {
            for (int j = 0; j < b.Length; j++) product[i + j] += a[i] * b[j];
        }

        return product;
    }

    private static double[] Plus(double[] a, double[] b)
    {
        var sum = new double[Math.Max(a.Length, b.Length)];
        a.CopyTo(sum, 0);
        for (int i = 0; i < b.Length; i++) sum[i] += b[i];
        return sum;
    }

    /// <summary>|polynomial|² as a spectrum.</summary>
    private static double[] Spectrum(double[] polynomial)
    {
        var spectrum = new double[polynomial.Length];
        for (int k = 0; k < spectrum.Length; k++)
        {
            for (int i = k; i < polynomial.Length; i++) spectrum[k] += polynomial[i] * polynomial[i - k];
        }

        return spectrum;
    }

    private static double[] TimesSpectra(double[] a, double[] b)
    {
        // Each stands for a symmetric row of coefficients from -k to k.
        var product = new double[a.Length + b.Length - 1];
        for (int i = 1 - a.Length; i < a.Length; i++)
        {
            for (int j = 1 - b.Length; j < b.Length; j++)
            {
                if (i + j >= 0) product[i + j] += a[Math.Abs(i)] * b[Math.Abs(j)];
            }
        }

        return product;
    }

    /// <summary>
    /// The numbers r with polynomial(B) = product of (1 - r B). Of a complex pair only the one with a positive imaginary part.
    /// </summary>
    private static (double Re, double Im)[] Roots(double[] polynomial)
    {
        int degree = polynomial.Length - 1;
        while (degree > 0 && polynomial[degree] == 0.0) degree--;
        if (degree == 0) return Array.Empty<(double, double)>();
        if (degree == 1) return new[] { (-polynomial[1], 0.0) };
        if (degree == 2)
        {
            double half = -polynomial[1] / 2.0, discriminant = half * half - polynomial[2];
            if (discriminant < 0.0) return new[] { (half, Math.Sqrt(-discriminant)) };
            double larger = half + (half < 0.0 ? -1.0 : 1.0) * Math.Sqrt(discriminant);
            return new[] { (larger, 0.0), (polynomial[2] / larger, 0.0) };
        }

        // Aberth's method: Newton steps for all roots at once, each kept away from the others.
        double radius = Math.Pow(Math.Abs(polynomial[degree]), 1.0 / degree);
        (double Re, double Im)[] z = Enumerable.Range(0, degree)
            .Select(i => (radius * Math.Cos(2.0 * Math.PI * i / degree + 0.4), radius * Math.Sin(2.0 * Math.PI * i / degree + 0.4))).ToArray();
        for (int step = 0; step < 500; step++)
        {
            double largest = 0.0;
            for (int i = 0; i < degree; i++)
            {
                (double Re, double Im) value = (1.0, 0.0), slope = (0.0, 0.0);
                for (int k = 1; k <= degree; k++)
                {
                    slope = Sum(Product(slope, z[i]), value);
                    value = Sum(Product(value, z[i]), (polynomial[k], 0.0));
                }

                if (value == (0.0, 0.0)) continue;
                (double Re, double Im) push = (0.0, 0.0);
                for (int j = 0; j < degree; j++)
                {
                    if (j != i) push = Sum(push, Quotient((1.0, 0.0), (z[i].Re - z[j].Re, z[i].Im - z[j].Im)));
                }

                (double Re, double Im) pushed = Product(value, push);
                (double Re, double Im) change = Quotient(value, (slope.Re - pushed.Re, slope.Im - pushed.Im));
                z[i] = (z[i].Re - change.Re, z[i].Im - change.Im);
                largest = Math.Max(largest, Math.Abs(change.Re) + Math.Abs(change.Im));
            }

            if (largest < 1e-15 * radius) break;
        }

        // Rounding leaves real roots a tiny imaginary part.
        double limit = 1e-9 * radius;
        return z.Where(root => Math.Abs(root.Im) <= limit).Select(root => (root.Re, 0.0)).Concat(z.Where(root => root.Im > limit)).ToArray();
    }

    private static (double Re, double Im) Sum((double Re, double Im) a, (double Re, double Im) b) => (a.Re + b.Re, a.Im + b.Im);

    private static (double Re, double Im) Product((double Re, double Im) a, (double Re, double Im) b)
        => (a.Re * b.Re - a.Im * b.Im, a.Re * b.Im + a.Im * b.Re);

    private static (double Re, double Im) Quotient((double Re, double Im) a, (double Re, double Im) b)
    {
        double size = b.Re * b.Re + b.Im * b.Im;
        return ((a.Re * b.Re + a.Im * b.Im) / size, (a.Im * b.Re - a.Re * b.Im) / size);
    }
}
