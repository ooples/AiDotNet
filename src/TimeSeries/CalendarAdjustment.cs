namespace AiDotNet.TimeSeries;

/// <summary>
/// The dates behind the rows of a series, and multiplicative calendar factors estimated from the series.
/// </summary>
internal static class CalendarAdjustment
{
    private const double MillisecondsPerDay = 86400000.0;

    /// <summary>How a list of dates goes on after its last one. All zero when the dates are unevenly spaced.</summary>
    internal readonly struct Step
    {
        internal Step(long ticks, int months, int dayOfMonth, bool workingDays)
        {
            Ticks = ticks;
            Months = months;
            DayOfMonth = dayOfMonth;
            WorkingDays = workingDays;
        }

        internal long Ticks { get; }

        internal int Months { get; }

        // The day of the month the dates fall on, or the last day in a month too short for it.
        internal int DayOfMonth { get; }

        internal bool WorkingDays { get; }
    }

    // A saved model keeps arrays of double, which cannot hold the ticks of today exactly: whole milliseconds and the ticks beyond
    // them are kept apart.
    internal static double ToMilliseconds(DateTime date) => date.Ticks / TimeSpan.TicksPerMillisecond;

    internal static int TicksBeyondMilliseconds(DateTime date) => (int)(date.Ticks % TimeSpan.TicksPerMillisecond);

    internal static DateTime FromParts(double milliseconds, int ticks) => new DateTime((long)milliseconds * TimeSpan.TicksPerMillisecond + ticks);

    internal static Step FindStep(DateTime[] dates)
    {
        if (dates.Length < 2) return default;
        int last = dates.Length - 1;
        TimeSpan gap = dates[1] - dates[0];
        if (Enumerable.Range(0, last).All(i => dates[i + 1] - dates[i] == gap))
        {
            return new Step(gap.Ticks, 0, 0, false);
        }

        int months = MonthsBetween(dates[0], dates[1]);
        int day = dates.Max(date => date.Day);
        if (months > 0 && Enumerable.Range(0, last).All(i => MonthsBetween(dates[i], dates[i + 1]) == months)
            && dates.All(date => date.TimeOfDay == dates[0].TimeOfDay && date.Day == DayIn(date.Year, date.Month, day)))
        {
            return new Step(0, months, day, false);
        }

        bool workingDays = Enumerable.Range(0, last).All(i => NextWorkingDay(dates[i]) == dates[i + 1]);
        return new Step(0, 0, 0, workingDays);
    }

    /// <summary>The date a number of steps after <paramref name="last"/>.</summary>
    internal static DateTime After(DateTime last, Step step, int steps)
    {
        if (step.Ticks > 0) return last.AddTicks(steps * step.Ticks);
        if (step.Months > 0)
        {
            DateTime month = new DateTime(last.Year, last.Month, 1).AddMonths(steps * step.Months);
            return month.AddDays(DayIn(month.Year, month.Month, step.DayOfMonth) - 1).Add(last.TimeOfDay);
        }

        if (!step.WorkingDays)
        {
            throw new InvalidOperationException(
                "The calendar factors of times after training need their dates, and the training dates are unevenly spaced. " +
                "Set Interval, or add the future dates to Dates.");
        }

        DateTime date = last.AddDays(steps / 5 * 7);
        for (int i = 0; i < steps % 5; i++) date = NextWorkingDay(date);
        return date;
    }

    /// <summary>
    /// Factors for the days of the week and the months, with a geometric mean of one over the categories present.
    /// </summary>
    /// <remarks>
    /// Least squares on the logarithm of the series, for both sets at once, beside a trend of straight lines that may bend
    /// once a year. A set that is not asked for comes back empty; a category without observations gets a factor of one.
    /// </remarks>
    internal static (double[] Weekday, double[] Month) Estimate(double[] series, DateTime[] dates, int period, bool weekdays, bool months)
    {
        int n = series.Length;
        for (int t = 0; t < n; t++)
        {
            if (series[t] <= 0.0)
            {
                throw new ArgumentException(
                    $"Calendar factors multiply the series and can only be estimated from positive values, but the value at index {t} is {series[t]}. " +
                    "Set the factors yourself, or turn the adjustment off.");
            }
        }

        double Years(int t) => (dates[t] - dates[0]).TotalDays / 365.25;
        var columns = new List<double[]> { Column(n, _ => 1.0), Column(n, Years) };
        for (int year = 1; year + 0.5 < Years(n - 1); year++)
        {
            int knot = year;
            columns.Add(Column(n, t => Math.Max(Years(t) - knot, 0.0)));
        }

        int weekdayStart = columns.Count;
        int[] seenWeekdays = weekdays
            ? Categories(dates.Select(date => (int)date.DayOfWeek).ToArray(), period, "day of the week", "AdjustForDayOfWeek", columns)
            : Array.Empty<int>();
        int monthStart = columns.Count;
        int[] seenMonths = months
            ? Categories(dates.Select(date => date.Month - 1).ToArray(), period, "month", "AdjustForMonthOfYear", columns)
            : Array.Empty<int>();

        double[]? coefficients = LeastSquares(columns, series.Select(value => Math.Log(value)).ToArray());
        if (coefficients is null)
        {
            throw new ArgumentException(
                $"{n} observations are too few to tell the calendar factors from the trend. Use a longer series, or set the factors yourself.");
        }

        return (Factors(seenWeekdays, 7, weekdays, coefficients, weekdayStart), Factors(seenMonths, 12, months, coefficients, monthStart));
    }

    private static double[] Column(int n, Func<int, double> value) => Enumerable.Range(0, n).Select(value).ToArray();

    // Adds columns that sum to zero over the categories present, and returns those categories.
    private static int[] Categories(int[] category, int period, string name, string option, List<double[]> columns)
    {
        int lag = Math.Max(period, 1);
        if (Enumerable.Range(lag, Math.Max(category.Length - lag, 0)).All(t => category[t] == category[t - lag]))
        {
            throw new ArgumentException(
                $"The {name} repeats with the seasonal period, so the seasonal component already covers its effect and the two cannot " +
                $"be told apart. Turn {option} off, or set the factors yourself.");
        }

        var counts = category.GroupBy(c => c).ToDictionary(group => group.Key, group => group.Count());
        if (counts.Values.Any(count => count < 2))
        {
            throw new ArgumentException(
                $"Estimating a factor for each {name} needs at least two observations of each one present. " +
                "Use a longer series, or set the factors yourself.");
        }

        int[] seen = counts.Keys.OrderBy(c => c).ToArray();
        int last = seen[seen.Length - 1];
        foreach (int c in seen.Take(seen.Length - 1))
        {
            columns.Add(Column(category.Length, t => category[t] == c ? 1.0 : category[t] == last ? -1.0 : 0.0));
        }

        return seen;
    }

    private static double[] Factors(int[] seen, int count, bool wanted, double[] coefficients, int start)
    {
        if (!wanted) return Array.Empty<double>();
        double[] factors = Enumerable.Repeat(1.0, count).ToArray();
        double sum = 0.0;
        for (int i = 0; i + 1 < seen.Length; i++)
        {
            double effect = coefficients[start + i];
            sum += effect;
            factors[seen[i]] = Math.Exp(effect);
        }

        factors[seen[seen.Length - 1]] = Math.Exp(-sum);
        return factors;
    }

    // Orthogonalises the columns twice (modified Gram-Schmidt); null when one depends on those before it.
    private static double[]? LeastSquares(List<double[]> columns, double[] target)
    {
        int p = columns.Count, n = target.Length;
        if (p >= n) return null;
        var q = new double[p][];
        var r = new double[p, p];
        var projected = new double[p];
        var rest = (double[])target.Clone();
        for (int j = 0; j < p; j++)
        {
            var v = (double[])columns[j].Clone();
            double size = Math.Sqrt(Dot(v, v));
            for (int round = 0; round < 2; round++)
            {
                for (int k = 0; k < j; k++)
                {
                    double share = Dot(q[k], v);
                    r[k, j] += share;
                    for (int i = 0; i < n; i++) v[i] -= share * q[k][i];
                }
            }

            double length = Math.Sqrt(Dot(v, v));
            if (length <= 1e-9 * size) return null;
            r[j, j] = length;
            for (int i = 0; i < n; i++) v[i] /= length;
            q[j] = v;
            projected[j] = Dot(v, rest);
            for (int i = 0; i < n; i++) rest[i] -= projected[j] * v[i];
        }

        var solution = new double[p];
        for (int j = p - 1; j >= 0; j--)
        {
            double value = projected[j];
            for (int k = j + 1; k < p; k++) value -= r[j, k] * solution[k];
            solution[j] = value / r[j, j];
        }

        return solution;
    }

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    private static int MonthsBetween(DateTime a, DateTime b) => (b.Year - a.Year) * 12 + b.Month - a.Month;

    private static int DayIn(int year, int month, int day) => Math.Min(day, DateTime.DaysInMonth(year, month));

    private static DateTime NextWorkingDay(DateTime date)
    {
        do date = date.AddDays(1);
        while (date.DayOfWeek == DayOfWeek.Saturday || date.DayOfWeek == DayOfWeek.Sunday);
        return date;
    }
}
