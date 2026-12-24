using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// The X-11 method as the U.S. Census Bureau's X-13ARIMA-SEATS computes it, on a complete series.
/// </summary>
/// <remarks>
/// Three passes, called B, C and D in the program's tables. B and C find extreme values and take them out of the series,
/// D computes the final result. The steps follow the program's manual. What the manual leaves open, such as the weights at the
/// ends of the series, was derived from the program's output, not from its source code.
/// NaN marks the places at the ends that the first moving average can't reach.
/// </remarks>
internal sealed class X11Filters
{
    // The shortest series X-13 adjusts.
    internal const int MinimumYears = 3;

    // The first weights of the seasonal filters at the ends of the series, the newest year first. Row d is for the value with
    // d years after it.
    private static readonly double[][] Ends3x1 = { new[] { 0.61, 0.39 } };

    private static readonly double[][] Ends3x3 =
    {
        new[] { 11 / 27.0, 11 / 27.0, 5 / 27.0 },
        new[] { 7 / 27.0, 10 / 27.0, 7 / 27.0, 3 / 27.0 },
    };

    private static readonly double[][] Ends3x5 =
    {
        new[] { 17 / 60.0, 17 / 60.0, 17 / 60.0, 9 / 60.0 },
        new[] { 15 / 60.0, 15 / 60.0, 15 / 60.0, 11 / 60.0, 4 / 60.0 },
        new[] { 9 / 60.0, 13 / 60.0, 13 / 60.0, 13 / 60.0, 8 / 60.0, 4 / 60.0 },
    };

    private static readonly double[][] Ends3x9 =
    {
        new[] { 0.246, 0.221, 0.197, 0.173, 0.112, 0.051 },
        new[] { 0.208, 0.192, 0.176, 0.16, 0.144, 0.092, 0.028 },
        new[] { 0.173, 0.163, 0.154, 0.143, 0.133, 0.123, 0.079, 0.032 },
        new[] { 0.141, 0.137, 0.132, 0.128, 0.123, 0.117, 0.113, 0.075, 0.034 },
        new[] { 0.084, 0.12, 0.118, 0.117, 0.116, 0.114, 0.113, 0.111, 0.073, 0.034 },
    };

    private static readonly double[][] Ends3x15 =
    {
        End3x15(0.16, 0.16, 2, 0.02222),
        End3x15(0.14667, 0.14667, 3, 0.0222),
        End3x15(0.13333, 0.13333, 4, 0.02223),
        End3x15(0.12, 0.12, 5, 0.02221),
        End3x15(0.10667, 0.10667, 6, 0.02219),
        End3x15(0.09333, 0.09333, 7, 0.02222),
        End3x15(0.08, 0.08, 8, 0.0222),
        End3x15(0.04889, 0.07111, 9, 0.0222),
    };

    private readonly double[] _series;
    private readonly int _period;
    private readonly int _offset;
    private readonly bool _ratios;
    private readonly int? _trendWindow;
    private readonly X11SeasonalFilter _seasonalFilter;
    private readonly double _lower;
    private readonly double _upper;
    private readonly bool _carryEndRatio;

    // The I/C ratio behind the end weights of an automatic 13-term trend filter.
    private double _endRatio = 3.5;

    /// <param name="series">The complete series; positive when <paramref name="ratios"/> is set.</param>
    /// <param name="period">The observations of a seasonal cycle, called a year here.</param>
    /// <param name="offset">How many observations of its first year the series misses.</param>
    /// <param name="ratios">Whether the components are factors of the series and not terms.</param>
    /// <param name="trendWindow">The length of the trend filter; null chooses it from the data.</param>
    /// <param name="seasonalFilter">The seasonal filter; Auto chooses it from the data.</param>
    /// <param name="lower">The distance, in standard deviations, from which on a value counts less.</param>
    /// <param name="upper">The distance, in standard deviations, from which on a value doesn't count.</param>
    /// <param name="carryEndRatio">Whether a 13-term filter keeps the end weights' ratio of the length used before it.</param>
    internal X11Filters(
        double[] series, int period, int offset, bool ratios, int? trendWindow, X11SeasonalFilter seasonalFilter,
        double lower, double upper, bool carryEndRatio)
    {
        _series = series;
        _period = period;
        _offset = offset;
        _ratios = ratios;
        _trendWindow = trendWindow;
        _seasonalFilter = seasonalFilter;
        _lower = lower;
        _upper = upper;
        _carryEndRatio = carryEndRatio;
        Run();
    }

    /// <summary>The trend, table D12.</summary>
    internal double[] Trend { get; private set; } = Array.Empty<double>();

    /// <summary>The seasonal component, table D10.</summary>
    internal double[] Seasonal { get; private set; } = Array.Empty<double>();

    /// <summary>The series without its season, table D11.</summary>
    internal double[] Adjusted { get; private set; } = Array.Empty<double>();

    /// <summary>The irregular component, table D13.</summary>
    internal double[] Irregular { get; private set; } = Array.Empty<double>();

    /// <summary>The irregular component of the second pass with its extreme values, table C13.</summary>
    internal double[] SecondIrregular { get; private set; } = Array.Empty<double>();

    /// <summary>
    /// The factor X-13 multiplies the trend of a log-additive adjustment by.
    /// </summary>
    /// <param name="seasonal">The seasonal factors.</param>
    /// <param name="logIrregular">The irregular component of the second pass, in logarithms.</param>
    /// <param name="period">The observations of a seasonal cycle.</param>
    internal static double[] BiasCorrection(double[] seasonal, double[] logIrregular, int period)
    {
        double level = Math.Exp(logIrregular.Average(v => v * v) / 2.0);
        int length = Shorten(period <= 6 ? 7 : 23, seasonal.Length);
        double[] smooth = SmoothTrend(seasonal, length, EndRatio(length, period));
        return Array.ConvertAll(smooth, v => level * v);
    }

    private static double[] End3x15(double first, double next, int middle, double last)
    {
        var weights = new double[7 + middle];
        weights[0] = first;
        for (int i = 1; i < 5; i++) weights[i] = next;
        for (int i = 5; i < 5 + middle; i++) weights[i] = 0.06667;
        weights[weights.Length - 2] = 0.04444;
        weights[weights.Length - 1] = last;
        return weights;
    }

    private void Run()
    {
        X11SeasonalFilter first = _seasonalFilter == X11SeasonalFilter.Auto ? X11SeasonalFilter.S3x3 : _seasonalFilter;
        X11SeasonalFilter second = _seasonalFilter == X11SeasonalFilter.Auto ? X11SeasonalFilter.S3x5 : _seasonalFilter;

        // B: from the series itself.
        double[] ratios = Without(_series, CentredAverage(_series));
        ratios = ReplaceExtremes(ratios, Weights(Without(ratios, EdgeSeasonal(ratios, first))));
        double[] trend = TrendOf(Without(_series, FillEnds(EdgeSeasonal(ratios, first))), firstPass: true);
        ratios = Without(_series, trend);
        ratios = ReplaceExtremes(ratios, Weights(Without(ratios, SeasonalOf(ratios, second))));
        double[] irregular = Without(Without(_series, SeasonalOf(ratios, second)), trend);
        double[] cleaned = WithoutExtremes(irregular);

        // C: from the series without the extreme values of B.
        trend = SecondTrend(cleaned, first);
        irregular = Without(Without(_series, SeasonalOf(Without(cleaned, trend), second)), trend);
        SecondIrregular = irregular;
        cleaned = WithoutExtremes(irregular);

        // D: from the series without the extreme values of C.
        ratios = Without(cleaned, SecondTrend(cleaned, first));
        X11SeasonalFilter final = _seasonalFilter == X11SeasonalFilter.Auto ? ChooseSeasonalFilter(ratios) : _seasonalFilter;
        Seasonal = SeasonalOf(ratios, final);
        Adjusted = Without(_series, Seasonal);
        Trend = TrendOf(Without(cleaned, Seasonal), firstPass: false);
        Irregular = Without(Adjusted, Trend);
    }

    private double[] SecondTrend(double[] series, X11SeasonalFilter filter)
        => TrendOf(Without(series, FillEnds(EdgeSeasonal(Without(series, CentredAverage(series)), filter))), firstPass: false);

    private double[] Without(double[] series, double[] part)
    {
        var rest = new double[series.Length];
        for (int t = 0; t < rest.Length; t++) rest[t] = _ratios ? series[t] / part[t] : series[t] - part[t];
        return rest;
    }

    /// <summary>The average over one year around each value, NaN where the series doesn't reach far enough.</summary>
    private double[] CentredAverage(double[] series)
    {
        int half = _period / 2, n = series.Length;
        bool even = _period % 2 == 0;
        var average = new double[n];
        for (int t = 0; t < n; t++)
        {
            if (t < half || t >= n - half)
            {
                average[t] = double.NaN;
                continue;
            }

            double sum = 0.0;
            for (int k = -half; k <= half; k++) sum += even && Math.Abs(k) == half ? 0.5 * series[t + k] : series[t + k];
            average[t] = sum / _period;
        }

        return average;
    }

    /// <summary>The smoothed season, with a yearly average of 1 or 0.</summary>
    private double[] SeasonalOf(double[] ratios, X11SeasonalFilter filter)
    {
        double[] smooth = SmoothSeason(ratios, _period, filter);
        double[] level = CentredAverage(smooth);
        int half = _period / 2, n = smooth.Length;
        for (int t = 0; t < half; t++)
        {
            level[t] = level[half];
            level[n - 1 - t] = level[n - 1 - half];
        }

        return Without(smooth, level);
    }

    /// <summary>The season of ratios that are missing at both ends of the series, missing there too.</summary>
    private double[] EdgeSeasonal(double[] ratios, X11SeasonalFilter filter)
    {
        int half = _period / 2;
        double[] inner = SeasonalOf(ratios.Skip(half).Take(ratios.Length - 2 * half).ToArray(), filter);
        double[] seasonal = Enumerable.Repeat(double.NaN, ratios.Length).ToArray();
        inner.CopyTo(seasonal, half);
        return seasonal;
    }

    /// <summary>Copies the missing season at the ends from the nearest year that has it.</summary>
    private double[] FillEnds(double[] seasonal)
    {
        int half = _period / 2, n = seasonal.Length;
        for (int t = half - 1; t >= 0; t--) seasonal[t] = seasonal[t + _period];
        for (int t = n - half; t < n; t++) seasonal[t] = seasonal[t - _period];
        return seasonal;
    }

    private static double[] SmoothSeason(double[] ratios, int period, X11SeasonalFilter filter)
    {
        int years = ratios.Length / period;
        if (years < (filter == X11SeasonalFilter.S3x15 ? 20 : 5)) filter = X11SeasonalFilter.Stable;
        (int length, double[][] ends) = filter switch
        {
            X11SeasonalFilter.S3x1 => (1, Ends3x1),
            X11SeasonalFilter.S3x3 => (3, Ends3x3),
            X11SeasonalFilter.S3x5 => (5, Ends3x5),
            X11SeasonalFilter.S3x9 => (9, Ends3x9),
            X11SeasonalFilter.S3x15 => (15, Ends3x15),
            _ => (0, Array.Empty<double[]>()),
        };

        // An average of 3 averages of length values.
        int half = (length + 1) / 2;
        var weights = new double[length == 0 ? 0 : length + 2];
        for (int i = 0; i < length; i++)
        {
            for (int k = 0; k < 3; k++) weights[i + k] += 1.0 / (3.0 * length);
        }

        var smooth = new double[ratios.Length];
        for (int season = 0; season < period; season++)
        {
            int count = (ratios.Length - season + period - 1) / period;
            double mean = 0.0;
            for (int j = 0; j < count; j++) mean += ratios[season + j * period] / count;
            for (int j = 0; j < count; j++)
            {
                int after = count - 1 - j, distance = Math.Min(j, after);
                double sum = 0.0;
                if (length == 0 || (distance < half && ends[distance].Length > count))
                {
                    sum = mean;
                }
                else if (distance >= half)
                {
                    for (int i = 0; i < weights.Length; i++) sum += weights[i] * ratios[season + (j - half + i) * period];
                }
                else
                {
                    double[] end = ends[distance];
                    for (int i = 0; i < end.Length; i++) sum += end[i] * ratios[season + (j <= after ? i : count - 1 - i) * period];
                }

                smooth[season + j * period] = sum;
            }
        }

        return smooth;
    }

    private X11SeasonalFilter ChooseSeasonalFilter(double[] ratios)
    {
        // The moving seasonality ratio: how much the irregular changes from year to year against how much the season does. A
        // ratio between two filters' ranges is computed again without the last year.
        for (int years = ratios.Length / _period; years >= 5; years--)
        {
            double irregular = 0.0, seasonal = 0.0;
            for (int season = 0; season < _period; season++)
            {
                var values = new double[years + 6];
                for (int j = 0; j < years; j++) values[j + 3] = ratios[season + j * _period];
                double before = (values[3] + values[4] + values[5]) / 3.0, after = (values[years] + values[years + 1] + values[years + 2]) / 3.0;
                for (int k = 0; k < 3; k++)
                {
                    values[k] = before;
                    values[years + 3 + k] = after;
                }

                var smooth = new double[years];
                for (int j = 0; j < years; j++)
                {
                    for (int k = 0; k < 7; k++) smooth[j] += values[j + k] / 7.0;
                }

                irregular += Change(Without(values.Skip(3).Take(years).ToArray(), smooth), 0, years);
                seasonal += Change(smooth, 0, years);
            }

            // The changes at the ends are smaller, because the average there repeats values; the terms next to years - 7 account for it.
            double ratio = irregular / (years - 7 + 6.0 * Math.Sqrt(894.0) / 30.0) / (seasonal / (years - 7 + 6.0 * Math.Sqrt(2.0 / 3.0)));
            if (ratio <= 2.5) return X11SeasonalFilter.S3x3;
            if (ratio >= 3.5 && ratio <= 5.5) return X11SeasonalFilter.S3x5;
            if (ratio >= 6.5) return X11SeasonalFilter.S3x9;
        }

        return X11SeasonalFilter.S3x5;
    }

    /// <summary>The sum of the changes from each value to the next one, in the range from start to end.</summary>
    private double Change(double[] values, int start, int end)
    {
        double sum = 0.0;
        for (int t = start + 1; t < end; t++)
        {
            sum += Math.Abs(_ratios ? values[t] / values[t - 1] - 1.0 : values[t] - values[t - 1]);
        }

        return sum;
    }

    private double[] TrendOf(double[] adjusted, bool firstPass)
    {
        int length;
        double ratio;
        if (_trendWindow is { } window)
        {
            length = window;
            ratio = EndRatio(length, _period);
        }
        else
        {
            length = Shorten(ChooseTrendWindow(adjusted, firstPass), adjusted.Length);
            ratio = EndRatio(length, _period);
            if (_carryEndRatio && _period > 6)
            {
                if (length == 13) ratio = _endRatio;
                else _endRatio = ratio;
            }
        }

        double[] trend = SmoothTrend(adjusted, length, ratio);
        int low = _ratios ? Array.FindIndex(trend, value => !(value > 0.0)) : -1;
        if (low >= 0)
        {
            throw new ArgumentException(
                $"The trend at index {low} is not positive, so the series can't be divided by it: some values are close to 0 next to much larger ones. Use AdditiveAdjustment or LogAdditiveAdjustment.");
        }

        return trend;
    }

    /// <summary>The trend filter that suits how much the irregular changes against the trend, the I/C ratio.</summary>
    private int ChooseTrendWindow(double[] adjusted, bool firstPass)
    {
        bool few = _period <= 6;
        int length = Shorten(few ? 5 : 13, adjusted.Length), half = length / 2, end = adjusted.Length - half;
        double[] trend = SmoothTrend(adjusted, length, EndRatio(length, _period));
        double irregular = Change(Without(adjusted, trend), half, end), cycle = Change(trend, half, end);

        // The limits are for monthly data. With fewer values in a year the trend moves more from one to the next.
        double scale = _period / 12.0;
        if (few) return firstPass || irregular < 3.5 * scale * cycle ? 5 : 7;
        return irregular < scale * cycle ? 9 : firstPass || irregular < 3.5 * scale * cycle ? 13 : 23;
    }

    private static int Shorten(int length, int available) => Math.Min(length, available % 2 == 0 ? available - 1 : available);

    /// <summary>The I/C ratio that the end weights of a trend filter assume.</summary>
    private static double EndRatio(int length, int period)
        => length == 7 || (length == 5 && period <= 6) ? 0.001 : length <= 9 ? 1.0 : length <= 14 ? 3.5 : 4.5;

    /// <summary>Henderson's trend filter, with Musgrave's weights at the ends.</summary>
    private static double[] SmoothTrend(double[] series, int length, double ratio)
    {
        // Where 7 values don't fit, 5 do.
        double[] weights = HendersonWeights(length), endWeights = length == 7 ? HendersonWeights(5) : weights;
        int n = series.Length, half = length / 2, endHalf = endWeights.Length / 2;
        var rows = new double[endHalf][];
        for (int d = 0; d < endHalf; d++) rows[d] = MusgraveWeights(endWeights, endHalf + 1 + d, ratio);

        var trend = new double[n];
        for (int t = 0; t < n; t++)
        {
            int after = n - 1 - t, distance = Math.Min(t, after);
            double sum = 0.0;
            if (distance >= endHalf)
            {
                double[] centre = distance >= half ? weights : endWeights;
                for (int i = 0; i < centre.Length; i++) sum += centre[i] * series[t - centre.Length / 2 + i];
            }
            else
            {
                double[] row = rows[distance];
                for (int i = 0; i < row.Length; i++) sum += row[i] * series[after <= t ? n - row.Length + i : row.Length - 1 - i];
            }

            trend[t] = sum;
        }

        return trend;
    }

    private static double[] HendersonWeights(int length)
    {
        int half = length / 2;
        double n = half + 2.0;
        double scale = 315.0 / (8.0 * n * (n * n - 1.0) * (4.0 * n * n - 1.0) * (4.0 * n * n - 9.0) * (4.0 * n * n - 25.0));
        var weights = new double[length];
        for (int i = 0; i < length; i++)
        {
            double j = (double)(i - half) * (i - half);
            weights[i] = scale * ((n - 1.0) * (n - 1.0) - j) * (n * n - j) * ((n + 1.0) * (n + 1.0) - j) * (3.0 * n * n - 16.0 - 11.0 * j);
        }

        return weights;
    }

    /// <summary>
    /// The weights for the first <paramref name="count"/> values of a symmetric filter when the others don't exist yet. They
    /// change the result least once the others arrive, for a straight trend whose I/C ratio is <paramref name="ratio"/>.
    /// </summary>
    private static double[] MusgraveWeights(double[] symmetric, int count, double ratio)
    {
        double slope = 4.0 / (Math.PI * ratio * ratio), centre = (count + 1) / 2.0, missing = 0.0, moment = 0.0;
        for (int i = count; i < symmetric.Length; i++)
        {
            missing += symmetric[i];
            moment += (i + 1 - centre) * symmetric[i];
        }

        double factor = slope / (1.0 + count * (count - 1.0) * (count + 1.0) / 12.0 * slope) * moment;
        var weights = new double[count];
        for (int i = 0; i < count; i++) weights[i] = symmetric[i] + missing / count + (i + 1 - centre) * factor;
        return weights;
    }

    /// <summary>How much each irregular value counts: 1 for a usual one, 0 for an extreme one, 1 where there is none.</summary>
    private double[] Weights(double[] irregular)
    {
        int n = irregular.Length;
        int start = Array.FindIndex(irregular, v => !double.IsNaN(v)), end = Array.FindLastIndex(irregular, v => !double.IsNaN(v)) + 1;
        double[] distance = Array.ConvertAll(irregular, v => Math.Abs(_ratios ? v - 1.0 : v));

        // Full years of values, counted from the first year of the series.
        int years = (n + _offset - 1) / _period + 1;
        int firstFull = (start + _offset + _period - 1) / _period, lastFull = (end + _offset) / _period;

        double Deviation(int year, Func<int, bool> counts)
        {
            // Five years with this one in the middle; at the ends the five nearest, and what is left of a year beyond them.
            int from = start, to = end;
            if (lastFull - firstFull >= 5)
            {
                if (year < firstFull + 2)
                {
                    to = (firstFull + 5) * _period - _offset;
                }
                else if (year > lastFull - 3)
                {
                    from = (lastFull - 5) * _period - _offset;
                }
                else
                {
                    from = (year - 2) * _period - _offset;
                    to = from + 5 * _period;
                }
            }

            double sum = 0.0;
            int count = 0;
            for (int t = Math.Max(from, start); t < Math.Min(to, end); t++)
            {
                if (!counts(t)) continue;
                sum += distance[t] * distance[t];
                count++;
            }

            return count == 0 ? double.NaN : Math.Sqrt(sum / count);
        }

        double[] raw = Enumerable.Range(0, years).Select(year => Deviation(year, _ => true)).ToArray();
        double[] deviations = Enumerable.Range(0, years).Select(year =>
        {
            double trimmed = Deviation(year, t => distance[t] <= _upper * raw[(t + _offset) / _period]);
            return double.IsNaN(trimmed) ? raw[year] : trimmed;
        }).ToArray();

        var weights = new double[n];
        for (int t = 0; t < n; t++)
        {
            double deviation = deviations[(t + _offset) / _period];
            weights[t] = t < start || t >= end || distance[t] <= _lower * deviation ? 1.0
                : distance[t] >= _upper * deviation ? 0.0
                : (_upper - distance[t] / deviation) / (_upper - _lower);
        }

        return weights;
    }

    /// <summary>Replaces extreme values by an average with the four nearest usual ones of the same season.</summary>
    private double[] ReplaceExtremes(double[] ratios, double[] weights)
    {
        var replaced = (double[])ratios.Clone();
        for (int t = 0; t < ratios.Length; t++)
        {
            if (weights[t] >= 1.0) continue;
            var before = new List<double>();
            var after = new List<double>();
            for (int k = t - _period; k >= 0 && before.Count < 4; k -= _period)
            {
                if (weights[k] >= 1.0 && !double.IsNaN(ratios[k])) before.Add(ratios[k]);
            }

            for (int k = t + _period; k < ratios.Length && after.Count < 4; k += _period)
            {
                if (weights[k] >= 1.0 && !double.IsNaN(ratios[k])) after.Add(ratios[k]);
            }

            if (before.Count + after.Count >= 4)
            {
                // Two on each side, or more on one side when the other has fewer.
                int left = Math.Min(before.Count, Math.Max(2, 4 - after.Count));
                replaced[t] = (weights[t] * ratios[t] + before.Take(left).Sum() + after.Take(4 - left).Sum()) / (weights[t] + 4.0);
                continue;
            }

            double sum = 0.0;
            int count = 0;
            for (int k = t % _period; k < ratios.Length; k += _period)
            {
                if (double.IsNaN(ratios[k])) continue;
                sum += ratios[k];
                count++;
            }

            replaced[t] = sum / count;
        }

        return replaced;
    }

    /// <summary>The series without the extreme part of its irregular component.</summary>
    private double[] WithoutExtremes(double[] irregular)
    {
        double[] weights = Weights(irregular);
        var cleaned = new double[_series.Length];
        for (int t = 0; t < cleaned.Length; t++)
        {
            cleaned[t] = _ratios
                ? _series[t] / (irregular[t] / (1.0 + weights[t] * (irregular[t] - 1.0)))
                : _series[t] - irregular[t] * (1.0 - weights[t]);
        }

        return cleaned;
    }
}
