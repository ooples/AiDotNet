namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Splits a series into oscillations by sifting, after Huang et al. (1998): the mean of the curves through the maxima and
/// through the minima is taken away until an oscillation around zero is left.
/// </summary>
/// <remarks>
/// The rules for the ends of the series and for stopping are those of PyEMD 1.10 (Dawid Laszuk, Apache License 2.0). So is the
/// complete ensemble for a series with oscillations; <see cref="Ensemble"/> and a series without them follow the papers. The series must have a standard deviation of about 1, because some limits are absolute.
/// </remarks>
internal sealed class EmpiricalModes
{
    /// <summary>How many extrema are mirrored at each end.</summary>
    private const int Mirrored = 2;

    public EMDEnvelopeType Envelope { get; init; }
    public int MaxSifting { get; init; }
    public double EnergyRatio { get; init; }
    public double StandardDeviation { get; init; }
    public double ScaledVariance { get; init; }
    public double Range { get; init; }
    public double TotalPower { get; init; }

    /// <summary>The oscillations, the fastest first, and what is left.</summary>
    public (List<double[]> Modes, double[] Remainder) Standard(double[] series, int most)
    {
        var modes = new List<double[]>();
        double[] rest = (double[])series.Clone();
        while (modes.Count < most)
        {
            (double[]? mode, int extrema) = Sift(rest);
            if (mode is null) break;
            double[] left = Less(rest, mode);
            bool last = IsSmall(left, Range, TotalPower) || modes.Count + 1 == most;
            // The last one found counts only if it still is an oscillation.
            if (last && extrema < 3) break;
            modes.Add(mode);
            rest = left;
            if (last) break;
        }

        return (modes, rest);
    }

    /// <summary>Wu and Huang (2009): the mean of the oscillations of many copies of the series with noise added.</summary>
    /// <remarks>
    /// Copies differ in how many oscillations they have, and one without a further oscillation counts as zero. PyEMD's EEMD
    /// instead averages what is left of one copy with oscillations of others, and its trend comes out near zero.
    /// </remarks>
    public (List<double[]> Modes, double[] Remainder) Ensemble(double[] series, double[][] noise, int most)
    {
        var trials = new List<double[]>[noise.Length];
        Parallel.For(0, noise.Length, trial => trials[trial] = Standard(Plus(series, noise[trial], 1.0), most).Modes);
        List<double[]> modes = Mean(trials);
        double[] rest = (double[])series.Clone();
        foreach (double[] mode in modes) rest = Less(rest, mode);
        return (modes, rest);
    }

    /// <summary>Colominas, Schlotthauer and Torres (2014): each oscillation is averaged before the next one is looked for.</summary>
    public (List<double[]> Modes, double[] Remainder) CompleteEnsemble(double[] series, double[][] noise, double width, double range, double power, int most)
    {
        // What does not oscillate is the residue, not a mode, however many noisy copies of it do. Huang et al. (1998), section 5,
        // stop "when the residue, rn, becomes a monotonic function from which no more IMF can be extracted"; Torres et al. (2011),
        // section 2.2, when "the residue does not have at least two extrema". PyEMD applies this only after its first mode.
        (int[] maxima, int[] minima) = Extrema(series);
        if (maxima.Length + minima.Length < 2) return (new List<double[]>(), series);

        var noises = new List<double[]>[noise.Length];
        Parallel.For(0, noise.Length, trial =>
        {
            List<double[]> rows = Rows(noise[trial], int.MaxValue);
            double size = Deviation(rows[0]);
            noises[trial] = size > 0.0 ? rows.Select(row => row.Select(v => v / size).ToArray()).ToList() : rows;
        });

        var first = new List<double[]>[noise.Length];
        Parallel.For(0, noise.Length, trial => first[trial] = Standard(Plus(series, noises[trial][0], width), 1).Modes);
        List<double[]> modes = Mean(first);
        if (modes.Count == 0) return (modes, series);
        double[] rest = Less(series, modes[0]);
        while (modes.Count < Math.Min(most, 101) && Rows(rest, 1).Count > 1 && !IsSmall(rest, range, power))
        {
            int number = modes.Count;
            double[] from = rest;
            double scale = width * Deviation(from);
            var means = new List<double[]>[noise.Length];
            Parallel.For(0, noise.Length, trial =>
            {
                double[] copy = noises[trial].Count > number ? Plus(from, noises[trial][number], scale) : from;
                means[trial] = new List<double[]> { Standard(copy, 1).Remainder };
            });
            rest = Mean(means)[0];
            modes.Add(Less(from, rest));
        }

        return (modes, rest);
    }

    /// <summary>The oscillations and, unless it is zero, what is left as the last row.</summary>
    private List<double[]> Rows(double[] series, int most)
    {
        (List<double[]> modes, double[] rest) = Standard(series, most);
        if (modes.Count == 0 || rest.Any(v => Math.Abs(v) > 1e-8)) modes.Add(rest);
        return modes;
    }

    /// <summary>The mean of each row over all trials; a trial with fewer rows counts as zero in the others.</summary>
    private static List<double[]> Mean(List<double[]>[] trials)
    {
        var sums = new List<double[]>();
        for (int row = 0; row < trials.Max(t => t.Count); row++)
        {
            List<double[]>[] having = trials.Where(t => t.Count > row).ToArray();
            var sum = new double[having[0][row].Length];
            foreach (List<double[]> trial in having)
            {
                for (int t = 0; t < sum.Length; t++) sum[t] += trial[row][t];
            }

            double weight = 1.0 / trials.Length;
            sums.Add(sum.Select(v => v * weight).ToArray());
        }

        return sums;
    }

    /// <summary>One oscillation and its number of extrema, or null if too few extrema are left to draw the curves.</summary>
    private (double[]? Mode, int Extrema) Sift(double[] series)
    {
        double[] mode = (double[])series.Clone();
        (int[] maxima, int[] minima) = Extrema(mode);
        for (int round = 1; round < MaxSifting; round++)
        {
            if (maxima.Length + minima.Length < 3 || maxima.Length == 0 || minima.Length == 0) return (null, 0);
            (Mirror upper, Mirror lower) = MirrorEnds(mode, maxima, minima);
            double[] top = upper.Values(mode), bottom = lower.Values(mode);
            double[] upperCurve = EnvelopeSpline.Evaluate(Envelope, upper.Times, top, mode.Length);
            double[] lowerCurve = EnvelopeSpline.Evaluate(Envelope, lower.Times, bottom, mode.Length);
            double[] before = mode;
            mode = before.Select((v, t) => v - 0.5 * (upperCurve[t] + lowerCurve[t])).ToArray();
            (maxima, minima) = Extrema(mode);
            if (top.Min() >= 0.0 && bottom.Max() <= 0.0 && IsSettled(mode, before)
                && Math.Abs(maxima.Length + minima.Length - Crossings(mode)) < 2) break;
        }

        return (mode, maxima.Length + minima.Length);
    }

    private bool IsSettled(double[] mode, double[] before)
    {
        if (mode.Sum(v => v * v) < 1e-10) return false;
        double change = 0.0, relative = 0.0, energy = 0.0;
        for (int t = 0; t < mode.Length; t++)
        {
            double difference = mode[t] - before[t];
            change += difference * difference;
            relative += mode[t] != 0.0 ? difference / mode[t] * (difference / mode[t]) : double.PositiveInfinity;
            energy += before[t] * before[t];
        }

        double range = before.Max() - before.Min();
        return (range > 0.0 && change / range < ScaledVariance) || relative < StandardDeviation || (energy > 0.0 && change / energy < EnergyRatio);
    }

    private static bool IsSmall(double[] rest, double range, double power)
        => rest.Max() - rest.Min() < range || rest.Sum(Math.Abs) < power;

    /// <summary>The indexes of the maxima and the minima; of a flat one, the middle.</summary>
    internal static (int[] Maxima, int[] Minima) Extrema(double[] series)
    {
        var maxima = new List<int>();
        var minima = new List<int>();
        int previous = 0;
        for (int t = 1; t < series.Length - 1; t++)
        {
            // [previous, t] is flat; it is an extremum if the series comes and leaves on the same side.
            if (series[t] != series[previous]) previous = t;
            if (previous == 0 || series[t + 1] == series[t]) continue;
            bool rising = series[previous] > series[previous - 1], falling = series[t + 1] < series[t];
            if (rising != falling) continue;
            (rising ? maxima : minima).Add((int)Math.Round((previous + t) / 2.0, MidpointRounding.ToEven));
        }

        return (maxima.ToArray(), minima.ToArray());
    }

    /// <summary>How often the series crosses zero; a run of zeros counts once.</summary>
    private static int Crossings(double[] series)
    {
        int count = 0;
        for (int t = 0; t < series.Length; t++)
        {
            if (series[t] == 0.0 ? t == 0 || series[t - 1] != 0.0 : t > 0 && series[t] * series[t - 1] < 0.0) count++;
        }

        return count;
    }

    /// <summary>The times of extrema, with those mirrored beyond the ends, and the index each value comes from.</summary>
    internal sealed record Mirror(double[] Times, int[] From)
    {
        public double[] Values(double[] series) => Array.ConvertAll(From, t => series[t]);
    }

    /// <summary>
    /// Adds two extrema of each kind beyond each end by mirroring the series at the end, or at the first extremum if the end
    /// value lies between the two curves.
    /// </summary>
    internal static (Mirror Upper, Mirror Lower) MirrorEnds(double[] series, int[] maxima, int[] minima)
    {
        (int leftAt, int[] leftMaxima, int[] leftMinima) = Beyond(series, 0, maxima, minima);
        int[] fromRight(int[] extrema) => extrema.Reverse().ToArray();
        (int rightAt, int[] rightMaxima, int[] rightMinima) = Beyond(series, series.Length - 1, fromRight(maxima), fromRight(minima));
        Mirror All(int[] left, int[] inner, int[] right)
        {
            var points = left.Reverse().Select(t => (Time: 2 * leftAt - t, From: t)).Concat(inner.Select(t => (Time: t, From: t)))
                .Concat(right.Select(t => (Time: 2 * rightAt - t, From: t))).ToList();
            // Of two points at the same time the later one counts.
            var kept = points.Where((p, i) => i == points.Count - 1 || p.Time != points[i + 1].Time).ToArray();
            return new Mirror(kept.Select(p => (double)p.Time).ToArray(), kept.Select(p => p.From).ToArray());
        }

        return (All(leftMaxima, maxima, rightMaxima), All(leftMinima, minima, rightMinima));
    }

    /// <summary>Where to mirror at one end, and which extrema (the nearest to the end first) to mirror there.</summary>
    private static (int At, int[] Maxima, int[] Minima) Beyond(double[] series, int end, int[] maxima, int[] minima)
    {
        bool maximumFirst = Math.Abs(maxima[0] - end) < Math.Abs(minima[0] - end);
        (int[] near, int[] far) = maximumFirst ? (maxima, minima) : (minima, maxima);
        double sign = maximumFirst ? 1.0 : -1.0;
        int at = end;
        int[] nearPart = near.Take(Mirrored).ToArray(), farPart = new[] { end }.Concat(far.Take(Mirrored - 1)).ToArray();
        if (sign * series[end] > sign * series[far[0]])
        {
            at = near[0];
            nearPart = near.Skip(1).Take(Mirrored).ToArray();
            if (nearPart.Length == 0) nearPart = near;
            farPart = far.Take(Mirrored).ToArray();
            // The mirrored extrema must reach past the end; otherwise mirror at the end itself.
            int a = nearPart[nearPart.Length - 1], b = farPart[farPart.Length - 1];
            if (end == 0 ? 2 * at - Math.Min(a, b) > 0 : 2 * at - Math.Max(a, b) < end)
            {
                at = end;
                nearPart = near.Take(Mirrored).ToArray();
            }
        }

        return maximumFirst ? (at, nearPart, farPart) : (at, farPart, nearPart);
    }

    private static double[] Less(double[] a, double[] b) => a.Zip(b, (x, y) => x - y).ToArray();

    private static double[] Plus(double[] a, double[] b, double scale) => a.Zip(b, (x, y) => x + scale * y).ToArray();

    /// <summary>The standard deviation, dividing by the number of values.</summary>
    internal static double Deviation(double[] values)
    {
        double largest = values.Max(Math.Abs);
        if (largest == 0.0) return 0.0;
        // Scale by a power of two so the normalization does not perturb ties between extrema.
        double scale = Math.Pow(2.0, Math.Min(1023.0, Math.Floor(Math.Log(largest, 2.0))));
        double mean = values.Average(value => value / scale);
        double variance = values.Average(value =>
        {
            double centered = value / scale - mean;
            return centered * centered;
        });
        return Math.Min(largest, scale * Math.Sqrt(variance));
    }
}
