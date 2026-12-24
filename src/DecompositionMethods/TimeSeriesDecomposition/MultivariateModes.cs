namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Multivariate empirical mode decomposition after Rehman and Mandic (2010): the series are looked at from many directions, the
/// maxima seen from each direction give one curve through all series, and the mean of these curves is taken away.
/// </summary>
internal static class MultivariateModes
{
    // Rilling, Flandrin and Goncalves (2003), with the values Rehman and Mandic use: the mean curve must be small compared with
    // the distance of the curves from it, at nearly all times, and nowhere large.
    private const double Small = 0.075, Large = 0.75, MayExceed = 0.075;

    /// <summary>How many directions are used, as in the paper's experiments.</summary>
    private const int Directions = 64;

    /// <summary>The oscillations, the fastest first, and what is left; series[c][t] is channel c.</summary>
    public static (List<double[][]> Modes, double[][] Remainder) Decompose(double[][] series, EMDEnvelopeType envelope, int maxSifting, int most, double range)
    {
        double[][] directions = Spread(series.Length);
        var modes = new List<double[][]>();
        double[][] rest = series.Select(channel => (double[])channel.Clone()).ToArray();
        while (modes.Count < most && rest.Any(channel => channel.Max() - channel.Min() >= range))
        {
            double[][]? mode = Sift(rest, directions, envelope, maxSifting);
            if (mode is null) break;
            modes.Add(mode);
            rest = Less(rest, mode);
        }

        return (modes, rest);
    }

    private static double[][]? Sift(double[][] series, double[][] directions, EMDEnvelopeType envelope, int maxSifting)
    {
        double[][] mode = series;
        for (int round = 1; round < maxSifting; round++)
        {
            (double[][] Mean, double[] Amplitude)? curves = MeanCurve(mode, directions, envelope);
            if (curves is null) return round == 1 ? null : mode;
            (double[][] mean, double[] amplitude) = curves.Value;
            int exceeded = 0;
            bool large = false;
            for (int t = 0; t < amplitude.Length; t++)
            {
                double ratio = Math.Sqrt(mean.Sum(channel => channel[t] * channel[t])) / amplitude[t];
                if (ratio > Small) exceeded++;
                large |= ratio > Large;
            }

            mode = Less(mode, mean);
            if (exceeded <= MayExceed * amplitude.Length && !large) break;
        }

        return mode;
    }

    /// <summary>The mean of the curves of all directions and their mean distance from it, or null if one has fewer than 3 extrema.</summary>
    private static (double[][] Mean, double[] Amplitude)? MeanCurve(double[][] series, double[][] directions, EMDEnvelopeType envelope)
    {
        int n = series[0].Length;
        var curves = new double[directions.Length][][];
        Parallel.For(0, directions.Length, (d, loop) =>
        {
            var seen = new double[n];
            for (int c = 0; c < series.Length; c++)
            {
                for (int t = 0; t < n; t++) seen[t] += directions[d][c] * series[c][t];
            }

            (int[] maxima, int[] minima) = EmpiricalModes.Extrema(seen);
            if (maxima.Length + minima.Length < 3 || maxima.Length == 0 || minima.Length == 0)
            {
                loop.Stop();
                return;
            }

            EmpiricalModes.Mirror upper = EmpiricalModes.MirrorEnds(seen, maxima, minima).Upper;
            curves[d] = series.Select(channel => EnvelopeSpline.Evaluate(envelope, upper.Times, upper.Values(channel), n)).ToArray();
        });
        if (curves.Any(curve => curve is null)) return null;

        double[][] mean = series.Select((_, c) => Enumerable.Range(0, n).Select(t => curves.Average(curve => curve[c][t])).ToArray()).ToArray();
        double[] amplitude = Enumerable.Range(0, n)
            .Select(t => curves.Average(curve => Math.Sqrt(Enumerable.Range(0, series.Length).Sum(c => (curve[c][t] - mean[c][t]) * (curve[c][t] - mean[c][t])))))
            .ToArray();
        return (mean, amplitude);
    }

    /// <summary>
    /// Evenly spread unit vectors: equal angles for two channels; for more, a Hammersley sequence turned into normal values, whose
    /// direction is uniform on the sphere.
    /// </summary>
    internal static double[][] Spread(int channels)
    {
        if (channels == 2)
        {
            return Enumerable.Range(0, Directions).Select(k => 2.0 * Math.PI * k / Directions).Select(a => new[] { Math.Cos(a), Math.Sin(a) }).ToArray();
        }

        int[] primes = Enumerable.Range(2, 20 * channels + 20).Where(p => Enumerable.Range(2, p - 2).All(q => p % q != 0)).Take(channels - 1).ToArray();
        return Enumerable.Range(0, Directions).Select(k =>
        {
            double[] point = new[] { (k + 0.5) / Directions }.Concat(primes.Select(p => Radical(k + 1, p))).Select(StatisticsHelper<double>.CalculateInverseNormalCDF).ToArray();
            double size = Math.Sqrt(point.Sum(v => v * v));
            return point.Select(v => v / size).ToArray();
        }).ToArray();
    }

    /// <summary>The digits of a number mirrored at the point: 0.d0d1d2... for the number ...d2d1d0.</summary>
    private static double Radical(int number, int radix)
    {
        double value = 0.0, place = 1.0 / radix;
        for (; number > 0; number /= radix, place /= radix) value += number % radix * place;
        return value;
    }

    private static double[][] Less(double[][] a, double[][] b)
        => a.Select((channel, c) => channel.Select((v, t) => v - b[c][t]).ToArray()).ToArray();
}
