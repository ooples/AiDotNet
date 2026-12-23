namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>Changes to a table of time series that treat each recording in it separately.</summary>
internal sealed class RecordingTransforms
{
    private readonly int[] _lengths;
    private readonly int _rows;

    /// <summary>Describes how the rows of a table are divided into recordings.</summary>
    /// <param name="rows">The number of rows.</param>
    /// <param name="seriesLengths">The rows of each recording, in table order; null for one recording.</param>
    public RecordingTransforms(int rows, int[]? seriesLengths)
    {
        if (rows < 1) throw new ArgumentOutOfRangeException(nameof(rows), "At least one row is needed.");
        _lengths = seriesLengths is null ? new[] { rows } : (int[])seriesLengths.Clone();
        long total = 0;
        foreach (int length in _lengths)
        {
            if (length < 1)
                throw new ArgumentException($"Every entry of SeriesLengths must be positive, got {length}.", nameof(seriesLengths));
            total += length;
        }

        if (total != rows)
        {
            throw new ArgumentException(
                $"SeriesLengths must add up to the number of rows ({rows}), but add up to {total}.",
                nameof(seriesLengths));
        }

        _rows = rows;
    }

    /// <summary>
    /// Subtracts from each value the mean of its variable in its recording. Missing values (NaN) stay missing and
    /// don't count towards the mean. A variable that is constant in a recording becomes exactly zero there.
    /// </summary>
    /// <param name="values">The table row by row. It is not changed.</param>
    /// <param name="variables">The number of variables.</param>
    public double[] RemoveMeans(double[] values, int variables)
    {
        Guard.NotNull(values);
        if (variables < 1) throw new ArgumentOutOfRangeException(nameof(variables), "At least one variable is needed.");
        if (values.Length != (long)_rows * variables)
            throw new ArgumentException($"Expected {_rows} x {variables} values, got {values.Length}.", nameof(values));

        var centred = (double[])values.Clone();
        int start = 0;
        foreach (int length in _lengths)
        {
            for (int variable = 0; variable < variables; variable++)
                RemoveMean(centred, start * variables + variable, variables, length);
            start += length;
        }

        return centred;
    }

    /// <summary>
    /// Makes a time-shifted surrogate of one variable: the values of each recording move forward by a random
    /// number of steps, and those pushed over its end come back at its start.
    /// </summary>
    /// <remarks>
    /// Each recording keeps its values and, apart from the joint, its dynamics, while the alignment in time with
    /// every other variable is lost, which gives the level a coupling measure reaches without coupling
    /// (Quian Quiroga, Kraskov, Kreuz and Grassberger, Physical Review E 65, 041903, 2002). The shift is drawn
    /// uniformly from <paramref name="minimumShift"/> to length - <paramref name="minimumShift"/>, so it is at
    /// least the minimum in both directions around the circle and never zero.
    /// </remarks>
    /// <param name="series">The variable's value at each row. It is not changed.</param>
    /// <param name="minimumShift">The smallest shift, at least 1. Choose it beyond the memory of the series.</param>
    /// <param name="random">The source of the shifts, one draw per recording.</param>
    /// <exception cref="ArgumentException">When a recording is shorter than twice the minimum shift.</exception>
    public double[] ShiftInTime(double[] series, int minimumShift, Random random)
    {
        Guard.NotNull(series);
        Guard.NotNull(random);
        if (minimumShift < 1) throw new ArgumentOutOfRangeException(nameof(minimumShift), "The minimum shift must be at least 1.");
        if (series.Length != _rows)
            throw new ArgumentException($"Expected {_rows} values, got {series.Length}.", nameof(series));
        foreach (int length in _lengths)
        {
            if (length < 2L * minimumShift)
            {
                throw new ArgumentException(
                    $"A shift of at least {minimumShift} needs recordings of at least {2L * minimumShift} rows, got {length}.",
                    nameof(minimumShift));
            }
        }

        var shifted = new double[_rows];
        int start = 0;
        foreach (int length in _lengths)
        {
            int shift = random.Next(minimumShift, length - minimumShift + 1);
            Array.Copy(series, start, shifted, start + shift, length - shift);
            Array.Copy(series, start + length - shift, shifted, start, shift);
            start += length;
        }

        return shifted;
    }

    private static void RemoveMean(double[] values, int first, int step, int count)
    {
        double low = double.PositiveInfinity, high = double.NegativeInfinity, sum = 0.0;
        int present = 0;
        for (int i = 0; i < count; i++)
        {
            double value = values[first + i * step];
            if (double.IsNaN(value)) continue;
            low = Math.Min(low, value);
            high = Math.Max(high, value);
            sum += value;
            present++;
        }

        // The rounded mean of equal values can differ from them, so a constant is subtracted as it is.
        double mean = low == high ? low : sum / present;
        for (int i = 0; i < count; i++) values[first + i * step] -= mean;
    }
}
