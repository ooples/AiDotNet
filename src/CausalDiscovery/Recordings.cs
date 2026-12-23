using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// Where the separate recordings of a table of time series begin and end
/// (<see cref="CausalDiscoveryOptions.SeriesLengths"/>). A row of one recording never counts as the past of a row of another.
/// </summary>
internal sealed class Recordings
{
    private readonly int[] _lengths;

    /// <param name="rows">The number of rows of the table.</param>
    /// <param name="lengths">The rows of each recording; null when the table is one recording.</param>
    /// <param name="maxLag">The largest lag, which every one of several recordings must exceed.</param>
    public Recordings(int rows, int[]? lengths = null, int maxLag = 0)
    {
        _lengths = lengths ?? new[] { rows };
        if (lengths is null) return;

        // As long, because the sum of the lengths can exceed the range of int.
        long total = lengths.Sum(length => (long)length);
        if (total != rows)
            throw new ArgumentException($"SeriesLengths add up to {total} rows, but the data have {rows}.", nameof(lengths));
        int shortest = Array.FindIndex(lengths, length => length <= maxLag);
        if (shortest >= 0)
        {
            throw new ArgumentException(
                $"SeriesLengths[{shortest}] is {lengths[shortest]}; each series must have more than {maxLag} rows for lag {maxLag}.",
                nameof(lengths));
        }
    }

    /// <summary>The rows that have at least <paramref name="history"/> earlier rows in their own recording.</summary>
    public int[] Times(int history)
    {
        var times = new List<int>();
        int start = 0;
        foreach (int length in _lengths)
        {
            for (int t = start + history; t < start + length; t++) times.Add(t);
            start += length;
        }

        return times.ToArray();
    }

    /// <summary>
    /// A copy of a column in which each recording starts at a later row and continues with its beginning. The number of rows is
    /// <paramref name="share"/>, from 0 to 1, of the possible ones; 0 rows is not possible.
    /// </summary>
    public double[] Shifted(double[] column, double share)
    {
        var moved = new double[column.Length];
        int start = 0;
        foreach (int length in _lengths)
        {
            int shift = length < 2 ? 0 : 1 + Math.Min(length - 2, (int)(share * (length - 1)));
            for (int t = 0; t < length; t++) moved[start + t] = column[start + ((t + shift) % length)];
            start += length;
        }

        return moved;
    }

    /// <summary>
    /// Subtracts from every column of a table, given row by row, its mean within each recording. A column that does not vary
    /// within a recording becomes exactly zero there.
    /// </summary>
    public void Centre(double[] x, int columns)
    {
        int start = 0;
        foreach (int length in _lengths)
        {
            int end = (start + length) * columns;
            for (int j = 0; j < columns; j++)
            {
                int first = (start * columns) + j;
                double mean = 0;
                bool varies = false;
                for (int k = first; k < end; k += columns)
                {
                    mean += x[k] / length;
                    varies |= x[k] != x[first];
                }

                for (int k = first; k < end; k += columns) x[k] = varies ? x[k] - mean : 0;
            }

            start += length;
        }
    }
}
