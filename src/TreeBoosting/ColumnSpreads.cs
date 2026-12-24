using System.IO;
using AiDotNet.Enums;

namespace AiDotNet.TreeBoosting;

/// <summary>
/// The spread of every training column, both ways <see cref="SoftTreeSpread"/> names. Missing and infinite values do not
/// count, and a column with fewer than two values has a spread of 0.
/// </summary>
internal sealed class ColumnSpreads
{
    // The interquartile range of a standard normal distribution.
    private const double NormalInterquartileRange = 1.3489795003921634;

    private readonly double[] _deviations;
    private readonly double[] _interquartileRanges;

    private ColumnSpreads(double[] deviations, double[] interquartileRanges)
    {
        _deviations = deviations;
        _interquartileRanges = interquartileRanges;
    }

    /// <summary>Spreads still to be measured; NaN marks a column that has not been.</summary>
    public static ColumnSpreads Empty(int features)
    {
        var spreads = new ColumnSpreads(new double[features], new double[features]);
        for (int f = 0; f < features; f++) spreads._deviations[f] = double.NaN;
        return spreads;
    }

    public static ColumnSpreads Measure(double[][] columns)
    {
        var spreads = Empty(columns.Length);
        spreads.MeasureRest(columns);
        return spreads;
    }

    /// <summary>The spread of each column.</summary>
    public double[] Of(SoftTreeSpread spread)
    {
        if (spread == SoftTreeSpread.StandardDeviation) return _deviations;

        var chosen = (double[])_interquartileRanges.Clone();
        for (int f = 0; f < chosen.Length; f++)
        {
            if (chosen[f] == 0) chosen[f] = _deviations[f];
        }

        return chosen;
    }

    /// <summary>Records a column whose values some step of training has already sorted.</summary>
    /// <param name="feature">The column.</param>
    /// <param name="sorted">Its values in ascending order, without NaN.</param>
    public void SetFromSorted(int feature, ReadOnlySpan<double> sorted)
    {
        int start = 0, end = sorted.Length;
        while (start < end && double.IsInfinity(sorted[start])) start++;
        while (end > start && double.IsInfinity(sorted[end - 1])) end--;
        sorted = sorted.Slice(start, end - start);
        if (sorted.Length < 2)
        {
            Set(feature, 0, 0);
            return;
        }

        double Quantile(ReadOnlySpan<double> values, double share)
        {
            double position = share * (values.Length - 1);
            int below = (int)position;
            double low = values[below];
            double high = values[Math.Min(values.Length - 1, below + 1)];
            return Interpolate(low, high, position - below);
        }

        Set(feature, Deviation(sorted), Quantile(sorted, 0.75) - Quantile(sorted, 0.25));
    }

    /// <summary>Measures the columns no step has recorded yet, each by selection rather than a full sort.</summary>
    public void MeasureRest(double[][] columns)
    {
        double[] buffer = Array.Empty<double>();
        for (int f = 0; f < columns.Length; f++)
        {
            if (!double.IsNaN(_deviations[f])) continue;

            double[] column = columns[f];
            if (buffer.Length < column.Length) buffer = new double[column.Length];
            int count = 0;
            foreach (double value in column)
            {
                buffer[count] = value;
                if (!double.IsNaN(value) && !double.IsInfinity(value)) count++;
            }

            if (count < 2)
            {
                Set(f, 0, 0);
                continue;
            }

            double deviation = Deviation(new ReadOnlySpan<double>(buffer, 0, count));
            double lower = SelectQuantile(buffer, 0, count, 0.25, out int rank);
            double upper = SelectQuantile(buffer, rank, count, 0.75, out _);
            Set(f, deviation, upper - lower);
        }
    }

    public void Write(BinaryWriter writer)
    {
        writer.Write(_deviations.Length);
        foreach (double value in _deviations) writer.Write(value);
        foreach (double value in _interquartileRanges) writer.Write(value);
    }

    public static ColumnSpreads Read(BinaryReader reader, int? expectedFeatures = null)
    {
        int count = reader.ReadInt32();
        if (count < 0 || (expectedFeatures.HasValue && count != expectedFeatures.Value)
            || count > (reader.BaseStream.Length - reader.BaseStream.Position) / (2 * sizeof(double)))
            throw new InvalidDataException("Invalid column spread count.");
        var deviations = new double[count];
        var ranges = new double[count];
        for (int f = 0; f < ranges.Length; f++) deviations[f] = reader.ReadDouble();
        for (int f = 0; f < ranges.Length; f++) ranges[f] = reader.ReadDouble();
        return new ColumnSpreads(deviations, ranges);
    }

    // A difference of two finite values can overflow; such a column gets the largest finite spread.
    private void Set(int feature, double deviation, double interquartileRange)
    {
        _deviations[feature] = Math.Min(deviation, double.MaxValue);
        _interquartileRanges[feature] = Math.Min(interquartileRange / NormalInterquartileRange, double.MaxValue);
    }

    // The population standard deviation. Dividing by the largest magnitude first keeps the squares in range.
    private static double Deviation(ReadOnlySpan<double> values)
    {
        double lowest = double.PositiveInfinity, highest = double.NegativeInfinity;
        foreach (double value in values)
        {
            if (value < lowest) lowest = value;
            if (value > highest) highest = value;
        }

        // Exact, where rounding in the mean would leave a trace of a spread.
        if (lowest == highest) return 0;

        double largest = Math.Max(Math.Abs(lowest), Math.Abs(highest));
        double scale = largest > 1e140 || largest < 1e-140 ? largest : 1;
        double sum = 0;
        foreach (double value in values) sum += value / scale;
        double mean = sum / values.Length;
        double squares = 0;
        foreach (double value in values)
        {
            double difference = value / scale - mean;
            squares += difference * difference;
        }

        return Math.Sqrt(squares / values.Length) * scale;
    }

    /// <summary>
    /// The quantile of the first <paramref name="count"/> values, interpolated linearly between ranks. Reorders them so
    /// that the value of that rank stands at its place, with no larger one before it.
    /// </summary>
    /// <param name="values">The values; every one before <paramref name="from"/> is no larger than those after it.</param>
    /// <param name="from">Where to start looking.</param>
    /// <param name="count">How many values there are.</param>
    /// <param name="share">The quantile, from 0 to 1.</param>
    /// <param name="rank">The lower of the two ranks used.</param>
    private static double SelectQuantile(double[] values, int from, int count, double share, out int rank)
    {
        double position = share * (count - 1);
        rank = (int)position;
        Select(values, from, count - 1, rank);
        double low = values[rank];
        double fraction = position - rank;
        if (fraction == 0) return low;

        double high = double.PositiveInfinity;
        for (int i = rank + 1; i < count; i++)
        {
            if (values[i] < high) high = values[i];
        }

        return Interpolate(low, high, fraction);
    }

    internal static double Interpolate(double low, double high, double fraction)
    {
        // Subtracting opposite-sign extremes can overflow even when the result lies between them.
        if (fraction == 0 || low == high) return low;
        if (fraction == 1) return high;
        return low < 0 && high > 0
            ? (1 - fraction) * low + fraction * high
            : low + fraction * (high - low);
    }

    private static void Select(double[] values, int left, int right, int rank)
    {
        for (int round = 0; left < right; round++)
        {
            // Short ranges, and inputs that keep giving bad pivots, are sorted.
            if (right - left < 24 || round > 64)
            {
                Array.Sort(values, left, right - left + 1);
                return;
            }

            double a = values[left], b = values[left + (right - left) / 2], c = values[right];
            double pivot = Math.Max(Math.Min(a, b), Math.Min(Math.Max(a, b), c));
            int i = left, j = right;
            while (i <= j)
            {
                while (values[i] < pivot) i++;
                while (values[j] > pivot) j--;
                if (i > j) break;
                (values[i], values[j]) = (values[j], values[i]);
                i++;
                j--;
            }

            if (rank <= j) right = j;
            else if (rank >= i) left = i;
            else return;
        }
    }
}
