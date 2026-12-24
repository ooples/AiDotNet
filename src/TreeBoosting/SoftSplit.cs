using AiDotNet.Enums;
using System.IO;

namespace AiDotNet.TreeBoosting;

/// <summary>
/// The sigmoid gate of a soft split (Irsoy et al. 2012; Frosst and Hinton 2017), shared by every tree model that has
/// UseSoftTree: a row goes left with weight <c>sigma((threshold - x) / temperature)</c> and right with the rest. As the
/// temperature goes to 0 the gate becomes the hard split's step (left below the threshold, right above it).
/// </summary>
internal static class SoftSplit
{
    /// <summary>The weight with which a row whose split feature is <paramref name="x"/> goes left.</summary>
    /// <param name="threshold">The split threshold.</param>
    /// <param name="x">The row's value of the split feature.</param>
    /// <param name="temperature">The gate's temperature. At 0, a column without spread, the split is hard.</param>
    /// <param name="missingGoesLeft">The side the hard split sends a missing value (NaN) to; it goes there whole.</param>
    internal static double LeftWeight(double threshold, double x, double temperature, bool missingGoesLeft, bool inclusive = false)
    {
        if (double.IsNaN(x))
        {
            return missingGoesLeft ? 1.0 : 0.0;
        }

        // No distance to an infinite threshold (a split of the missing values from the rest) or from an infinite value.
        if (temperature == 0 || double.IsInfinity(threshold) || double.IsInfinity(x))
        {
            return x < threshold || (inclusive && x == threshold) ? 1.0 : 0.0;
        }

        double z = (threshold - x) / temperature;
        return z >= 0 ? 1.0 / (1.0 + Math.Exp(-z)) : Math.Exp(z) / (1.0 + Math.Exp(z));
    }

    /// <summary>Throws unless <paramref name="temperature"/> is positive and finite.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The temperature is zero, negative, NaN or infinite.</exception>
    internal static void ValidateTemperature(double temperature)
    {
        if (!(temperature > 0) || double.IsInfinity(temperature))
        {
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature,
                "SoftTreeTemperature must be positive and finite.");
        }
    }

    /// <summary>Throws unless <paramref name="spread"/> is a defined value.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not defined.</exception>
    internal static void ValidateSpread(SoftTreeSpread spread)
    {
        if (spread != SoftTreeSpread.StandardDeviation && spread != SoftTreeSpread.InterquartileRange)
        {
            throw new ArgumentOutOfRangeException(nameof(spread), spread, "SoftTreeSpread has no such value.");
        }
    }
}

/// <summary>A model's soft-prediction settings and the column spreads they may refer to. Never changes once built.</summary>
internal sealed class SoftTreeSettings
{
    public SoftTreeSettings(bool enabled, double temperature, bool scaled, SoftTreeSpread spread, ColumnSpreads? columns)
    {
        SoftSplit.ValidateTemperature(temperature);
        SoftSplit.ValidateSpread(spread);
        Enabled = enabled;
        Temperature = temperature;
        Scaled = scaled;
        Spread = spread;
        Columns = columns;
        if (!scaled || columns is null) return;

        double[] spreads = columns.Of(spread);
        _scaled = new double[spreads.Length];
        for (int f = 0; f < spreads.Length; f++) _scaled[f] = temperature * spreads[f];
    }

    private readonly double[]? _scaled;

    public bool Enabled { get; }

    public double Temperature { get; }

    public bool Scaled { get; }

    public SoftTreeSpread Spread { get; }

    /// <summary>The spreads of the training columns; null before training.</summary>
    public ColumnSpreads? Columns { get; }

    /// <summary>The gate temperature of every feature, for one prediction call.</summary>
    /// <exception cref="InvalidOperationException">The temperature is relative and the model has not been trained.</exception>
    public GateTemperatures Gates()
    {
        if (Scaled && _scaled is null)
        {
            throw new InvalidOperationException(
                "ScaleSoftTreeTemperature needs the spread of the training columns. Train the model first.");
        }

        return new GateTemperatures(Temperature, _scaled);
    }

    /// <summary>These settings with the given ones replaced.</summary>
    public SoftTreeSettings With(bool? enabled = null, double? temperature = null, bool? scaled = null, SoftTreeSpread? spread = null)
        => new(enabled ?? Enabled, temperature ?? Temperature, scaled ?? Scaled, spread ?? Spread, Columns);

    public SoftTreeSettings WithColumns(ColumnSpreads? columns) => new(Enabled, Temperature, Scaled, Spread, columns);

    /// <param name="writer">The destination.</param>
    /// <param name="withColumns">False for a member tree, whose ensemble keeps the spreads once for all of them.</param>
    public void Write(BinaryWriter writer, bool withColumns = true)
    {
        writer.Write(Enabled);
        writer.Write(Temperature);
        writer.Write(Scaled);
        writer.Write((int)Spread);
        writer.Write(withColumns && Columns is not null);
        if (withColumns) Columns?.Write(writer);
    }

    public static SoftTreeSettings Read(BinaryReader reader)
        => new(reader.ReadBoolean(), reader.ReadDouble(), reader.ReadBoolean(), (SoftTreeSpread)reader.ReadInt32(),
            reader.ReadBoolean() ? ColumnSpreads.Read(reader) : null);
}

/// <summary>The temperature of each feature's gates: one for all, or one per feature.</summary>
internal readonly struct GateTemperatures(double temperature, double[]? perFeature)
{
    public double Of(int feature) => perFeature is null ? temperature : perFeature[feature];
}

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

    public static ColumnSpreads Read(BinaryReader reader)
    {
        var spreads = new ColumnSpreads(new double[reader.ReadInt32()], Array.Empty<double>());
        var ranges = new double[spreads._deviations.Length];
        for (int f = 0; f < ranges.Length; f++) spreads._deviations[f] = reader.ReadDouble();
        for (int f = 0; f < ranges.Length; f++) ranges[f] = reader.ReadDouble();
        return new ColumnSpreads(spreads._deviations, ranges);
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
