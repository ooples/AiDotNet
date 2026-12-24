using System.IO;
using AiDotNet.Enums;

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
    /// <param name="inclusive">Whether the hard split includes a tied value on the left.</param>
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
