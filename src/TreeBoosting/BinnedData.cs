namespace AiDotNet.TreeBoosting;

/// <summary>How a training column maps to histogram bins.</summary>
internal sealed class FeatureBins
{
    private FeatureBins(double[] edges, bool isCategorical, bool hasMissing)
    {
        Edges = edges;
        IsCategorical = isCategorical;
        HasMissing = hasMissing;
    }

    /// <summary>
    /// Ascending. For a numeric feature the upper bin edges: bin b holds <c>Edges[b - 1] &lt; x &lt;= Edges[b]</c>.
    /// For a categorical feature the known categories, one per bin.
    /// </summary>
    public double[] Edges { get; }

    public bool IsCategorical { get; }

    public bool HasMissing { get; }

    /// <summary>Bins for present values. Missing values take the next one, when training had any.</summary>
    public int Count => IsCategorical ? Edges.Length : Edges.Length + 1;

    public int TotalBins => Count + (HasMissing ? 1 : 0);

    public static FeatureBins Numeric(double[] edges, bool hasMissing) => new(edges, false, hasMissing);

    public static FeatureBins Categorical(double[] categories, bool hasMissing) => new(categories, true, hasMissing);

    /// <summary>The bin of a training value; every training category is known.</summary>
    public int BinOf(double value)
    {
        if (double.IsNaN(value)) return Count;
        if (IsCategorical) return Array.BinarySearch(Edges, value);

        int low = 0;
        int high = Edges.Length;
        while (low < high)
        {
            int middle = (low + high) >> 1;
            if (Edges[middle] < value) low = middle + 1;
            else high = middle;
        }

        return low;
    }
}

/// <summary>
/// Reads one column of bins. The implementations are structs, so a generic method over them compiles to a loop of its
/// own per storage width, without a virtual call per row.
/// </summary>
internal interface IBinColumn
{
    int this[int row] { get; }
}

internal readonly struct ByteBins : IBinColumn
{
    private readonly byte[] _bins;

    public ByteBins(byte[] bins) => _bins = bins;

    public int this[int row] => _bins[row];
}

internal readonly struct WideBins : IBinColumn
{
    private readonly ushort[] _bins;

    public WideBins(ushort[] bins) => _bins = bins;

    public int this[int row] => _bins[row];
}

/// <summary>Training data as feature-major bin numbers, one byte per value where the bins fit.</summary>
internal sealed class BinnedData
{
    private const int SampleRows = 200_000;
    private const double LargestEdge = 1e300;

    private BinnedData(FeatureBins[] features, byte[]?[] narrow, ushort[]?[] wide, int rows, ColumnSpreads spreads)
    {
        Spreads = spreads;
        Features = features;
        Narrow = narrow;
        Wide = wide;
        Rows = rows;
    }

    public FeatureBins[] Features { get; }

    /// <summary>Columns of at most 256 bins; null where <see cref="Wide"/> holds the column.</summary>
    public byte[]?[] Narrow { get; }

    public ushort[]?[] Wide { get; }

    public int Rows { get; }

    /// <summary>
    /// The spread of each numeric column over the rows its edges came from: every row up to 200,000, a random 200,000
    /// beyond that. A categorical column has none, because its splits are always hard.
    /// </summary>
    public ColumnSpreads Spreads { get; }

    /// <summary>Finds each feature's bins as scikit-learn does and bins the columns.</summary>
    /// <param name="columns">The features, <c>columns[feature][row]</c>.</param>
    /// <param name="weights">Row weights, or null.</param>
    /// <param name="maxBins">Most bins for present values of a feature.</param>
    /// <param name="isCategorical">Marks the categorical features.</param>
    /// <param name="random">Draws the rows used for the edges when there are more than 200,000.</param>
    /// <param name="parallel">The thread limit.</param>
    public static BinnedData Create(double[][] columns, double[]? weights, int maxBins, bool[] isCategorical,
        Random random, ParallelOptions parallel)
    {
        int rows = columns[0].Length;
        int[]? sample = rows > SampleRows ? DrawRows(rows, weights, random) : null;
        // The draw already followed the weights, so the sampled rows count alike.
        double[]? edgeWeights = sample is null ? weights : null;

        var features = new FeatureBins[columns.Length];
        var narrow = new byte[]?[columns.Length];
        var wide = new ushort[]?[columns.Length];
        var categoryCounts = new int[columns.Length];
        ColumnSpreads spreads = ColumnSpreads.Empty(columns.Length);
        WorkSharing.For(columns.Length, parallel, f =>
        {
            double[] column = columns[f];
            bool hasMissing = false;
            for (int i = 0; i < column.Length && !hasMissing; i++) hasMissing = double.IsNaN(column[i]);

            FeatureBins bins;
            if (isCategorical[f])
            {
                double[] categories = Categories(column);
                categoryCounts[f] = categories.Length;
                spreads.SetFromSorted(f, ReadOnlySpan<double>.Empty);
                if (categories.Length > maxBins) return;

                bins = FeatureBins.Categorical(categories, hasMissing);
            }
            else
            {
                bins = FeatureBins.Numeric(FindEdges(column, sample, edgeWeights, maxBins, spreads, f), hasMissing);
            }

            features[f] = bins;
            if (bins.TotalBins <= 256)
            {
                var codes = new byte[column.Length];
                for (int i = 0; i < codes.Length; i++) codes[i] = (byte)bins.BinOf(column[i]);
                narrow[f] = codes;
            }
            else
            {
                var codes = new ushort[column.Length];
                for (int i = 0; i < codes.Length; i++) codes[i] = (ushort)bins.BinOf(column[i]);
                wide[f] = codes;
            }
        });

        // Checked in feature order, so the message does not depend on which thread came first.
        for (int f = 0; f < columns.Length; f++)
        {
            if (categoryCounts[f] > maxBins)
            {
                throw new ArgumentException(
                    $"Categorical feature {f} has {categoryCounts[f]} categories; MaxBins allows {maxBins}.");
            }
        }

        return new BinnedData(features, narrow, wide, rows, spreads);
    }

    /// <summary>
    /// The bin numbers of up to four byte columns side by side, one number per row with the first column in its lowest
    /// byte. A node's rows lie scattered, so reading a row's bins together saves most of the trips to main memory.
    /// </summary>
    public uint[] Pack(byte[][] columns)
    {
        var packed = new uint[Rows];
        for (int c = 0; c < columns.Length; c++)
        {
            byte[] column = columns[c];
            int shift = 8 * c;
            for (int i = 0; i < packed.Length; i++) packed[i] |= (uint)column[i] << shift;
        }

        return packed;
    }

    private static int[] DrawRows(int rows, double[]? weights, Random random)
    {
        var drawn = new int[SampleRows];
        if (weights is null)
        {
            for (int i = 0; i < drawn.Length; i++) drawn[i] = random.Next(rows);
            return drawn;
        }

        var cumulative = new double[rows];
        double total = 0;
        for (int i = 0; i < rows; i++)
        {
            total += weights[i];
            cumulative[i] = total;
        }

        for (int i = 0; i < drawn.Length; i++)
        {
            // The first row whose cumulative weight exceeds the draw, so a row of weight zero is never drawn.
            double target = random.NextDouble() * total;
            int low = 0;
            int high = rows - 1;
            while (low < high)
            {
                int middle = (low + high) >> 1;
                if (cumulative[middle] > target) high = middle;
                else low = middle + 1;
            }

            drawn[i] = low;
        }

        return drawn;
    }

    private static double[] Categories(double[] column)
    {
        var sorted = (double[])column.Clone();
        Array.Sort(sorted);
        return Distinct(sorted, FirstPresent(sorted));
    }

    // Array.Sort puts NaN before every number.
    private static int FirstPresent(double[] sorted)
    {
        int start = 0;
        while (start < sorted.Length && double.IsNaN(sorted[start])) start++;
        return start;
    }

    private static double[] Distinct(double[] sorted, int start)
    {
        int count = 0;
        for (int i = start; i < sorted.Length; i++)
        {
            if (i == start || sorted[i] != sorted[i - 1]) count++;
        }

        var distinct = new double[count];
        int next = 0;
        for (int i = start; i < sorted.Length; i++)
        {
            if (i == start || sorted[i] != sorted[i - 1]) distinct[next++] = sorted[i];
        }

        return distinct;
    }

    // Also records the column's spread, for which it already has the values in order.
    private static double[] FindEdges(double[] column, int[]? sample, double[]? weights, int maxBins,
        ColumnSpreads spreads, int feature)
    {
        double[] values;
        double[]? valueWeights = null;
        if (weights is not null)
        {
            var keptValues = new List<double>(column.Length);
            var keptWeights = new List<double>(column.Length);
            for (int i = 0; i < column.Length; i++)
            {
                if (weights[i] == 0 || double.IsNaN(column[i])) continue;
                keptValues.Add(column[i]);
                keptWeights.Add(weights[i]);
            }

            values = keptValues.ToArray();
            valueWeights = keptWeights.ToArray();
            Array.Sort(values, valueWeights);
        }
        else if (sample is null)
        {
            values = (double[])column.Clone();
            Array.Sort(values);
        }
        else
        {
            values = new double[sample.Length];
            for (int i = 0; i < values.Length; i++) values[i] = column[sample[i]];
            Array.Sort(values);
        }

        int start = FirstPresent(values);
        spreads.SetFromSorted(feature, new ReadOnlySpan<double>(values, start, values.Length - start));
        double[] distinct = Distinct(values, start);
        if (distinct.Length <= 1) return Array.Empty<double>();

        double[] edges;
        if (distinct.Length <= maxBins)
        {
            edges = new double[distinct.Length - 1];
            for (int i = 0; i < edges.Length; i++) edges[i] = (distinct[i] + distinct[i + 1]) / 2;
        }
        else
        {
            edges = valueWeights is null
                ? Quantiles(values, start, maxBins)
                : WeightedQuantiles(values, valueWeights, maxBins);
        }

        for (int i = 0; i < edges.Length; i++) edges[i] = Math.Min(edges[i], LargestEdge);
        return Distinct(edges, 0);
    }

    // numpy's "averaged_inverted_cdf", in numpy's order of operations: whether a rank is whole depends on the rounding.
    private static double[] Quantiles(double[] sorted, int start, int maxBins)
    {
        int count = sorted.Length - start;
        double step = 100.0 / maxBins;
        var edges = new double[maxBins - 1];
        for (int i = 1; i < maxBins; i++)
        {
            double rank = count * (i * step / 100.0) - 1;
            double floor = Math.Floor(rank);
            int below = start + Math.Min(count - 1, Math.Max(0, (int)floor));
            int above = Math.Min(sorted.Length - 1, below + 1);
            edges[i - 1] = rank == floor
                ? sorted[above] - (sorted[above] - sorted[below]) * 0.5
                : sorted[above];
        }

        return edges;
    }

    private static double[] WeightedQuantiles(double[] sorted, double[] weights, int maxBins)
    {
        var cumulative = new double[weights.Length];
        double total = 0;
        for (int i = 0; i < weights.Length; i++)
        {
            total += weights[i];
            cumulative[i] = total;
        }

        double step = 100.0 / maxBins;
        var edges = new double[maxBins - 1];
        for (int i = 1; i < maxBins; i++)
        {
            double rank = i * step / 100.0 * total;
            int index = Math.Min(sorted.Length - 1, WeightedOrder.FirstAtLeast(cumulative, rank));
            int next = Math.Min(sorted.Length - 1, index + 1);
            edges[i - 1] = cumulative[index] - rank > WeightedOrder.Epsilon
                ? sorted[index]
                : (sorted[index] + sorted[next]) / 2;
        }

        // Negative weights can make the cumulative sum fall, which leaves the edges out of order.
        Array.Sort(edges);
        return edges;
    }
}

/// <summary>Order statistics as numpy and scikit-learn define them.</summary>
internal static class WeightedOrder
{
    /// <summary>The distance from 1 to the next double.</summary>
    public const double Epsilon = 2.220446049250313e-16;

    /// <summary>The first index whose value is at least <paramref name="target"/>, or the length.</summary>
    public static int FirstAtLeast(double[] ascending, double target)
    {
        int low = 0;
        int high = ascending.Length;
        while (low < high)
        {
            int middle = (low + high) >> 1;
            if (ascending[middle] < target) low = middle + 1;
            else high = middle;
        }

        return low;
    }

    /// <summary>The level quantile: linear interpolation without weights, the inverted distribution with them.</summary>
    /// <param name="values">The values; sorted in place.</param>
    /// <param name="weights">Their weights, or null; reordered with the values.</param>
    /// <param name="level">Between 0 and 1.</param>
    public static double Quantile(double[] values, double[]? weights, double level)
    {
        // The references take a percentage; the round trip keeps their rounding.
        level = 100 * level / 100;
        if (weights is null)
        {
            Array.Sort(values);
            double position = level * (values.Length - 1);
            int below = (int)Math.Floor(position);
            int above = Math.Min(values.Length - 1, below + 1);
            double fraction = position - below;
            double difference = values[above] - values[below];
            return fraction >= 0.5 ? values[above] - difference * (1 - fraction) : values[below] + difference * fraction;
        }

        Array.Sort(values, weights);
        double total = 0;
        var cumulative = new double[weights.Length];
        for (int i = 0; i < weights.Length; i++)
        {
            total += weights[i];
            cumulative[i] = total;
        }

        double target = level * total;
        if (target == 0) target = double.Epsilon;
        return values[Math.Min(values.Length - 1, FirstAtLeast(cumulative, target))];
    }
}
