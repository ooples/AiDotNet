namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>What one forward pass of TabR looks at: the known rows with their targets, and how the rows of the pass relate to them.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class TabRLookup<T>
{
    /// <summary>Whether the pass trains, so gradients flow through the known rows too.</summary>
    internal bool IsTraining { get; set; }

    /// <summary>The known rows other than those of the batch, or null when there are none.</summary>
    internal Tensor<T>? Known { get; set; }

    /// <summary>The targets of <see cref="Known"/>.</summary>
    internal Tensor<T>? Targets { get; set; }

    /// <summary>The rows of the batch that are known rows themselves. They come before <see cref="Known"/>.</summary>
    internal int[] BatchRows { get; set; } = Array.Empty<int>();

    /// <summary>The targets of <see cref="BatchRows"/>.</summary>
    internal Tensor<T>? BatchTargets { get; set; }

    /// <summary>For each row of the batch its own place among the known rows, which it must not look at, or -1.</summary>
    internal int[] Self { get; set; } = Array.Empty<int>();

    /// <summary>Changes whenever the known rows change.</summary>
    internal long Version { get; set; }

    /// <summary>The keys of <see cref="Known"/> once a prediction has computed them.</summary>
    internal Tensor<T>? Keys { get; set; }
}

/// <summary>Finds rows of a batch among the known rows by their content.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class TabRRowIndex<T>
{
    private readonly Dictionary<long, List<int>> _places = new();
    private readonly List<long> _targets = new();

    internal TabRRowIndex(Tensor<T> rows, Tensor<T> targets) => Add(Hashes(rows), Hashes(targets));

    internal int Count => _targets.Count;

    internal void Add(long[] rows, long[] targets)
    {
        for (int i = 0; i < rows.Length; i++)
        {
            if (!_places.TryGetValue(rows[i], out var places)) _places[rows[i]] = places = new List<int>();
            places.Add(_targets.Count);
            _targets.Add(targets[i]);
        }
    }

    /// <summary>
    /// Gets the place of each row, or -1 for an unknown one. Rows that are equal including their targets can stand for each other,
    /// so equal rows of the batch get different places while there are any.
    /// </summary>
    internal int[] Find(long[] rows, long[]? targets)
    {
        var used = new HashSet<int>();
        return rows.Select((row, i) =>
        {
            if (!_places.TryGetValue(row, out var places)) return -1;
            var same = targets is null ? places : places.Where(place => _targets[place] == targets[i]).ToList();
            if (same.Count == 0) return -1;
            int free = same.FindIndex(place => !used.Contains(place));
            int found = same[Math.Max(free, 0)];
            used.Add(found);
            return found;
        }).ToArray();
    }

    /// <summary>Gets a 64-bit number for each row of a table that stands for its content.</summary>
    internal static long[] Hashes(Tensor<T> table)
    {
        int rows = table.Shape[0], columns = table.Shape[1];
        var values = table.Contiguous().Cast<double>().ToArray();
        var hashes = new long[rows];
        for (int row = 0; row < rows; row++)
        {
            ulong hash = 14695981039346656037UL;
            for (int column = 0; column < columns; column++)
            {
                hash = unchecked((hash ^ (ulong)BitConverter.DoubleToInt64Bits(values[row * columns + column])) * 1099511628211UL);
                hash ^= hash >> 32;
            }
            hashes[row] = unchecked((long)hash);
        }
        return hashes;
    }
}
