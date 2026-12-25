using AiDotNet.Clustering.SpatialIndex;

namespace AiDotNet.Clustering.Base;

/// <summary>Finds rows equal to a stored row in constant time each, by a hash of their values.</summary>
internal sealed class RowLookup
{
    private readonly double[] _values;
    private readonly int _columns;
    private readonly int[] _first;
    private readonly int[] _next;

    private RowLookup(double[] values, int rows, int columns)
    {
        _values = values;
        _columns = columns;
        _first = new int[Math.Max(1, rows)];
        _next = new int[rows];
        for (int i = 0; i < _first.Length; i++) _first[i] = -1;

        // Added from the last row to the first, so that the first of several equal rows is found.
        for (int row = rows - 1; row >= 0; row--)
        {
            int slot = Slot(values, row * columns);
            _next[row] = _first[slot];
            _first[slot] = row;
        }
    }

    public static RowLookup Of<T>(Matrix<T> rows) => new(RowMetric.ToRowMajor(rows), rows.Rows, rows.Columns);

    /// <summary>For every row of <paramref name="queries"/>, the first stored row equal to it, or -1.</summary>
    public int[] Find<T>(Matrix<T> queries)
    {
        if (queries.Rows > 0 && queries.Columns != _columns)
        {
            throw new ArgumentException($"The rows have {queries.Columns} columns; the stored rows have {_columns}.", nameof(queries));
        }

        var values = RowMetric.ToRowMajor(queries);
        var found = new int[queries.Rows];
        for (int i = 0; i < found.Length; i++)
        {
            int row = _first[Slot(values, i * _columns)];
            while (row >= 0 && !Equal(values, i * _columns, row * _columns)) row = _next[row];
            found[i] = row;
        }

        return found;
    }

    private int Slot(double[] values, int offset)
    {
        ulong hash = 14695981039346656037UL;
        for (int j = 0; j < _columns; j++)
        {
            // Adding 0.0 turns -0.0 into 0.0, which it equals.
            hash = unchecked((hash ^ (ulong)BitConverter.DoubleToInt64Bits(values[offset + j] + 0.0)) * 1099511628211UL);
            hash ^= hash >> 32;
        }

        return (int)(hash % (ulong)_first.Length);
    }

    private bool Equal(double[] values, int offset, int stored)
    {
        for (int j = 0; j < _columns; j++)
        {
            if (values[offset + j] != _values[stored + j]) return false;
        }

        return true;
    }
}
