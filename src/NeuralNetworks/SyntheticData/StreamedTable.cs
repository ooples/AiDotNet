using System.Collections.Generic;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>A table that is read from its source again and again instead of being held in memory.</summary>
internal sealed class StreamedTable<T>
{
    // 512 MB in double precision.
    private const long DefaultCells = 64L * 1024 * 1024;

    private readonly Func<int?, IEnumerable<Vector<T>>> _read;
    private readonly long _cells;

    /// <summary>Creates the table.</summary>
    /// <param name="rows">The number of rows.</param>
    /// <param name="read">Reads every row: in a random order for a seed, in the source's own order for null.</param>
    /// <param name="cells">The most cells <see cref="ColumnGroups"/> holds at once.</param>
    public StreamedTable(int rows, Func<int?, IEnumerable<Vector<T>>> read, long cells = DefaultCells)
    {
        if (rows <= 0) throw new ArgumentException("The table has no rows.", nameof(rows));
        Rows = rows;
        _read = read;
        _cells = cells;
        Columns = read(null).FirstOrDefault()?.Length ?? 0;
        if (Columns == 0) throw new ArgumentException("The table has no columns.", nameof(read));
    }

    /// <summary>The number of rows.</summary>
    public int Rows { get; }

    /// <summary>The number of columns.</summary>
    public int Columns { get; }

    /// <summary>
    /// The whole table, as many columns at a time as fit in the memory limit, at least one. Each group takes one pass over the
    /// source.
    /// </summary>
    /// <returns>The number of each group's first column, and its cells.</returns>
    public IEnumerable<(int First, Matrix<T> Cells)> ColumnGroups()
    {
        int width = (int)Math.Max(1, Math.Min(Columns, _cells / Rows));
        for (int first = 0; first < Columns; first += width)
        {
            var cells = new Matrix<T>(Rows, Math.Min(width, Columns - first));
            int row = 0;
            foreach (var values in Read(null))
            {
                for (int column = 0; column < cells.Columns; column++) cells[row, column] = values[first + column];
                row++;
            }

            yield return (first, cells);
        }
    }

    /// <summary>Every row once, in a random order, in blocks of a given size; the last one may be smaller.</summary>
    public IEnumerable<Matrix<T>> Batches(int size, int seed)
    {
        int left = Rows, row = 0;
        Matrix<T>? block = null;
        foreach (var values in Read(seed))
        {
            block ??= new Matrix<T>(Math.Min(size, left), Columns);
            block.SetRow(row++, values);
            if (row < block.Rows) continue;
            yield return block;
            left -= row;
            row = 0;
            block = null;
        }
    }

    private IEnumerable<Vector<T>> Read(int? seed)
    {
        int count = 0;
        foreach (var values in _read(seed))
        {
            if (values.Length != Columns)
                throw new ArgumentException($"A row has {values.Length} values, but the first one has {Columns}.");
            if (++count > Rows) break;
            yield return values;
        }

        if (count != Rows)
            throw new InvalidOperationException(
                $"The data loader promised {Rows} rows and handed out {(count > Rows ? "more" : count.ToString())}. A generator reads "
                + "the table several times, so every pass must hand out the same rows.");
    }
}
