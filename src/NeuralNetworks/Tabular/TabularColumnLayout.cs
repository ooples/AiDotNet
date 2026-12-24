using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// Which columns of a table are numbers and which are category codes, and how to read each kind out of one input tensor.
/// </summary>
/// <remarks>
/// A tabular network receives a table as one <c>[rows, columns]</c> tensor. Categorical columns hold integer codes from 0
/// up to their number of categories minus 1.
/// </remarks>
internal sealed class TabularColumnLayout<T>
{
    private readonly Tensor<T>? _limits;
    private readonly Tensor<T>? _offsets;
    private Tensor<T>[]? _oneHotTables;

    internal TabularColumnLayout(int columnCount, int[]? categoricalColumns, int[]? cardinalities)
    {
        if (columnCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(columnCount), columnCount, "The table must have at least one column.");
        ColumnCount = columnCount;
        Cardinalities = cardinalities is null ? Array.Empty<int>() : (int[])cardinalities.Clone();
        CategoricalColumns = TabularColumnLayout.ResolveCategoricalColumns(columnCount, categoricalColumns, Cardinalities);
        var categorical = new HashSet<int>(CategoricalColumns);
        NumericalColumns = Enumerable.Range(0, columnCount).Where(column => !categorical.Contains(column)).ToArray();
        CategoryCount = Cardinalities.Sum();
        if (Cardinalities.Length == 0) return;

        var ops = MathHelper.GetNumericOperations<T>();
        // Codes and offsets are stored in T: refuse a table whose largest index T can't represent exactly.
        if (CategoryCount > 1 && (ops.ToDouble(ops.FromDouble(CategoryCount - 1)) != CategoryCount - 1
                                  || ops.ToDouble(ops.FromDouble(CategoryCount - 2)) != CategoryCount - 2))
            throw new ArgumentException(
                $"The categorical columns have {CategoryCount} categories in total, more than {typeof(T).Name} can number exactly. "
                + "Use float or double.", nameof(cardinalities));
        var limits = new double[Cardinalities.Length];
        var offsets = new double[Cardinalities.Length];
        int offset = 0;
        for (int i = 0; i < Cardinalities.Length; i++)
        {
            limits[i] = Cardinalities[i] - 1;
            offsets[i] = offset;
            offset += Cardinalities[i];
        }
        _limits = new Tensor<double>(new[] { 1, limits.Length }, new Vector<double>(limits)).Cast<T>();
        _offsets = new Tensor<double>(new[] { 1, offsets.Length }, new Vector<double>(offsets)).Cast<T>();
    }

    internal int ColumnCount { get; }

    internal int[] NumericalColumns { get; }

    internal int[] CategoricalColumns { get; }

    internal int[] Cardinalities { get; }

    /// <summary>The number of categories of all categorical columns together.</summary>
    internal int CategoryCount { get; }

    /// <summary>The numeric columns of <paramref name="rows"/>, in table order, or null when there are none.</summary>
    internal Tensor<T>? Numerical(IEngine engine, Tensor<T> rows)
        => NumericalColumns.Length == 0 ? null : Select(engine, rows, NumericalColumns);

    /// <summary>
    /// The category codes of <paramref name="rows"/>, each shifted by the number of categories in the columns before it, so
    /// one table can hold the entries of all columns. Null when there are no categorical columns.
    /// </summary>
    /// <exception cref="ArgumentException">A code is not a whole number from 0 to the column's cardinality minus 1.</exception>
    internal Tensor<T>? CategoryIndices(IEngine engine, Tensor<T> rows)
    {
        if (_limits is null || _offsets is null) return null;
        var codes = Validated(engine, Select(engine, rows, CategoricalColumns));
        return engine.TensorAdd(codes, engine.TensorBroadcastTo(_offsets, codes._shape));
    }

    /// <summary>
    /// The entry of each categorical column's code in that column's own table, <c>[rows, width of the table]</c> each.
    /// </summary>
    /// <exception cref="ArgumentException">A code is not a whole number from 0 to the column's cardinality minus 1.</exception>
    internal Tensor<T>[] Embed(IEngine engine, Tensor<T> rows, Tensor<T>[] tables)
    {
        if (tables.Length == 0) return tables;
        var codes = Validated(engine, Select(engine, rows, CategoricalColumns));
        int count = rows.Shape[0];
        return tables.Select((table, i) => engine.Reshape(
            Lookup(engine, table, engine.TensorSlice(codes, new[] { 0, i }, new[] { count, 1 })),
            new[] { count, table.Shape[1] })).ToArray();
    }

    /// <summary>
    /// The one-hot code of each categorical column, <c>[rows, categories of the column]</c> each: 1 for the row's category and 0
    /// for the others.
    /// </summary>
    /// <exception cref="ArgumentException">A code is not a whole number from 0 to the column's cardinality minus 1.</exception>
    internal Tensor<T>[] OneHot(IEngine engine, Tensor<T> rows)
    {
        _oneHotTables ??= Cardinalities.Select(count =>
        {
            using var noGradient = new NoGradScope<T>();
            return engine.TensorOneHot<T>(new Tensor<int>(new[] { count }, new Vector<int>(Enumerable.Range(0, count).ToArray())), count);
        }).ToArray();
        return Embed(engine, rows, _oneHotTables);
    }

    /// <summary>The rows of <paramref name="table"/> that <paramref name="indices"/> name.</summary>
    internal static Tensor<T> Lookup(IEngine engine, Tensor<T> table, Tensor<T> indices)
    {
        // A recorded step replays with new rows, so the indices must stay part of the recording.
        if (GraphMode.IsActive) return engine.TensorEmbeddingLookupFromFloatIndices(table, indices);
        Tensor<int> codes;
        using (new NoGradScope<T>()) codes = indices.Cast<int>();
        return engine.TensorEmbeddingLookup<T, int>(table, codes);
    }

    internal Tensor<T> Select(IEngine engine, Tensor<T> rows, int[] columns)
    {
        if (rows.Rank != 2 || rows.Shape[1] != ColumnCount)
            throw new ArgumentException(
                $"Expected a table of [rows, {ColumnCount}]; got [{string.Join(", ", rows.Shape.ToArray())}].", nameof(rows));
        if (columns.Length == ColumnCount && columns.Select((column, i) => column == i).All(same => same)) return rows;
        int count = rows.Shape[0];
        var parts = new List<Tensor<T>>();
        for (int i = 0; i < columns.Length;)
        {
            int start = i;
            do i++; while (i < columns.Length && columns[i] == columns[i - 1] + 1);
            parts.Add(engine.TensorSlice(rows, new[] { 0, columns[start] }, new[] { count, i - start }));
        }
        return parts.Count == 1 ? parts[0] : engine.TensorConcatenate(parts.ToArray(), axis: 1);
    }

    // A recorded step replays with new rows, so the check has to be part of the recording.
    private Tensor<T> Validated(IEngine engine, Tensor<T> codes)
    {
        var scope = GraphMode.Current;
        if (scope is null)
        {
            ThrowOnInvalidCode(engine, codes);
            return codes;
        }

        var captured = codes;
        return scope.RecordUnary(LazyNodeType.Custom, "ValidateCategoryCodes", codes, codes._shape,
            (replayEngine, result) =>
            {
                ThrowOnInvalidCode(replayEngine, captured);
                DirectGpuTensorEngine.CopyResultInto(replayEngine, captured, result);
            },
            static (_, _, _, _, _, _) => { });
    }

    private void ThrowOnInvalidCode(IEngine engine, Tensor<T> codes)
    {
        if (codes.Length == 0 || _limits is null) return;
        var ops = MathHelper.GetNumericOperations<T>();
        int bad;
        using (new NoGradScope<T>())
        {
            var limits = engine.TensorBroadcastTo(_limits, codes._shape);
            // A whole number inside the range equals itself truncated and clamped; NaN equals nothing.
            var allowed = engine.TensorMin(engine.TensorMax(engine.TensorTrunc(codes), new Tensor<T>(codes._shape)), limits);
            var matches = engine.Reshape(engine.TensorEquals(codes, allowed), new[] { codes.Length });
            bad = ops.LessThan(engine.TensorMinValue(matches), ops.One) ? engine.TensorArgMin(matches, 0)[0] : -1;
        }
        if (bad < 0) return;
        int position = bad % Cardinalities.Length;
        throw new ArgumentException(
            $"Row {bad / Cardinalities.Length}, column {CategoricalColumns[position]} holds {ops.ToDouble(codes.GetFlat(bad))}, but this "
            + $"categorical column has {Cardinalities[position]} categories and needs whole numbers from 0 to {Cardinalities[position] - 1}.");
    }
}

/// <summary>The checks of a column description that need no numeric type.</summary>
internal static class TabularColumnLayout
{
    /// <summary>
    /// The indexes of the categorical columns: the given ones, or the last columns of the table when none are given.
    /// </summary>
    internal static int[] ResolveCategoricalColumns(int columnCount, int[]? categoricalColumns, int[] cardinalities)
    {
        for (int i = 0; i < cardinalities.Length; i++)
            if (cardinalities[i] <= 0)
                throw new ArgumentException($"CategoricalCardinalities[{i}] is {cardinalities[i]}, but a column needs at least one category.");
        if (categoricalColumns is null || (categoricalColumns.Length == 0 && cardinalities.Length > 0))
        {
            if (cardinalities.Length > columnCount)
                throw new ArgumentException(
                    $"CategoricalCardinalities describes {cardinalities.Length} columns, but the table has only {columnCount}.");
            return Enumerable.Range(columnCount - cardinalities.Length, cardinalities.Length).ToArray();
        }

        if (categoricalColumns.Length != cardinalities.Length)
            throw new ArgumentException(
                $"CategoricalColumns names {categoricalColumns.Length} columns and CategoricalCardinalities gives the size of "
                + $"{cardinalities.Length}; they must have the same length.");
        var seen = new HashSet<int>();
        foreach (int column in categoricalColumns)
        {
            if (column < 0 || column >= columnCount)
                throw new ArgumentException($"CategoricalColumns contains {column}, but the table's columns are 0 to {columnCount - 1}.");
            if (!seen.Add(column))
                throw new ArgumentException($"CategoricalColumns contains column {column} twice.");
        }
        return (int[])categoricalColumns.Clone();
    }
}
