using System.Globalization;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// What every synthetic table generator does with the caller's table before its own training and after its own sampling:
/// checks the input, finds the column types, and swaps category values for category numbers and back.
/// </summary>
/// <remarks>
/// A categorical cell holds either one of the column's values or the number of one of its labels. Which of the two follows
/// from the labels alone: when every label is a number ("1", "2", "3") the cell holds that number, otherwise ("red",
/// "green") it holds the label's position. A generator only ever sees positions, so categories {1, 2, 3} can't be mistaken
/// for positions 1 and 2 plus an unknown value.
/// </remarks>
internal static class GeneratorTable<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Checks the arguments of a fit.</summary>
    public static void Validate(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int epochs, int minimumEpochs)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (columns is null) throw new ArgumentNullException(nameof(columns));
        if (data.Rows == 0 || data.Columns == 0)
            throw new ArgumentException("Data matrix must not be empty.", nameof(data));
        if (columns.Count == 0)
            throw new ArgumentException("Column metadata list must not be empty.", nameof(columns));
        if (columns.Count != data.Columns)
            throw new ArgumentException(
                $"Column metadata count ({columns.Count}) must match data column count ({data.Columns}).", nameof(columns));
        for (int c = 0; c < columns.Count; c++)
            if (columns[c] is null) throw new ArgumentException($"The description of column {c} is null.", nameof(columns));
        if (epochs < minimumEpochs)
            throw new ArgumentOutOfRangeException(nameof(epochs),
                minimumEpochs > 0 ? "Epochs must be positive." : "Epochs cannot be negative.");
    }

    /// <summary>
    /// The column types of a table nobody described. A column with exactly two different values is a category; every other
    /// column is continuous, because whole numbers may just as well be counts, years or identifiers.
    /// </summary>
    public static List<ColumnMetadata> DetectColumns(Matrix<T> data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        var columns = new List<ColumnMetadata>(data.Columns);
        for (int c = 0; c < data.Columns; c++)
        {
            var distinct = new HashSet<double>();
            foreach (double value in ColumnValues(data, c))
            {
                if (!double.IsNaN(value)) distinct.Add(value);
                if (distinct.Count > 2) break;
            }

            columns.Add(new ColumnMetadata($"column_{c}",
                distinct.Count == 2 ? ColumnDataType.Categorical : ColumnDataType.Continuous, columnIndex: c));
        }

        return columns;
    }

    /// <summary>
    /// Copies of the column descriptions, numbered, with the statistics of the numeric columns and, for a categorical
    /// column given without categories, the values the data holds.
    /// </summary>
    public static List<ColumnMetadata> Prepare(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
    {
        var prepared = new List<ColumnMetadata>(columns.Count);
        for (int c = 0; c < columns.Count; c++)
        {
            var column = columns[c].Clone();
            column.ColumnIndex = c;
            if (column.IsNumerical) ComputeStatistics(data, c, column);
            else InferCategories(data, column);
            prepared.Add(column);
        }

        return prepared;
    }

    /// <summary>Gives a categorical column without categories the values the data holds, in ascending order.</summary>
    public static void InferCategories(Matrix<T> data, ColumnMetadata column)
    {
        if (!column.IsCategorical || column.NumCategories > 0) return;
        column.Categories = ColumnValues(data, column.ColumnIndex).Where(value => !double.IsNaN(value)).Distinct()
            .OrderBy(value => value).Select(value => value.ToString("R", CultureInfo.InvariantCulture)).ToList().AsReadOnly();
        column.CategoriesInferredFromData = true;
    }

    /// <summary>The table with every category value replaced by the number of its category.</summary>
    /// <param name="data">The caller's table, which is left as it is.</param>
    /// <param name="columns">The prepared column descriptions.</param>
    /// <param name="allowMissing">Whether the generator learns from tables with missing (NaN) cells.</param>
    /// <exception cref="ArgumentException">A cell is missing, infinite or not one of its column's categories.</exception>
    public static Matrix<T> Encode(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, bool allowMissing)
    {
        Matrix<T>? encoded = null;
        for (int c = 0; c < columns.Count; c++)
        {
            var column = columns[c];
            double[] cells = ColumnValues(data, c);
            Dictionary<double, int>? positions = column.IsCategorical ? CategoryPositions(column) : null;
            bool changed = false;
            for (int row = 0; row < cells.Length; row++)
            {
                double cell = cells[row];
                if (double.IsNaN(cell))
                {
                    if (allowMissing) continue;
                    throw new ArgumentException(
                        $"Row {row} of column '{column.Name}' is missing (NaN). Fill or remove missing cells first, or use "
                        + "MisGANGenerator, which learns from tables with missing cells.", nameof(data));
                }

                if (double.IsInfinity(cell))
                    throw new ArgumentException($"Row {row} of column '{column.Name}' is infinite.", nameof(data));
                // A column described without categories already holds their numbers.
                if (!column.IsCategorical || column.NumCategories == 0) continue;

                int position;
                if (positions is null)
                {
                    position = cell >= 0 && cell < column.NumCategories && Math.Floor(cell) == cell ? (int)cell : -1;
                }
                else if (!positions.TryGetValue(cell, out position))
                {
                    position = -1;
                }

                if (position < 0) throw new ArgumentException(UnknownCategory(column, row, cell, positions is null), nameof(data));
                if (position == cell) continue;
                cells[row] = position;
                changed = true;
            }

            if (!changed) continue;
            encoded ??= data.Clone();
            encoded.SetColumn(c, new Tensor<double>(cells, new[] { cells.Length }).Cast<T>().ToVector());
        }

        return encoded ?? data;
    }

    /// <summary>
    /// The generated rows as the caller's table holds them: category numbers replaced by the categories' values.
    /// </summary>
    public static Matrix<T> Decode(Matrix<T> generated, IReadOnlyList<ColumnMetadata> columns)
    {
        if (generated.Rows == 0) return generated;
        for (int c = 0; c < columns.Count && c < generated.Columns; c++)
        {
            var column = columns[c];
            if (!column.IsCategorical || column.NumCategories == 0) continue;
            double[]? values = CategoryValues(column);
            double[] cells = ColumnValues(generated, c);
            bool changed = false;
            for (int row = 0; row < cells.Length; row++)
            {
                int position = double.IsNaN(cells[row])
                    ? 0
                    : (int)Math.Max(0.0, Math.Min(column.NumCategories - 1, Math.Round(cells[row])));
                double value = values is null ? position : values[position];
                if (value == cells[row]) continue;
                cells[row] = value;
                changed = true;
            }

            if (changed) generated.SetColumn(c, new Tensor<double>(cells, new[] { cells.Length }).Cast<T>().ToVector());
        }

        return generated;
    }

    /// <summary>The number of the category a value stands for, or -1 when the column has no such category.</summary>
    public static int CategoryPosition(ColumnMetadata column, double value)
    {
        if (CategoryPositions(column) is { } positions)
            return positions.TryGetValue(NumOps.ToDouble(NumOps.FromDouble(value)), out int position) ? position : -1;
        return value >= 0 && value < column.NumCategories && Math.Floor(value) == value ? (int)value : -1;
    }

    /// <summary>Checks the conditions of a generation: which category of which categorical column each row must have.</summary>
    public static void CheckConditions(int numSamples, Vector<T>? conditionColumn, Vector<T>? conditionValue,
        IReadOnlyList<ColumnMetadata> columns, bool supported, string generator)
    {
        if (conditionColumn is null && conditionValue is null) return;
        if (!supported)
            throw new NotSupportedException(
                $"{generator} can't generate rows for a given category: its method has no conditions. Generate without them and "
                + "keep the rows you need, or use a conditional generator such as CTGANGenerator.");
        if (conditionColumn is null || conditionValue is null)
            throw new ArgumentException("Give conditionColumn and conditionValue together, or neither of them.",
                conditionColumn is null ? nameof(conditionColumn) : nameof(conditionValue));
        if (conditionColumn.Length != numSamples || conditionValue.Length != numSamples)
            throw new ArgumentException(
                $"conditionColumn and conditionValue need one entry for each of the {numSamples} rows; they have "
                + $"{conditionColumn.Length} and {conditionValue.Length}.", nameof(conditionColumn));

        var categorical = columns.Where(column => column.IsCategorical).ToList();
        double[] chosen = Tensor<T>.FromVector(conditionColumn).Cast<double>().ToArray();
        double[] categories = Tensor<T>.FromVector(conditionValue).Cast<double>().ToArray();
        for (int row = 0; row < numSamples; row++)
        {
            if (!(chosen[row] >= 0 && chosen[row] < categorical.Count && Math.Floor(chosen[row]) == chosen[row]))
                throw new ArgumentException(
                    $"conditionColumn[{row}] is {chosen[row].ToString(CultureInfo.InvariantCulture)}; it counts the table's "
                    + $"{categorical.Count} categorical columns from 0.", nameof(conditionColumn));
            var column = categorical[(int)chosen[row]];
            if (!(categories[row] >= 0 && categories[row] < column.NumCategories && Math.Floor(categories[row]) == categories[row]))
                throw new ArgumentException(
                    $"conditionValue[{row}] is {categories[row].ToString(CultureInfo.InvariantCulture)}; it counts the "
                    + $"{column.NumCategories} categories of column '{column.Name}' from 0.", nameof(conditionValue));
        }
    }

    /// <summary>
    /// Computes the minimum, maximum, mean and sample standard deviation (at least 1e-10; 1 for a single row) of a numeric
    /// column's observed cells, in double whatever T is, so neither Half nor float loses digits or overflows.
    /// </summary>
    public static void ComputeStatistics(Matrix<T> data, int column, ColumnMetadata meta)
    {
        double[] cells = ColumnValues(data, column);
        if (Array.Exists(cells, double.IsNaN)) cells = cells.Where(cell => !double.IsNaN(cell)).ToArray();
        if (cells.Length == 0)
            throw new ArgumentException($"Column '{meta.Name}' has no value in any row.", nameof(data));

        var engine = AiDotNetEngine.Current;
        var values = new Tensor<double>(cells, new[] { cells.Length });
        double min = engine.TensorMinValue(values);
        double max = engine.TensorMaxValue(values);
        // Squares of values near double's limits are taken in units of the largest value.
        double scale = Math.Max(Math.Abs(min), Math.Abs(max));
        if (scale < 1e140) scale = 1.0;
        else values = engine.TensorDivideScalar(values, scale);
        double mean = engine.TensorMean(values);
        var deviations = engine.TensorSubtractScalar(values, mean);
        double squares = engine.TensorSum(engine.TensorMultiply(deviations, deviations));

        meta.Min = min;
        meta.Max = max;
        meta.Mean = mean * scale;
        meta.Std = cells.Length > 1 ? Math.Max(1e-10, Math.Sqrt(squares / (cells.Length - 1)) * scale) : 1.0;
    }

    /// <summary>The values of the categories in T's precision, or null when a label isn't a number.</summary>
    private static double[]? CategoryValues(ColumnMetadata column)
    {
        var values = new double[column.NumCategories];
        for (int i = 0; i < values.Length; i++)
        {
            if (!double.TryParse(column.Categories[i], NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed)
                || double.IsNaN(parsed) || double.IsInfinity(parsed))
                return null;
            values[i] = NumOps.ToDouble(NumOps.FromDouble(parsed));
        }

        return values;
    }

    private static Dictionary<double, int>? CategoryPositions(ColumnMetadata column)
    {
        if (CategoryValues(column) is not { } values) return null;
        var positions = new Dictionary<double, int>(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            if (positions.TryGetValue(values[i], out int first))
                throw new ArgumentException(
                    $"Categories '{column.Categories[first]}' and '{column.Categories[i]}' of column '{column.Name}' are the "
                    + "same number.");
            positions[values[i]] = i;
        }

        return positions;
    }

    private static string UnknownCategory(ColumnMetadata column, int row, double cell, bool holdsPositions)
    {
        string shown = string.Join(", ", column.Categories.Take(10)) + (column.NumCategories > 10 ? ", ..." : "");
        return $"Row {row} of column '{column.Name}' holds {cell.ToString(CultureInfo.InvariantCulture)}, which is not one of its "
            + $"categories ({shown}). " + (holdsPositions
                ? $"The labels aren't numbers, so the cells must hold their positions, 0 to {column.NumCategories - 1}."
                : "The labels are numbers, so the cells must hold those numbers.");
    }

    private static double[] ColumnValues(Matrix<T> data, int column)
        => Tensor<T>.FromVector(data.GetColumn(column)).Cast<double>().ToArray();
}

/// <summary>A generator the model builder trains on a whole table.</summary>
internal interface IFitsTable<T>
{
    /// <summary>Fits the table, with the column types from the options or, without them, from the data.</summary>
    void FitTable(Matrix<T> table, CancellationToken cancellationToken);

    /// <summary>Whether <see cref="FitStream"/> works.</summary>
    bool ReadsStreams { get; }

    /// <summary>Fits a table that is read several times instead of being held in memory.</summary>
    void FitStream(StreamedTable<T> table, CancellationToken cancellationToken);
}
