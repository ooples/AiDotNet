using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// Shifts and scales every column of a table to mean 0 and deviation 1, and undoes it: scikit-learn's
/// <c>StandardScaler</c>, with one value per column.
/// </summary>
/// <remarks>
/// A categorical column is scaled by its category numbers. Undoing the scaling gives such a column the nearest number the
/// fitted data had, and a discrete column the nearest whole number in the fitted range.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class StandardTableScaler<T> : IModelSerializer
{
    private double[] _means = [];
    private double[] _deviations = [];
    // The values a column may take: every fitted one of a categorical column, the ends of the range of a discrete one.
    private double[][] _allowed = [];
    private ColumnDataType[] _types = [];

    /// <summary>The number of columns of the fitted table.</summary>
    internal int Width => _means.Length;

    /// <summary>Reads each column's mean, deviation and allowed values.</summary>
    internal void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (columns is null) throw new ArgumentNullException(nameof(columns));
        if (columns.Any(column => column is null)) throw new ArgumentException("A column's description is missing.", nameof(columns));
        if (data.Columns != columns.Count)
            throw new ArgumentException($"The table has {data.Columns} columns, but {columns.Count} are described.", nameof(columns));
        if (data.Rows == 0) throw new ArgumentException("The table has no rows.", nameof(data));
        _means = new double[columns.Count];
        _deviations = new double[columns.Count];
        _allowed = new double[columns.Count][];
        _types = columns.Select(column => column.DataType).ToArray();
        for (int c = 0; c < columns.Count; c++)
        {
            var values = Values(data.GetColumn(c));
            if (!values.All(IsFinite))
                throw new ArgumentException($"Column {c} has a missing or infinite value, which has no place on the scale.", nameof(data));
            double mean = values.Average();
            double deviation = Math.Sqrt(values.Average(value => (value - mean) * (value - mean)));
            _means[c] = mean;
            _deviations[c] = deviation > 0 ? deviation : 1.0;
            _allowed[c] = _types[c] switch
            {
                ColumnDataType.Categorical => values.Distinct().OrderBy(value => value).ToArray(),
                ColumnDataType.Discrete => [values.Min(), values.Max()],
                _ => [],
            };
        }
    }

    /// <summary>The table with every column scaled.</summary>
    internal Matrix<T> Transform(Matrix<T> data) => Map(data, (value, c) => (value - _means[c]) / _deviations[c]);

    /// <summary>The table in the fitted columns' units.</summary>
    internal Matrix<T> InverseTransform(Matrix<T> scaled) => Map(scaled, (value, c) => Allowed(value * _deviations[c] + _means[c], c));

    private double Allowed(double value, int column)
    {
        var allowed = _allowed[column];
        if (_types[column] == ColumnDataType.Discrete) return Math.Min(Math.Max(Math.Round(value), allowed[0]), allowed[1]);
        if (_types[column] != ColumnDataType.Categorical) return value;
        double nearest = allowed[0];
        foreach (double candidate in allowed)
            if (Math.Abs(candidate - value) < Math.Abs(nearest - value)) nearest = candidate;
        return nearest;
    }

    private Matrix<T> Map(Matrix<T> table, Func<double, int, double> map)
    {
        if (table.Columns != Width) throw new ArgumentException($"Expected {Width} columns, got {table.Columns}.", nameof(table));
        var result = new Matrix<T>(table.Rows, table.Columns);
        var values = ConversionsHelper.ToDoubles<T>(table.AsSpan());
        int next = 0;
        ConversionsHelper.FillFromSamples(result.AsWritableSpan(), () => map(values[next], next++ % Width));
        return result;
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    private static double[] Values(Vector<T> column) => ConversionsHelper.ToDoubles<T>(column.ToArray());

    /// <inheritdoc/>
    public byte[] Serialize()
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(Width);
            for (int c = 0; c < Width; c++)
            {
                writer.Write((int)_types[c]);
                writer.Write(_means[c]);
                writer.Write(_deviations[c]);
                writer.Write(_allowed[c].Length);
                foreach (double value in _allowed[c]) writer.Write(value);
            }
        }

        return stream.ToArray();
    }

    /// <inheritdoc/>
    public void Deserialize(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        using var reader = new BinaryReader(new MemoryStream(data, writable: false));
        int width = Count(sizeof(int) + 2 * sizeof(double) + sizeof(int));
        var types = new ColumnDataType[width];
        var means = new double[width];
        var deviations = new double[width];
        var allowed = new double[width][];
        for (int c = 0; c < width; c++)
        {
            types[c] = (ColumnDataType)reader.ReadInt32();
            means[c] = reader.ReadDouble();
            deviations[c] = reader.ReadDouble();
            allowed[c] = new double[Count(sizeof(double))];
            for (int i = 0; i < allowed[c].Length; i++) allowed[c][i] = reader.ReadDouble();
            bool allows = types[c] switch
            {
                ColumnDataType.Categorical => allowed[c].Length > 0,
                ColumnDataType.Discrete => allowed[c].Length == 2 && allowed[c][0] <= allowed[c][1],
                ColumnDataType.Continuous => true,
                _ => false,
            };
            if (!allows || !IsFinite(means[c]) || !IsFinite(deviations[c]) || deviations[c] <= 0 || !allowed[c].All(IsFinite))
                throw new InvalidDataException($"The saved scale of column {c} is damaged.");
        }

        (_types, _means, _deviations, _allowed) = (types, means, deviations, allowed);

        // A number of entries, each of at least this many bytes, that the rest of the data can hold.
        int Count(int entryBytes)
        {
            int count = reader.ReadInt32();
            if (count < 0 || count > (reader.BaseStream.Length - reader.BaseStream.Position) / entryBytes)
                throw new InvalidDataException("The saved table scale is damaged.");
            return count;
        }
    }

    /// <inheritdoc/>
    public void SaveModel(string filePath) => File.WriteAllBytes(filePath, Serialize());

    /// <inheritdoc/>
    public void LoadModel(string filePath) => Deserialize(File.ReadAllBytes(filePath));
}
