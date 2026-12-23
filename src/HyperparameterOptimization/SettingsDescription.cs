using System.Collections;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;

namespace AiDotNet.HyperparameterOptimization;

/// <summary>
/// Writes settings and data down as names and short values, so that two builds can be compared without keeping either.
/// </summary>
/// <remarks>Numbers, booleans and enums are readable; text and data appear only as a hash.</remarks>
internal sealed class SettingsDescription<T>
{
    private const int DeepestLevel = 6;

    public SortedDictionary<string, string> Values { get; } = new(StringComparer.Ordinal);

    public void Add(string name, object? value) => Add(name, value, new List<object>());

    private void Add(string name, object? value, List<object> containing)
    {
        switch (value)
        {
            case null:
                Values[name] = "none";
                return;
            case string text:
                Values[name] = HashOf(Encoding.UTF8.GetBytes(text));
                return;
            case Type type:
                Values[name] = type.ToString();
                return;
            case Delegate:
                Values[name] = "a function";
                return;
            case Random or DateTime or DateTimeOffset:
                return;
            case Tensor<T> tensor:
                Values[name] = HashOf(tensor.Contiguous().AsSpan(), tensor.Shape.ToArray());
                return;
            case Matrix<T> matrix:
                Values[name] = HashOf(matrix.AsSpan(), new[] { matrix.Rows, matrix.Columns });
                return;
            case Vector<T> vector:
                Values[name] = HashOf(vector.ToArray(), new[] { vector.Length });
                return;
        }

        var kind = value.GetType();
        if (IsSimple(kind))
        {
            Values[name] = Text(value);
            return;
        }

        // An object that refers back to one of its owners, or lies too deep to be a setting.
        if (containing.Count >= DeepestLevel || containing.Any(owner => ReferenceEquals(owner, value)))
        {
            Values[name] = kind.ToString();
            return;
        }

        var owners = new List<object>(containing) { value };
        if (value is IDictionary dictionary)
        {
            Values[name] = $"{dictionary.Count} entries";
            foreach (DictionaryEntry entry in dictionary) Add($"{name}[{entry.Key}]", entry.Value, owners);
            return;
        }

        if (kind.GetInterfaces().Any(type => type.IsGenericType && type.GetGenericTypeDefinition() == typeof(ISet<>)))
        {
            // Its order changes from run to run.
            var members = ((IEnumerable)value).Cast<object?>()
                .Select(member => member is null ? "none" : member is string || IsSimple(member.GetType()) ? Text(member) : member.GetType().ToString())
                .OrderBy(member => member, StringComparer.Ordinal);
            Values[name] = HashOf(Encoding.UTF8.GetBytes(string.Join("\n", members)));
            return;
        }

        if (value is IEnumerable items)
        {
            int count = 0;
            foreach (object? item in items) Add($"{name}[{count++}]", item, owners);
            Values[name] = $"{count} items";
            return;
        }

        Values[name] = kind.ToString();
        foreach (var property in kind.GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .Where(property => property.CanRead && property.GetIndexParameters().Length == 0)
            .GroupBy(property => property.Name).Select(sameName => sameName.First()))
        {
            object? setting;
            try
            {
                setting = property.GetValue(value);
            }
            catch (TargetInvocationException)
            {
                // Not readable in this state, in either build.
                continue;
            }

            Add($"{name}.{property.Name}", setting, owners);
        }

        // What a constructor was given and kept to itself.
        for (var type = kind; type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var field in type.GetFields(BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly)
                .Where(field => field.IsInitOnly && field.Name[0] != '<' && IsSimple(field.FieldType)))
            {
                object? setting = field.GetValue(value);
                Values[$"{name}.{field.Name}"] = setting is null ? "none" : Text(setting);
            }
        }
    }

    private static bool IsSimple(Type type)
    {
        type = Nullable.GetUnderlyingType(type) ?? type;
        return type.IsPrimitive || type.IsEnum || type == typeof(decimal) || type == typeof(TimeSpan);
    }

    /// <summary>A simple value as text that gives the same number back.</summary>
    public static string Text(object value) => value switch
    {
        double number => number.ToString("R", CultureInfo.InvariantCulture),
        float number => number.ToString("R", CultureInfo.InvariantCulture),
        IFormattable formattable => formattable.ToString(null, CultureInfo.InvariantCulture),
        _ => value.ToString() ?? string.Empty,
    };

    private static string HashOf(ReadOnlySpan<T> values, int[] shape)
    {
        using var hash = SHA256.Create();
        var numbers = new double[1024];
        var buffer = new byte[8 * numbers.Length];
        for (int start = 0; start < values.Length; start += numbers.Length)
        {
            int count = Math.Min(numbers.Length, values.Length - start);
            ConversionsHelper.ToDoubles<T>(values.Slice(start, count), numbers);
            for (int i = 0; i < count; i++)
            {
                long bits = BitConverter.DoubleToInt64Bits(numbers[i]);
                for (int part = 0; part < 8; part++) buffer[(8 * i) + part] = (byte)(bits >> (8 * part));
            }

            hash.TransformBlock(buffer, 0, 8 * count, null, 0);
        }

        hash.TransformFinalBlock(buffer, 0, 0);
        return $"[{string.Join(",", shape)}] {Hex(hash.Hash ?? Array.Empty<byte>())}";
    }

    internal static string HashOf(byte[] bytes)
    {
        using var hash = SHA256.Create();
        return Hex(hash.ComputeHash(bytes));
    }

    private static string Hex(byte[] bytes)
        => string.Concat(bytes.Select(part => part.ToString("x2", CultureInfo.InvariantCulture)));
}
