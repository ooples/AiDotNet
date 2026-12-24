using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// Writes the constructor settings of a detector into its saved state and puts them back on load, so that a detector loaded into
/// an instance with other settings scores as it did when it was saved.
/// </summary>
/// <remarks>
/// The settings are the readonly fields of the detector and its base classes that hold a number, a flag, an enum value or an
/// array of numbers. Every detector gets this from its base class, and a new setting needs no code of its own.
/// </remarks>
internal static class DetectorSettings
{
    /// <summary>One "Class.field=value" line per setting.</summary>
    internal static string Write(object detector)
    {
        var text = new StringBuilder();
        foreach (var field in Fields(detector.GetType()))
        {
            text.Append(NameOf(field)).Append('=').Append(Format(field.GetValue(detector))).Append('\n');
        }

        return text.ToString();
    }

    /// <summary>
    /// Puts saved settings back. A setting the text does not have keeps the value the detector was created with, and one the
    /// detector no longer has is ignored.
    /// </summary>
    /// <exception cref="InvalidDataException">A value cannot be read; the detector is then unchanged.</exception>
    internal static void Read(object detector, string text)
    {
        var saved = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string line in text.Split('\n'))
        {
            int split = line.IndexOf('=');
            if (split > 0) saved[line.Substring(0, split)] = line.Substring(split + 1);
        }

        var values = new List<(FieldInfo Field, object? Value)>();
        foreach (var field in Fields(detector.GetType()))
        {
            if (saved.TryGetValue(NameOf(field), out string? value)) values.Add((field, Parse(value, field)));
        }

        foreach (var (field, value) in values) field.SetValue(detector, value);
    }

    /// <summary>The settings of a detector type, from the base class down.</summary>
    internal static IReadOnlyList<FieldInfo> Fields(Type detector)
    {
        var fields = new List<FieldInfo>();
        for (Type? type = detector; type is not null; type = type.BaseType)
        {
            fields.InsertRange(0, type
                .GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly)
                .Where(field => field.IsInitOnly && IsSetting(field.FieldType))
                .OrderBy(field => field.Name, StringComparer.Ordinal));
            if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(AnomalyDetectorBase<>)) break;
        }

        return fields;
    }

    private static bool IsSetting(Type type)
    {
        type = Nullable.GetUnderlyingType(type) ?? type;
        return type.IsEnum || type == typeof(int) || type == typeof(long) || type == typeof(double) || type == typeof(bool)
            || type == typeof(int[]) || type == typeof(double[]);
    }

    private static string NameOf(FieldInfo field) => (field.DeclaringType?.Name ?? string.Empty).Split('`')[0] + "." + field.Name;

    private static string Format(object? value) => value switch
    {
        null => "null",
        bool flag => flag ? "1" : "0",
        // The bits, because text rounds doubles on .NET Framework
        double number => BitConverter.DoubleToInt64Bits(number).ToString("x16", CultureInfo.InvariantCulture),
        int[] numbers => "[" + string.Join(",", numbers.Select(number => Format(number))),
        double[] numbers => "[" + string.Join(",", numbers.Select(number => Format(number))),
        _ => Convert.ToInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture),
    };

    private static object? Parse(string text, FieldInfo field)
    {
        Type? underlying = Nullable.GetUnderlyingType(field.FieldType);
        Type type = underlying ?? field.FieldType;
        try
        {
            if (text == "null")
            {
                return underlying is not null || type.IsArray ? null : throw new FormatException("no value");
            }

            if (type.IsArray)
            {
                string[] items = text.Length > 1 ? text.Substring(1).Split(',') : Array.Empty<string>();
                return type == typeof(int[])
                    ? items.Select(item => checked((int)Whole(item))).ToArray()
                    : (object)items.Select(Number).ToArray();
            }

            if (type.IsEnum) return Enum.ToObject(type, Whole(text));
            if (type == typeof(double)) return Number(text);
            if (type == typeof(bool)) return Whole(text) != 0;
            return type == typeof(int) ? checked((int)Whole(text)) : (object)Whole(text);
        }
        catch (Exception error) when (error is FormatException or OverflowException)
        {
            throw new InvalidDataException($"The saved setting '{NameOf(field)}' has the unreadable value '{text}'.", error);
        }
    }

    private static long Whole(string text) => long.Parse(text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);

    private static double Number(string text)
        => BitConverter.Int64BitsToDouble(long.Parse(text, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture));
}
