using System.Collections;
using System.Globalization;
using System.Reflection;

namespace AiDotNet.Tests;

/// <summary>Writes every public setting of an options object as text, nested options and arrays included.</summary>
internal static class OptionsText
{
    internal static string Of(object options)
    {
        var lines = new List<string>();
        Write(options, options.GetType().Name, lines, new List<object>());
        return string.Join("\n", lines);
    }

    private static void Write(object? value, string path, List<string> lines, List<object> parents)
    {
        switch (value)
        {
            case null:
                lines.Add($"{path} = null");
                return;
            case string text:
                lines.Add($"{path} = {text}");
                return;
            case IFormattable number:
                lines.Add($"{path} = {number.ToString(null, CultureInfo.InvariantCulture)}");
                return;
            case IEnumerable items:
                int index = 0;
                foreach (object? item in items) Write(item, $"{path}[{index++}]", lines, parents);
                lines.Add($"{path} has {index} items");
                return;
        }

        var type = value.GetType();
        if (type.Name.IndexOf("Options", StringComparison.Ordinal) < 0 || parents.Any(parent => ReferenceEquals(parent, value)))
        {
            lines.Add($"{path} = {value}");
            return;
        }

        parents.Add(value);
        foreach (var property in type.GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .Where(p => p.CanRead && p.GetIndexParameters().Length == 0).OrderBy(p => p.Name, StringComparer.Ordinal))
            Write(property.GetValue(value), $"{path}.{property.Name}", lines, parents);
        parents.RemoveAt(parents.Count - 1);
    }
}
