using System.Reflection;
using AiDotNet.Clustering.Options;
using AiDotNet.Models;

namespace AiDotNet.Clustering.Base;

/// <summary>
/// Says after loading which options a file does not contain. Numbers, switches and choices are in the entry <see cref="Options"/>
/// that the model base declares, except in files from versions before it. Options that hold data, such as starting centers, are never
/// saved, because they can contain training rows; the file has the names of those that were set. The distance metric has its own entry.
/// </summary>
internal static class UnsavedOptions
{
    /// <summary>The name of the entry with the numbers, switches and choices.</summary>
    internal const string Options = "ClusteringBase.Options";

    /// <summary>The name of the entry with the names of the options that a file leaves out.</summary>
    internal const string Names = "ClusteringBase.UnsavedOptions";

    /// <summary>Declares the names, and what happens if a file does not contain <see cref="Options"/>.</summary>
    /// <param name="state">The registry to declare into, which already has <see cref="Options"/>.</param>
    /// <param name="options">The options of the instance.</param>
    /// <param name="given">Whether the caller created the instance with options, also if those are the defaults.</param>
    /// <param name="needed">The options without which the model cannot be used after loading, or null if there are none.</param>
    /// <param name="known">Told whether the options are those of the fit: false after loading a file without them.</param>
    /// <param name="warn">Told what the caller has to know about the options after loading.</param>
    public static void Declare<T>(
        ModelStateRegistry<T> state, Func<object> options, Func<bool> given, Func<string?> needed, Action<bool> known, Action<string> warn)
    {
        state.DeclareString(Names, () => string.Join(",", Set(options())), names =>
        {
            known(true);
            foreach (string name in Missing(names, options()))
            {
                warn($"The model was trained with the option {name}, which files do not contain because it can hold training data. Set it " +
                    "again before you continue the training.");
            }
        });
        state.ResetWhenAbsent(Options, () =>
        {
            known(false);
            if (given() || DifferFromDefaults(options())) return;
            if (needed() is { } names)
            {
                throw new InvalidOperationException(
                    $"This file is from a version that did not save the options, and the model needs {names} as they were when it was " +
                    "trained. Create the model with those options before you load the file, or train it again and save it.");
            }

            warn("This file is from a version that did not save the options. The model predicts as it did, but it has the default options " +
                "now. If it was trained with others, create the model with those before you load the file and continue the training.");
        });
    }

    /// <summary>The names of the options that are set and that a file does not contain.</summary>
    internal static IEnumerable<string> Set(object options)
        => DataOptions(options).Where(property => !IsUnset(property.GetValue(options))).Select(property => property.Name);

    /// <summary>Those of <paramref name="names"/> that <paramref name="options"/> do not have.</summary>
    internal static IEnumerable<string> Missing(string? names, object options)
        => (names ?? string.Empty).Split(',').Where(name => name.Length > 0).Except(Set(options));

    private static bool DifferFromDefaults(object options)
    {
        var defaults = Activator.CreateInstance(options.GetType());
        return Properties(options).Any(property => IsSaved(property.PropertyType) && !Equals(property.GetValue(options), property.GetValue(defaults)));
    }

    private static bool IsUnset(object? value) => value is null or System.Collections.ICollection { Count: 0 };

    private static IEnumerable<PropertyInfo> DataOptions(object options)
        => Properties(options).Where(property => !IsSaved(property.PropertyType) && property.Name != nameof(ClusteringOptions<double>.DistanceMetric));

    private static IEnumerable<PropertyInfo> Properties(object options)
        => options.GetType().GetProperties(BindingFlags.Public | BindingFlags.Instance).Where(property =>
            property.GetIndexParameters().Length == 0 && property.GetGetMethod() is not null && property.GetSetMethod() is not null);

    private static bool IsSaved(Type type)
    {
        type = Nullable.GetUnderlyingType(type) ?? type;
        return type.IsEnum || type.IsPrimitive || type == typeof(string);
    }
}
