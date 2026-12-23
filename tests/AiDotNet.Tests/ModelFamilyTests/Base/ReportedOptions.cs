using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Checks that a model reports the options object it uses.
/// </summary>
/// <remarks>
/// <para>
/// A model that keeps its options in a field of its own while its base class holds another object gives callers of
/// <c>GetOptions()</c> settings that nothing reads: a hyperparameter search tunes them without any effect, and a
/// clone built from them loses the caller's settings.
/// </para>
/// </remarks>
internal static class ReportedOptions
{
    private const BindingFlags OwnFields =
        BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly;

    /// <summary>Fails when <paramref name="model"/> reports other options than the ones it keeps.</summary>
    internal static void AssertOwn(object model)
    {
        var problem = FindProblem(model);
        Assert.True(problem is null, problem);
    }

    /// <summary>Returns what is wrong with the options <paramref name="model"/> reports, or null.</summary>
    internal static string? FindProblem(object model)
    {
        var configurable = ConfigurableInterface(model.GetType());
        if (configurable is null)
        {
            return null;
        }

        var getOptions = configurable.GetMethod("GetOptions")
            ?? throw new InvalidOperationException("IConfigurableModel declares no GetOptions.");
        var reported = getOptions.Invoke(model, null);
        if (reported is null)
        {
            return $"{model.GetType().Name}.GetOptions() returned null.";
        }

        // The most derived class that keeps options decides: its field is the one the model's own code reads.
        for (var type = model.GetType(); type is not null; type = type.BaseType)
        {
            var kept = new List<KeyValuePair<string, object>>();
            foreach (var field in OptionFields(type))
            {
                if (field.GetValue(model) is ModelOptions value && !IsOptimizerOptions(value.GetType()))
                {
                    kept.Add(new KeyValuePair<string, object>(field.Name, value));
                }
            }

            if (kept.Count == 0)
            {
                continue;
            }

            return kept.Any(field => ReferenceEquals(field.Value, reported))
                ? null
                : $"{model.GetType().Name}.GetOptions() returned a {reported.GetType().Name} that is not the object in "
                  + string.Join(", ", kept.Select(field => $"{type.Name}.{field.Key}")) + ".";
        }

        return null;
    }

    /// <summary>The options fields <paramref name="type"/> itself declares, such as <c>_options</c>.</summary>
    internal static IEnumerable<FieldInfo> OptionFields(Type type) =>
        type.GetFields(OwnFields).Where(field => field.Name.EndsWith("ptions", StringComparison.Ordinal));

    /// <summary>The closed or open <c>IConfigurableModel</c> interface of <paramref name="type"/>, or null.</summary>
    internal static Type? ConfigurableInterface(Type type) =>
        type.GetInterfaces().FirstOrDefault(contract => contract.IsGenericType
            && contract.GetGenericTypeDefinition().FullName == "AiDotNet.Interfaces.IConfigurableModel`1");

    internal static bool IsOptimizerOptions(Type type)
    {
        for (var current = type; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(OptimizationAlgorithmOptions<,,>))
            {
                return true;
            }
        }

        return false;
    }
}
