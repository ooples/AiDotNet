using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

/// <summary>
/// The time-series reference gate (#2809): every concrete <see cref="TimeSeriesModelBase{T}"/> model has a model-family
/// test class that either names a reference fixture case (checked by Reference_MatchesAStandardEstimator_OnARealSeries),
/// names an external reference test class, or carries a written exemption pointing at an exact-answer test class.
/// A new model with none of these fails here.
/// </summary>
public class TimeSeriesReferenceCoverageTests
{
    private static Type Definition(Type type) => type.IsGenericType ? type.GetGenericTypeDefinition() : type;

    private static bool DerivesFrom(Type type, Type openGeneric)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == openGeneric) return true;
        }

        return false;
    }

    private static IEnumerable<Type> LoadableTypes(Assembly assembly)
    {
        try
        {
            return assembly.GetTypes();
        }
        catch (ReflectionTypeLoadException exception)
        {
            return exception.Types.Where(t => t is not null)!;
        }
    }

    // ForecasterTimeSeriesView is left out: it hands a table to a neural forecaster and estimates nothing itself. Its
    // scaling, windows and saved files are checked in ForecasterTimeSeriesViewTests.
    private static List<Type> Models() => LoadableTypes(typeof(TimeSeriesModelBase<>).Assembly)
        .Where(t => t.IsClass && !t.IsAbstract && DerivesFrom(t, typeof(TimeSeriesModelBase<>)))
        .Select(Definition)
        .Where(t => t != typeof(AiDotNet.Finance.Base.ForecasterTimeSeriesView<>))
        .Distinct()
        .OrderBy(t => t.FullName, StringComparer.Ordinal)
        .ToList();

    /// <summary>What a family test class declares, read whatever its numeric type (generated classes may use float).</summary>
    private sealed record Declaration(string TestClass, string? Reference, ExternalReference? External, ReferenceExemption? Exemption)
    {
        public bool Declares => Reference is not null || External is not null || Exemption is not null;
    }

    private static Type? FamilyBase(Type type)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(TimeSeriesModelTestBase<>)) return current;
        }

        return null;
    }

    // Each family test class, keyed by the model type its CreateModel builds.
    private static Dictionary<Type, Declaration> TestClassesByModel()
    {
        var byModel = new Dictionary<Type, Declaration>();
        foreach (var type in LoadableTypes(typeof(TimeSeriesReferenceCoverageTests).Assembly)
                     .Where(t => t.IsClass && !t.IsAbstract && t.GetConstructor(Type.EmptyTypes) is not null))
        {
            var family = FamilyBase(type);
            if (family is null) continue;
            object instance = Activator.CreateInstance(type)!;
            object? model = family.GetMethod("CreateModel", BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(instance, null);
            if (model is null) continue;
            try
            {
                var declaration = new Declaration(
                    type.Name,
                    (string?)family.GetProperty("Reference")!.GetValue(instance),
                    (ExternalReference?)family.GetProperty("ExternalReferenceCheck")!.GetValue(instance),
                    (ReferenceExemption?)family.GetProperty("ReferenceExemption")!.GetValue(instance));
                var key = Definition(model.GetType());
                if (!byModel.TryGetValue(key, out var existing) || !existing.Declares) byModel[key] = declaration;
            }
            finally
            {
                (model as IDisposable)?.Dispose();
                (instance as IDisposable)?.Dispose();
            }
        }

        return byModel;
    }

    private static bool HasTests(Type type) => type.GetMethods(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public)
        .Any(m => m.GetCustomAttributes<FactAttribute>(inherit: true).Any());

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task Every_time_series_model_is_checked_against_a_reference_or_exempt_with_an_exact_answer_test()
    {
        await System.Threading.Tasks.Task.Yield();
        var tests = TestClassesByModel();
        var failures = new List<string>();
        var usedCases = new HashSet<string>(StringComparer.Ordinal);
        foreach (var model in Models())
        {
            string name = model.Name;
            if (!tests.TryGetValue(model, out var test))
            {
                failures.Add($"{name}: no TimeSeriesModelTestBase class builds it.");
                continue;
            }

            if (test.Reference is { } reference)
            {
                usedCases.Add(reference);
                if (!TimeSeriesReferenceFixture.Has(reference))
                    failures.Add($"{name}: {test.TestClass} names fixture case '{reference}', which timeseries_reference.json does not hold (regenerate with scripts/reference-fixtures/timeseries.py --write).");
            }
            else if (test.External is { } external)
            {
                if (string.IsNullOrWhiteSpace(external.Implementation) || !HasTests(external.ReferenceTests))
                    failures.Add($"{name}: external reference '{external.ReferenceTests.Name}' names no implementation or has no tests.");
            }
            else if (test.Exemption is { } exemption)
            {
                if (exemption.Reason.Length < 40)
                    failures.Add($"{name}: the exemption must say why no reference library implements it and what was checked instead.");
                if (!HasTests(exemption.ExactAnswerTests))
                    failures.Add($"{name}: exemption points at {exemption.ExactAnswerTests.Name}, which has no tests.");
            }
            else
            {
                failures.Add($"{name}: {test.TestClass} names no Reference, ExternalReferenceCheck or ReferenceExemption.");
            }
        }

        // Every stored case is checked by some model: a case no test reads is a reference nobody compares with.
        foreach (var property in TimeSeriesReferenceFixture.Cases.EnumerateObject())
        {
            if (!usedCases.Contains(property.Name))
                failures.Add($"fixture case '{property.Name}' is checked by no test class.");
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }
}
