using System.Reflection;
using System.Runtime.CompilerServices;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Coverage gate for the regression reference oracle (issue #2809): every concrete regression model type in the
/// AiDotNet assembly must be checked against an independent reference implementation.
/// </summary>
public class RegressionReferenceCoverageTests
{
    /// <summary>
    /// Regression model types with no reference fixture. An exemption is allowed only when no reference library
    /// implements an equivalent algorithm; the reason must name what was checked, and the model must still have an
    /// exact-answer test (closed form or hand-computed), named here as "TestClass.Method".
    /// </summary>
    private static readonly Dictionary<string, (string Reason, string ExactAnswerTest)> Exemptions = new(StringComparer.Ordinal)
    {
        ["ExplainableBoostingMachineRegression"] = (
            "InterpretML (the EBM reference) grows shallow trees per feature; AiDotNet's EBM boosts per-bin shape "
            + "functions cyclically, which no installed library (scikit-learn, statsmodels, SciPy) implements.",
            "ExplainableBoostingMachineRegressionTests.CyclicBinBoosting_MatchesClosedForm"),
        ["GeneticAlgorithmRegression"] = (
            "A stochastic genetic search (tournament selection, crossover, mutation over coefficient vectors); no installed "
            + "library (scikit-learn, statsmodels, SciPy) implements it, and SciPy's differential_evolution uses different "
            + "operators, so neither its point fit nor its seed spread corresponds.",
            "GeneticAlgorithmRegressionTests.NoiseFreeLinearTarget_ConvergesToClosedForm"),
        ["SymbolicRegression"] = (
            "Genetic programming with linear scaling (Koza 1992; Keijzer 2003): no installed library (scikit-learn, "
            + "statsmodels, SciPy) evolves expression trees, and gplearn, the usual reference, is not available and does "
            + "not apply linear scaling.",
            "SymbolicRegressionTests.NoiseFreeProductTarget_RecoversTheExpressionExactly"),
    };

    /// <summary>
    /// Regression models that live outside the regression namespaces and do not derive a regression base class.
    /// </summary>
    private static readonly string[] RegressionModelsElsewhere =
    {
        "AiDotNet.TransferLearning.Algorithms.MappedRandomForestModel`1",
    };

    private static readonly string[] RegressionBaseTypes =
    {
        "AiDotNet.Regression.RegressionBase`1",
        "AiDotNet.Regression.NonLinearRegressionBase`1",
        "AiDotNet.Regression.DecisionTreeRegressionBase`1",
        "AiDotNet.Regression.AsyncDecisionTreeRegressionBase`1",
    };

    [Fact]
    public void EveryRegressionModelHasAReferenceFixtureDeclaredByItsTestClass()
    {
        var models = RegressionModelTypes();
        Assert.True(models.Count >= 50, $"Expected the regression model universe, found {models.Count} types.");
        var declared = DeclaredReferences();
        var fixtures = RegressionReferenceFixtures.References.Values.ToList();
        var problems = new List<string>();

        foreach (var model in models)
        {
            string name = SimpleName(model);
            if (Exemptions.TryGetValue(name, out var exemption))
            {
                if (string.IsNullOrWhiteSpace(exemption.Reason))
                {
                    problems.Add($"{name}: exemption has no reason.");
                }

                if (!TestMethodExists(exemption.ExactAnswerTest))
                {
                    problems.Add($"{name}: exemption names exact-answer test '{exemption.ExactAnswerTest}', which does not exist.");
                }

                continue;
            }

            var own = fixtures.Where(f => f.Model == name).ToList();
            if (own.Count == 0)
            {
                problems.Add($"{name} ({model.FullName}): no reference fixture in regression-references.json.");
                continue;
            }

            foreach (var fixture in own.Where(f => !declared.Contains(f.Reference)))
            {
                problems.Add($"{name}: fixture \"{fixture.Reference}\" is not declared as the Reference of any test class.");
            }
        }

        var modelNames = new HashSet<string>(models.Select(SimpleName), StringComparer.Ordinal);
        foreach (var stale in fixtures.Where(f => !modelNames.Contains(f.Model)))
        {
            problems.Add($"Fixture \"{stale.Reference}\" names {stale.Model}, which is not a regression model type.");
        }

        foreach (var name in Exemptions.Keys.Where(n => !modelNames.Contains(n)))
        {
            problems.Add($"Exemption for {name}, which is not a regression model type.");
        }

        Assert.True(problems.Count == 0, string.Join(Environment.NewLine, problems));
    }

    internal static List<Type> RegressionModelTypes()
    {
        var assembly = typeof(RegressionBase<>).Assembly;
        Type[] types;
        try
        {
            types = assembly.GetTypes();
        }
        catch (ReflectionTypeLoadException e)
        {
            types = e.Types.Where(t => t is not null).ToArray()!;
        }

        return types
            .Where(t => t.IsClass && t.IsPublic && !t.IsAbstract && !t.Name.Contains("<"))
            .Where(t => DerivesFromRegressionBase(t)
                || (IsInRegressionNamespace(t) && ImplementsRegressionModelInterface(t))
                || RegressionModelsElsewhere.Contains(t.FullName))
            .OrderBy(t => t.FullName, StringComparer.Ordinal)
            .ToList();
    }

    private static bool IsInRegressionNamespace(Type t)
        => t.Namespace is { } ns && (ns == "AiDotNet.Regression" || ns.StartsWith("AiDotNet.Regression.", StringComparison.Ordinal));

    private static bool DerivesFromRegressionBase(Type t)
    {
        for (var b = t.BaseType; b is not null; b = b.BaseType)
        {
            var definition = b.IsGenericType ? b.GetGenericTypeDefinition() : b;
            if (RegressionBaseTypes.Contains(definition.FullName))
            {
                return true;
            }
        }

        return false;
    }

    private static bool ImplementsRegressionModelInterface(Type t)
        => t.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IFullModel<,,>)
            && i.GetGenericArguments()[1].Name.StartsWith("Matrix", StringComparison.Ordinal));

    private static string SimpleName(Type t)
    {
        int tick = t.Name.IndexOf('`');
        return tick < 0 ? t.Name : t.Name.Substring(0, tick);
    }

    /// <summary>The Reference string of every test class in this assembly that declares one.</summary>
    private static HashSet<string> DeclaredReferences()
    {
        var references = new HashSet<string>(StringComparer.Ordinal);
        foreach (var type in typeof(RegressionReferenceCoverageTests).Assembly.GetTypes()
                     .Where(t => t.IsClass && !t.IsAbstract && !t.ContainsGenericParameters))
        {
            var property = type.GetProperty("Reference", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (property is null || property.PropertyType != typeof(string))
            {
                continue;
            }

#if NETFRAMEWORK
            object instance = System.Runtime.Serialization.FormatterServices.GetUninitializedObject(type);
#else
            object instance = RuntimeHelpers.GetUninitializedObject(type);
#endif
            if (property.GetValue(instance) is string reference)
            {
                references.Add(reference);
            }

            var additional = type.GetProperty("AdditionalReferences", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (additional?.GetValue(instance) is IEnumerable<string> more)
            {
                references.UnionWith(more);
            }
        }

        return references;
    }

    private static bool TestMethodExists(string qualifiedName)
    {
        int dot = qualifiedName.LastIndexOf('.');
        if (dot <= 0)
        {
            return false;
        }

        string typeName = qualifiedName.Substring(0, dot);
        string methodName = qualifiedName.Substring(dot + 1);
        return typeof(RegressionReferenceCoverageTests).Assembly.GetTypes()
            .Where(t => t.Name == typeName || t.FullName == typeName)
            .Select(t => t.GetMethod(methodName, BindingFlags.Instance | BindingFlags.Public))
            .Any(m => m is not null && m.GetCustomAttributes().Any(a => a is FactAttribute));
    }
}
