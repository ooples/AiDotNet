using System.Collections;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Coverage gate for the regression reference oracle (issue #2809).
/// </summary>
/// <remarks>
/// <para>
/// Every concrete regression model in the AiDotNet assembly must be checked against a known-correct answer: a test
/// class declares a <c>Reference</c> whose entry in <c>ReferenceData/regression-references.json</c> was generated for
/// that model type, or the type carries a written exemption here that names the test checking it against an exact
/// answer instead. The exemption list should only ever shrink.
/// </para>
/// <para>
/// A test class may also switch off a generic invariant (an <c>...Applicable =&gt; false</c> override, or a
/// <see cref="TargetEquivariance.NotEquivariant"/> expectation). Opting out moves the model away from those checks,
/// so it is allowed only when the model is reference-checked: the gate fails for an opt-out on a model with neither a
/// reference nor an exact-answer exemption.
/// </para>
/// </remarks>
public class RegressionReferenceCoverageTests
{
    /// <summary>
    /// Regression models with no reference-library fixture. Each entry says why no library computes the same answer
    /// and names the test (<c>Class.Method</c>) that checks the type against an exact answer instead.
    /// </summary>
    private static readonly IReadOnlyDictionary<string, (string Reason, string ExactAnswerTest)> Exemptions =
        new Dictionary<string, (string, string)>(StringComparer.Ordinal)
        {
            ["ExplainableBoostingMachineRegression"] = (
                "InterpretML is not available to the fixture generator, and its bagged boosting (outer bags, greedy "
                + "rounds) is not reproduced step for step; the closed form of K cyclic shallow-tree rounds on one binned "
                + "feature is checked.",
                "ExplainableBoostingMachineRegressionTests.CyclicShallowTreeBoosting_MatchesClosedForm"),
            ["GeneticAlgorithmRegression"] = (
                "No scikit-learn, statsmodels or SciPy estimator runs a genetic algorithm over linear coefficients; on a "
                + "noise-free linear target the elitist GA must converge to the closed-form least-squares fit.",
                "GeneticAlgorithmRegressionTests.NoiseFreeLinearTarget_ConvergesToClosedForm"),
            ["SymbolicRegression"] = (
                "Genetic programming has no library equivalent with the same search; a target that is an expression "
                + "of the function set must be recovered exactly, with the least-squares scaling a = 2, b = 1.",
                "SymbolicRegressionTests.NoiseFreeProductTarget_RecoversTheExpressionExactly"),
            ["TimeSeriesRegression"] = (
                "A regression with ARIMA errors; its coefficients are checked against statsmodels "
                + "SARIMAX(y, exog=X, order=(1, 0, 1), trend='c') maximum likelihood on a portable LCG series.",
                "TimeSeriesRegressionTests.ArimaErrors_RegressionCoefficientsMatchStatsmodelsSarimaxExog"),
        };

    private static readonly Type[] RegressionBases =
    {
        typeof(RegressionBase<>),
        typeof(NonLinearRegressionBase<>),
        typeof(DecisionTreeRegressionBase<>),
        typeof(AsyncDecisionTreeRegressionBase<>),
    };

    [Fact(Timeout = 300000)]
    public async Task EveryRegressionModel_HasAReferenceFixtureOrAnExactAnswerExemption()
    {
        await Task.Yield();
        var models = RegressionModelTypes();
        Assert.NotEmpty(models);

        var declarations = Declarations();
        var fixtures = RegressionReferenceFixtures.References;
        var problems = new List<string>();

        // Every declared reference exists, and every fixture entry is checked by some test class.
        var declared = new HashSet<string>(StringComparer.Ordinal);
        foreach (var declaration in declarations)
        {
            foreach (var reference in declaration.References)
            {
                declared.Add(reference);
                if (!fixtures.ContainsKey(reference))
                    problems.Add($"{declaration.TestClass.Name} declares \"{reference}\", which regression-references.json does not hold.");
            }
        }

        foreach (var reference in fixtures.Keys.Where(r => !declared.Contains(r)))
            problems.Add($"fixture entry \"{reference}\" is checked by no test class; declare it or drop it from regression.py.");

        // Every model type is reference-checked or exempt with an exact-answer test.
        var checkedModels = new HashSet<string>(
            declarations.SelectMany(d => d.References).Where(fixtures.ContainsKey).Select(r => fixtures[r].Model),
            StringComparer.Ordinal);
        foreach (var model in models)
        {
            bool isChecked = checkedModels.Contains(model);
            bool isExempt = Exemptions.ContainsKey(model);
            if (!isChecked && !isExempt)
                problems.Add($"{model}: no reference fixture checked by a test class and no exemption. Add it to "
                    + "scripts/reference-fixtures/regression.py, regenerate, and declare it as the test class's Reference.");
            if (isChecked && isExempt)
                problems.Add($"{model}: has a reference fixture and an exemption; drop the exemption.");
        }

        foreach (var (model, exemption) in Exemptions)
        {
            if (!models.Contains(model))
                problems.Add($"exemption for {model}, which is not a concrete regression model.");
            if (exemption.Reason.Length < 60)
                problems.Add($"{model}: the exemption must say why no library computes the same answer and what is checked.");
            if (!IsTest(exemption.ExactAnswerTest))
                problems.Add($"{model}: exemption names {exemption.ExactAnswerTest}, which is not a test method.");
        }

        // An opt-out from a generic invariant needs a reference-checked replacement.
        // The class's own references replace the invariants, or the exemption whose exact-answer test it holds does.
        foreach (var declaration in declarations.Where(d => d.OptOuts.Count > 0))
        {
            bool referenceChecked = declaration.References.Any(fixtures.ContainsKey);
            bool exactAnswerChecked = Exemptions.Values.Any(e =>
                e.ExactAnswerTest.StartsWith(declaration.TestClass.Name + ".", StringComparison.Ordinal));
            if (!referenceChecked && !exactAnswerChecked)
                problems.Add($"{declaration.TestClass.Name} opts out of {string.Join(", ", declaration.OptOuts)} "
                    + "but checks no reference fixture and holds no exemption's exact-answer test to replace them.");
        }

        Assert.True(problems.Count == 0, string.Join(Environment.NewLine, problems));
    }

    private static HashSet<string> RegressionModelTypes()
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var type in LoadableTypes(typeof(RegressionBase<>).Assembly))
        {
            if (!type.IsClass || type.IsAbstract || type.IsNested) continue;
            bool inRegressionNamespace = type.Namespace is { } ns
                && (ns == "AiDotNet.Regression" || ns.StartsWith("AiDotNet.Regression.", StringComparison.Ordinal));
            if (DerivesFromAny(type, RegressionBases)
                || (inRegressionNamespace && type.GetInterfaces().Any(i =>
                    i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IFullModel<,,>))))
                names.Add(StripArity(type.Name));
        }

        return names;
    }

    private sealed record Declaration(Type TestClass, IReadOnlyList<string> References, IReadOnlyList<string> OptOuts);

    /// <summary>
    /// Every test class that declares a regression reference: the <see cref="RegressionModelTestBase{T}"/> classes
    /// (with the invariants they switch off), and standalone classes such as
    /// <c>MultiOutputRegressorTests</c> that expose a <c>Reference</c> property of their own.
    /// </summary>
    private static List<Declaration> Declarations()
    {
        var result = new List<Declaration>();
        foreach (var type in LoadableTypes(typeof(RegressionReferenceCoverageTests).Assembly))
        {
            if (!type.IsClass || type.IsAbstract || type.GetConstructor(Type.EmptyTypes) is null) continue;
            bool onBase = typeof(RegressionModelTestBase<double>).IsAssignableFrom(type);
            var referenceProperty = type.GetProperty("Reference", AllInstance);
            if (!onBase && (referenceProperty is null || referenceProperty.PropertyType != typeof(string)
                || type.Namespace != typeof(RegressionReferenceCoverageTests).Namespace))
            {
                continue;
            }

            // Only declared properties are read; no model is built, so the instance is not disposed: the base class's
            // Dispose forces a compacting collection between tests, which across every test class would dominate the gate.
            object instance = Activator.CreateInstance(type) ?? throw new InvalidOperationException(type.Name);
            var references = new List<string>();
            if (referenceProperty?.GetValue(instance) is string reference) references.Add(reference);
            if (type.GetProperty("AdditionalReferences", AllInstance)?.GetValue(instance) is IEnumerable more)
                references.AddRange(more.OfType<string>());

            var optOuts = new List<string>();
            if (onBase)
            {
                foreach (var property in typeof(RegressionModelTestBase<double>).GetProperties(AllInstance))
                {
                    if (property.PropertyType == typeof(bool) && property.Name.EndsWith("Applicable", StringComparison.Ordinal)
                        && property.GetValue(instance) is false)
                    {
                        optOuts.Add(property.Name);
                    }
                    else if (property.PropertyType == typeof(TargetEquivariance)
                        && property.GetValue(instance) is TargetEquivariance { RelativeTolerance: null })
                    {
                        optOuts.Add(property.Name);
                    }
                }
            }

            result.Add(new Declaration(type, references, optOuts));
        }

        return result;
    }

    private const BindingFlags AllInstance = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    private static bool IsTest(string qualifiedMethod)
    {
        int dot = qualifiedMethod.LastIndexOf('.');
        if (dot <= 0) return false;
        string className = qualifiedMethod.Substring(0, dot);
        string methodName = qualifiedMethod.Substring(dot + 1);
        return LoadableTypes(typeof(RegressionReferenceCoverageTests).Assembly)
            .Where(t => t.Name == className)
            .SelectMany(t => t.GetMethods(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public))
            .Any(m => m.Name == methodName && m.GetCustomAttributes<FactAttribute>(inherit: true).Any());
    }

    private static bool DerivesFromAny(Type type, IReadOnlyCollection<Type> openGenerics)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && openGenerics.Contains(current.GetGenericTypeDefinition())) return true;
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
            return exception.Types.OfType<Type>();
        }
    }

    private static string StripArity(string name)
    {
        int tick = name.IndexOf('`');
        return tick < 0 ? name : name.Substring(0, tick);
    }
}
