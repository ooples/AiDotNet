using AiDotNet.Clustering.Base;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

/// <summary>
/// Every concrete clustering model in AiDotNet has a reference-checked test class, or a written exemption naming the
/// libraries checked (issue #2809).
/// </summary>
public class ClusteringReferenceCoverageTests
{
    [Fact]
    public void EveryClusteringModel_HasReferenceFixtureOrExemption()
    {
        var models = typeof(ClusteringBase<>).Assembly.GetTypes()
            .Where(t => t.IsClass && !t.IsAbstract && DerivesFromClusteringBase(t))
            .Select(t => t.Name.Split('`')[0])
            .Distinct()
            .OrderBy(n => n, StringComparer.Ordinal)
            .ToArray();
        Assert.NotEmpty(models);

        var testClasses = typeof(ClusteringReferenceCoverageTests).Assembly.GetTypes()
            .Where(t => !t.IsAbstract && typeof(ClusteringModelTestBase).IsAssignableFrom(t))
            .ToDictionary(t => t.Name, t => t, StringComparer.Ordinal);
        var cases = new HashSet<string>(ClusteringReference.CaseKeys, StringComparer.Ordinal);

        var problems = new List<string>();
        foreach (var model in models)
        {
            if (!testClasses.TryGetValue(model + "Tests", out var testClass))
            {
                problems.Add($"{model}: no {model}Tests class");
                continue;
            }

            var reference = (string?)testClass
                .GetProperty("Reference", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)?
                .GetValue(Activator.CreateInstance(testClass));
            bool exempt = ClusteringReferenceCoverage.Exemptions.ContainsKey(model);
            if (reference is null && !exempt)
            {
                problems.Add($"{model}: no Reference and no exemption");
            }
            else if (reference is not null && !cases.Contains(model))
            {
                problems.Add($"{model}: declares a Reference but clustering_reference.json has no '{model}' case");
            }
            else if (reference is not null && exempt)
            {
                problems.Add($"{model}: has a Reference and an exemption; remove the exemption");
            }
        }

        foreach (var exempt in ClusteringReferenceCoverage.Exemptions.Keys)
        {
            if (!models.Contains(exempt)) problems.Add($"exemption for {exempt}, which is not a clustering model");
        }

        Assert.True(problems.Count == 0, string.Join(Environment.NewLine, problems));
    }

    private static bool DerivesFromClusteringBase(Type type)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(ClusteringBase<>)) return true;
        }

        return false;
    }
}
