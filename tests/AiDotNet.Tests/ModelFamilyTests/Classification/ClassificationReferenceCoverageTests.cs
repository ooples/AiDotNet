using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// Coverage gate for the classification reference oracle (issue #2809): every concrete classifier in the AiDotNet
/// assembly must be checked against a reference implementation, through a per-model test class whose fixture is in
/// ReferenceData/fixtures.json.
/// </summary>
public class ClassificationReferenceCoverageTests
{
    /// <summary>
    /// Classifiers with no reference fixture. An entry is allowed only when no reference library implements an
    /// equivalent algorithm; its reason must name what was checked, and it must name the test that checks the
    /// type against an exact answer instead.
    /// </summary>
    private static readonly IReadOnlyDictionary<string, (string Reason, string ExactAnswerTest)> Exemptions =
        new Dictionary<string, (string, string)>(StringComparer.Ordinal);

    [Fact]
    public void EveryClassifier_HasAReferenceFixture_CheckedByItsTestClass()
    {
        var classifierTypes = typeof(IClassifier<>).Assembly.GetTypes()
            .Where(t => t.IsClass && !t.IsAbstract && t.GetInterfaces().Any(i =>
                i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IClassifier<>)))
            .Select(t => t.IsGenericType ? t.GetGenericTypeDefinition().FullName! : t.FullName!)
            .OrderBy(n => n, StringComparer.Ordinal)
            .ToArray();
        Assert.NotEmpty(classifierTypes);

        // Every test class on the base, with the fixture it checks and the reference it declares.
        var checkedTypes = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var testType in typeof(ClassificationReferenceCoverageTests).Assembly.GetTypes()
                     .Where(t => t.IsClass && !t.IsAbstract && typeof(ClassificationModelTestBase<double>).IsAssignableFrom(t)))
        {
            using var test = (ClassificationModelTestBase<double>)Activator.CreateInstance(testType)!;
            string fixtureName = (string)Property(testType, "ReferenceFixtureName").GetValue(test)!;
            string reference = (string)Property(testType, "Reference").GetValue(test)!;
            var fixture = ClassificationReferenceFixture.Load(fixtureName);
            Assert.True(fixture.Reference == reference,
                $"{testType.Name} declares {reference} but its fixture {fixtureName} was generated from {fixture.Reference}.");
            checkedTypes[fixture.AiDotNetType] = testType.Name;
        }

        var fixtureTypes = ClassificationReferenceFixture.All().Select(f => f.AiDotNetType).ToHashSet(StringComparer.Ordinal);
        var missing = classifierTypes
            .Where(t => !(fixtureTypes.Contains(t) && checkedTypes.ContainsKey(t)) && !Exemptions.ContainsKey(t))
            .ToArray();
        Assert.True(missing.Length == 0,
            "Classifiers without a reference fixture checked by a ClassificationModelTestBase test class: " +
            string.Join(", ", missing) +
            ". Add the reference to scripts/reference-fixtures/classification.py, regenerate, and declare it in the test class.");

        foreach (var (type, exemption) in Exemptions)
        {
            Assert.Contains(type, classifierTypes);
            Assert.False(checkedTypes.ContainsKey(type), $"{type} is exempt but also has a reference fixture; drop the exemption.");
            Assert.False(string.IsNullOrWhiteSpace(exemption.Reason), $"{type} is exempt without a reason.");
            Assert.NotNull(typeof(ClassificationReferenceCoverageTests).Assembly.GetTypes()
                .SelectMany(t => t.GetMethods())
                .FirstOrDefault(m => $"{m.DeclaringType!.Name}.{m.Name}" == exemption.ExactAnswerTest));
        }
    }

    private static PropertyInfo Property(Type type, string name)
        => type.GetProperty(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
           ?? throw new InvalidOperationException($"{type.Name} has no {name}.");
}
