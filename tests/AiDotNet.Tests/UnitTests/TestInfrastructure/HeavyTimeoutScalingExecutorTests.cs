using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tests.TestInfrastructure;
using Xunit;
using Xunit.Sdk;

namespace AiDotNet.Tests.UnitTests.TestInfrastructure;

/// <summary>
/// The nightly heavy lane lengthens HeavyTimeout tests' xUnit timeout through <see cref="HeavyTimeoutScalingExecutor"/>
/// (#2087). These pin what that relies on, so an xUnit upgrade or a trait rename fails here instead of silently
/// leaving the lane on the PR gate's 120 s budget.
/// </summary>
public class HeavyTimeoutScalingExecutorTests
{
    [Fact]
    public void XunitStillLetsTheTimeoutBeSet()
    {
        var setter = typeof(XunitTestCase).GetProperty(nameof(XunitTestCase.Timeout))?.GetSetMethod(nonPublic: true);
        Assert.NotNull(setter);
    }

    [Theory]
    [InlineData(null, 1)]
    [InlineData("", 1)]
    [InlineData("abc", 1)]
    [InlineData("0", 1)]
    [InlineData("-3", 1)]
    [InlineData("1", 1)]
    [InlineData("4", 4)]
    [InlineData("2147483647", int.MaxValue)]
    [InlineData("2147483648", 1)]
    public void Scale_IsOneUnlessAPositiveMultiplierIsSet(string? raw, int expected)
        => Assert.Equal(expected, HeavyTimeoutScalingExecutor.ParseScale(raw));

    [Theory]
    [InlineData(true, "HeavyTimeout")]
    [InlineData(true, "GPU", "HeavyTimeout")]
    [InlineData(false, "GPU")]
    [InlineData(false, "heavytimeout")]
    public void OnlyHeavyTimeoutCasesAreScaled(bool expected, params string[] categories)
    {
        var traits = new Dictionary<string, List<string>> { ["Category"] = new List<string>(categories) };
        Assert.Equal(expected, HeavyTimeoutScalingExecutor.IsHeavyTimeout(traits));
    }

    [Fact]
    public void ACaseWithNoCategoryIsNotScaled()
    {
        var traits = new Dictionary<string, List<string>> { ["Owner"] = new List<string> { "someone" } };
        Assert.False(HeavyTimeoutScalingExecutor.IsHeavyTimeout(traits));
    }

    [Fact]
    public void ApplyScale_MultipliesOnlyTheHeavyCase_AndClampsAtIntMax()
    {
        var heavy = CaseFor(typeof(HeavyTimeoutScalingHeavyFixture), nameof(HeavyTimeoutScalingHeavyFixture.Heavy));
        var ordinary = CaseFor(typeof(HeavyTimeoutScalingOrdinaryFixture), nameof(HeavyTimeoutScalingOrdinaryFixture.Ordinary));
        Assert.Equal(1500, heavy.Timeout);
        Assert.Equal(1500, ordinary.Timeout);

        Assert.True(HeavyTimeoutScalingExecutor.ApplyScale(new IXunitTestCase[] { heavy, ordinary }, 4));
        Assert.Equal(6000, heavy.Timeout);
        Assert.Equal(1500, ordinary.Timeout);

        Assert.True(HeavyTimeoutScalingExecutor.ApplyScale(new IXunitTestCase[] { heavy }, int.MaxValue));
        Assert.Equal(int.MaxValue, heavy.Timeout);
    }

    // #1622: generated classes measured fast enough on the nightly heavy lane to run in the PR gate again. On two
    // consecutive green nightly runs each one's fixed-budget tests took at most 41 s against the gate's 120 s, and
    // only the wall-clock-bounded memorization probe ran longer (the measurements are recorded beside
    // TestScaffoldGenerator.HeavyTimeoutTestClassNames). Putting one back
    // in that set would hide it from every pull request again, so that has to be a deliberate edit here too.
    public static IEnumerable<object[]> GraduatedGeneratedClasses() => new[]
    {
        "KimiVL", "KimiVLThinking", "TrOCR", "MiniGPTv2", "MiniGPT4", "LLaVANeuralNetwork", "MPLUGOwl2", "MPLUGOwl3",
        "Llama32Vision", "MemFlow", "LegalBERTNER", "DocPedia", "MedSAM", "MetaCLIP", "InternViT", "IDEFICS",
        "InternVideo2", "MelBandRoFormer", "OMGSeg", "MaskDINO", "DECIAlgorithm",
        "MiDaS", "LXMERT",
    }.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(GraduatedGeneratedClasses))]
    public void GraduatedGeneratedClasses_CarryNoHeavyTimeoutTrait(string modelClassName)
    {
        var testClass = GeneratedTestClass(modelClassName);
        Assert.False(HasHeavyTimeoutTrait(testClass),
            $"{testClass.FullName} is tagged HeavyTimeout again, so the PR gate no longer runs it.");
    }

    // Positive control: a class that is still deferred must read as tagged, or the check above could never fail.
    [Fact]
    public void AStillDeferredGeneratedClass_ReadsAsHeavyTimeout()
        => Assert.True(HasHeavyTimeoutTrait(GeneratedTestClass("CascadeRCNN")));

    private static Type GeneratedTestClass(string modelClassName)
    {
        string fullName = $"AiDotNet.Tests.ModelFamilyTests.Generated.{modelClassName}Tests";
        var type = typeof(HeavyTimeoutScalingExecutorTests).Assembly.GetType(fullName);
        Assert.True(type is not null, $"{fullName} was not generated.");
        return type ?? throw new InvalidOperationException(fullName);
    }

    private static bool HasHeavyTimeoutTrait(Type testClass)
        => testClass.GetCustomAttributesData().Any(a =>
            a.AttributeType == typeof(TraitAttribute)
            && a.ConstructorArguments.Count == 2
            && Equals(a.ConstructorArguments[0].Value, "Category")
            && Equals(a.ConstructorArguments[1].Value, "HeavyTimeout"));

    internal static XunitTestCase CaseFor(Type fixture, string method)
    {
        var assembly = new TestAssembly(Reflector.Wrap(fixture.Assembly));
        var collection = new TestCollection(assembly, null, "HeavyTimeoutScalingExecutorTests fixtures");
        var testClass = new TestClass(collection, Reflector.Wrap(fixture));
        var testMethod = new TestMethod(testClass, Reflector.Wrap(fixture.GetMethod(method)
            ?? throw new InvalidOperationException($"{fixture.Name}.{method} not found.")));
        return new XunitTestCase(new NullMessageSink(), TestMethodDisplay.ClassAndMethod, TestMethodDisplayOptions.None, testMethod);
    }
}

// Fixtures the executor test builds xUnit cases from. They are discovered like any class, so they run as tests
// too: a skipped one would leave the heavy lane a chunk in which nothing ran, which that lane reports as a
// failure (#2447), and the heavy one doubles as a canary that the lane runs what it discovers. Each checks its
// own case's scaling, so wherever it runs it asserts something about itself.
[Trait("Category", "HeavyTimeout")]
public class HeavyTimeoutScalingHeavyFixture
{
    [Fact(Timeout = 1500)]
    public System.Threading.Tasks.Task Heavy()
    {
        var testCase = HeavyTimeoutScalingExecutorTests.CaseFor(typeof(HeavyTimeoutScalingHeavyFixture), nameof(Heavy));
        Assert.True(HeavyTimeoutScalingExecutor.ApplyScale(new IXunitTestCase[] { testCase }, 4));
        Assert.Equal(6000, testCase.Timeout);
        return System.Threading.Tasks.Task.CompletedTask;
    }
}

public class HeavyTimeoutScalingOrdinaryFixture
{
    [Fact(Timeout = 1500)]
    public System.Threading.Tasks.Task Ordinary()
    {
        var testCase = HeavyTimeoutScalingExecutorTests.CaseFor(
            typeof(HeavyTimeoutScalingOrdinaryFixture), nameof(Ordinary));
        HeavyTimeoutScalingExecutor.ApplyScale(new IXunitTestCase[] { testCase }, 4);
        Assert.Equal(1500, testCase.Timeout);
        return System.Threading.Tasks.Task.CompletedTask;
    }
}
