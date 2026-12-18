using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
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
        "MiDaS", "LXMERT", "CascadeRCNN", "KMaXDeepLab",
    }.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(GraduatedGeneratedClasses))]
    public void GraduatedGeneratedClasses_CarryNoHeavyTimeoutTrait(string modelClassName)
    {
        var testClass = GeneratedTestClass(modelClassName);
        Assert.False(HasHeavyTimeoutTrait(testClass),
            $"{testClass.FullName} is tagged HeavyTimeout again, so the PR gate no longer runs it.");
    }

    // Positive control: a class the heavy lane still runs must read as tagged, or the check above could never fail.
    // No generated class carries the tag any more: the generator emits no fixture for METER or MedSAM2 (which is why
    // the nightly runs never reported them) and LISA's scaffold is hand-written, so the control is a hand-written
    // class tagged the same way.
    [Fact]
    public void AStillDeferredClass_ReadsAsHeavyTimeout()
        => Assert.True(HasHeavyTimeoutTrait(typeof(AiDotNet.Tests.IntegrationTests.Safety.StegaStampWatermarkerTests)));

    private static Type GeneratedTestClass(string modelClassName)
    {
        string fullName = $"AiDotNet.Tests.ModelFamilyTests.Generated.{modelClassName}Tests";
        var type = typeof(HeavyTimeoutScalingExecutorTests).Assembly.GetType(fullName);
        Assert.True(type is not null, $"{fullName} was not generated.");
        return type ?? throw new InvalidOperationException(fullName);
    }

    private static bool HasHeavyTimeoutTrait(Type testClass)
        => testClass.GetCustomAttributesData().Any(IsHeavyTimeoutTrait);

    private static bool IsHeavyTimeoutTrait(CustomAttributeData a)
        => a.AttributeType == typeof(TraitAttribute)
            && a.ConstructorArguments.Count == 2
            && Equals(a.ConstructorArguments[0].Value, "Category")
            && Equals(a.ConstructorArguments[1].Value, "HeavyTimeout");

    // #1622: the nightly lane's matrix was cut from thirty slices to the few its remaining classes need. The slice
    // selection reads the matrix size, so the two cannot drift apart, and every slice can always finish its share:
    // the loop reserves the 60-minute chunk cap before each class against a 320-minute budget, five classes a slice.
    [Fact]
    public void NightlyLane_SlicesCoverEveryHeavyClassWithinTheBudget()
    {
        string path = Path.Combine(FindRepositoryRoot(), ".github", "workflows", "heavy-timeout-nightly.yml");
        string workflow = File.ReadAllText(path);
        Assert.Contains("HEAVY_SLICE_COUNT: ${{ strategy.job-total }}", workflow);
        Assert.Contains("$sliceCount = [int]$env:HEAVY_SLICE_COUNT", workflow);

        var matrix = Regex.Match(workflow, @"^\s*slice:\s*\[([^\]]*)\]", RegexOptions.Multiline);
        Assert.True(matrix.Success, "The heavy lane's slice matrix was not found.");
        int[] slices = matrix.Groups[1].Value
            .Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries)
            .Select(v => int.Parse(v.Trim(), CultureInfo.InvariantCulture))
            .ToArray();
        Assert.Equal(Enumerable.Range(0, slices.Length), slices);

        const int ClassesGuaranteedPerSlice = 5;
        var heavyClasses = typeof(HeavyTimeoutScalingExecutorTests).Assembly.GetTypes()
            .Where(t => t.IsClass && !t.IsAbstract && IsHeavyClass(t))
            .Select(t => t.FullName)
            .ToList();
        Assert.True(heavyClasses.Count <= slices.Length * ClassesGuaranteedPerSlice,
            $"{heavyClasses.Count} HeavyTimeout classes need more than the lane's {slices.Length} slices of "
            + $"{ClassesGuaranteedPerSlice}: {string.Join(", ", heavyClasses)}");
    }

    private static bool IsHeavyClass(Type type)
        => HasHeavyTimeoutTrait(type)
            || type.GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly)
                .Any(m => m.GetCustomAttributesData().Any(IsHeavyTimeoutTrait));

    private static string FindRepositoryRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "AiDotNet.sln")))
                return dir.FullName;
        }

        throw new InvalidOperationException("Could not find the repository root (AiDotNet.sln) above the test output directory.");
    }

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
