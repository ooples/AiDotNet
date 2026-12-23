using System;
using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.TextToSpeech.StyleEmotion;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;
using Xunit.Sdk;

namespace AiDotNet.Tests.ModelDone;

/// <summary>The evidence harness must refuse what it should: wrong values, missing values, untested members.</summary>
public class ModelDoneEvidenceTests
{
    private static ModelDoneEvidence Evidence() => new(typeof(ModelDoneEvidenceTests), typeof(SampleModel), ModelDonePoint.Builder);

    [Fact]
    public void Compare_AcceptsValuesWithinTheTolerance()
    {
        var evidence = Evidence();
        evidence.Compare("output", new[] { 1.0, 1000.0 }, new[] { 1.0 + 5e-8, 1000.0 + 5e-5 });
        Assert.Empty(evidence.Failures);
    }

    [Theory]
    [InlineData(1.0, 1.0 + 1e-6)]
    [InlineData(1.0, double.NaN)]
    [InlineData(double.NaN, 1.0)]
    [InlineData(double.NaN, double.NaN)]
    [InlineData(1.0, double.PositiveInfinity)]
    [InlineData(double.PositiveInfinity, 1.0)]
    [InlineData(double.NegativeInfinity, 1.0)]
    public void Compare_RejectsADifferentValue(double expected, double actual)
    {
        var evidence = Evidence();
        evidence.Compare("output", new[] { 0.0, expected }, new[] { 0.0, actual });
        Assert.Single(evidence.Failures);
    }

    [Fact]
    public void Compare_RejectsMissingAndEmptyValues()
    {
        var evidence = Evidence();
        evidence.Compare("output", new[] { 1.0, 2.0 }, new[] { 1.0 });
        evidence.Compare("loss", Array.Empty<double>(), Array.Empty<double>());
        Assert.Equal(2, evidence.Failures.Count);
    }

    [Fact]
    public void RequireIdentical_RejectsTheSmallestDifference()
    {
        var evidence = Evidence();
        evidence.RequireIdentical("clone", new[] { 1.0 }, new[] { 1.0 });
        Assert.Empty(evidence.Failures);
        evidence.RequireIdentical("clone", new[] { 1.0 }, new[] { 1.0000000000000002 });
        Assert.Single(evidence.Failures);
    }

    [Fact]
    public void Complete_FailsWhenNothingWasComparedOrAValueDiffers()
    {
        Assert.ThrowsAny<XunitException>(() => Evidence().Complete());
        var evidence = Evidence();
        evidence.Compare("output", new[] { 1.0 }, new[] { 2.0 });
        Assert.ThrowsAny<XunitException>(() => evidence.Complete());
    }

    [Fact]
    public void AReferenceMeasurementNeedsAFixture() => Assert.Throws<ArgumentException>(
        () => new ModelDoneEvidence(typeof(ModelDoneEvidenceTests), typeof(SampleModel), ModelDonePoint.Output, ModelReferenceKind.Official));

    [Fact]
    public void Inventory_ListsEveryOptionAndMember()
    {
        var json = new ModelDoneInventory(typeof(SampleModel), new[] { typeof(CoveringTests) }).ToJson("test");
        var options = json["options"]?.ToDictionary(o => (string?)o["name"] ?? "", o => (bool?)o["exempt"]) ?? new();
        Assert.False(options[nameof(SampleOptions.Rate)]);
        Assert.True(options[nameof(SampleOptions.Hidden)]);
        Assert.False(options[nameof(SampleOptions.OtherModelOnly)]);
        Assert.True(options.ContainsKey(nameof(ModelOptions.Seed)));

        var members = json["members"]?.ToDictionary(m => (string?)m["name"] ?? "", m => m["tests"]?.Count() ?? 0) ?? new();
        Assert.Equal(new[] { nameof(SampleModel.Tested), nameof(SampleModel.Untested) }, members.Keys.OrderBy(k => k, StringComparer.Ordinal));
        Assert.Equal(1, members[nameof(SampleModel.Tested)]);
        Assert.Equal(0, members[nameof(SampleModel.Untested)]);
    }

    [Fact]
    public void Inventory_RejectsACoveringTestTheJobWouldNotRun() => Assert.ThrowsAny<XunitException>(
        () => new ModelDoneInventory(typeof(SampleModel), new[] { typeof(UntaggedTests) }).ToJson("test"));

    [Fact]
    public void Inventory_RejectsACoveredMemberTheModelDoesNotIntroduce() => Assert.ThrowsAny<XunitException>(
        () => new ModelDoneInventory(typeof(SampleModel), new[] { typeof(MistakenTests) }).ToJson("test"));

    private sealed class SampleOptions : ModelOptions
    {
        public double Rate { get; set; } = 1.0;

        [OptionBehaviourExempt("Only for this test.")]
        public int Hidden { get; set; }

        [OptionBehaviourExempt("Only for this test.", ModelType = typeof(CoveringTests))]
        public int OtherModelOnly { get; set; }

        public int ReadOnly => 1;
    }

    private class SampleModel
    {
        public SampleModel(SampleOptions? options = null) => Options = options;

        private SampleOptions? Options { get; }

        public double Tested() => Options?.Rate ?? 0.0;

        public int Untested => 1;

        public override string ToString() => "sample";
    }

    [Trait("Category", "ModelDone")]
    private sealed class CoveringTests
    {
        [Covers(typeof(SampleModel), nameof(SampleModel.Tested))]
        public void Checks() { }
    }

    [Trait("Category", "ModelDone")]
    private sealed class MistakenTests
    {
        [Covers(typeof(SampleModel), nameof(SampleModel.ToString))]
        public void Checks() { }
    }

    private sealed class UntaggedTests
    {
        [Covers(typeof(SampleModel), nameof(SampleModel.Tested))]
        public void Checks() { }
    }
}

/// <summary>The status users read must come from a complete record and from nothing else.</summary>
public class ModelVerificationStatusTests
{
    private const string Model = "N.A.Foo`1";

    private static string Record(object done, string status, string model = Model) =>
        new JObject { ["model"] = model, ["done"] = JToken.FromObject(done), ["status"] = status }.ToString();

    [Theory]
    [InlineData(ModelVerificationStatus.VerifiedAgainstOfficialCode)]
    [InlineData(ModelVerificationStatus.VerifiedAgainstIndependentCode)]
    [InlineData(ModelVerificationStatus.VerifiedAgainstPaperOnly)]
    [InlineData(ModelVerificationStatus.Approximation)]
    public void ACompleteRecordGivesItsStatus(ModelVerificationStatus status) =>
        Assert.Equal(status, ModelVerificationRecords.Parse(Record(true, status.ToString()), Model));

    [Theory]
    [InlineData(false, "VerifiedAgainstOfficialCode", Model)]
    [InlineData("true", "VerifiedAgainstOfficialCode", Model)]
    [InlineData(true, "1", Model)]
    [InlineData(true, "Perfect", Model)]
    [InlineData(true, "VerifiedAgainstOfficialCode", "N.A.Bar`1")]
    public void AnythingElseIsNotVerified(object done, string status, string model) =>
        Assert.Equal(ModelVerificationStatus.NotYetVerified, ModelVerificationRecords.Parse(Record(done, status, model), Model));

    [Fact]
    public void AModelWithoutARecordIsNotVerified()
    {
        var metadata = new ModelMetadata<double>();
        metadata.ReadVerificationStatus(typeof(ModelVerificationStatusTests));
        Assert.Equal(ModelVerificationStatus.NotYetVerified, metadata.VerificationStatus);
    }

    [Fact]
    public void TheStatusIsNotStoredWithAModel() =>
        Assert.DoesNotContain(nameof(ModelMetadata<double>.VerificationStatus), JsonConvert.SerializeObject(new ModelMetadata<double>()));

    /// <summary>Every record in the repository ships in the assembly under the name of a model that exists.</summary>
    [Fact]
    public void EveryRecordShipsAndNamesAnExistingModel()
    {
        var assembly = typeof(EmotiVoice<>).Assembly;
        const string prefix = "AiDotNet.verification.";
        var shipped = assembly.GetManifestResourceNames().Where(n => n.StartsWith(prefix, StringComparison.Ordinal))
            .Select(n => n.Substring(prefix.Length)).OrderBy(n => n, StringComparer.Ordinal).ToList();
        foreach (string name in shipped)
            Assert.NotNull(assembly.GetType(Path.GetFileNameWithoutExtension(name).Replace('-', '`')));

        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (!File.Exists(Path.Combine(dir.FullName, "src", "AiDotNet.csproj"))) continue;
            string records = Path.Combine(dir.FullName, "verification");
            var committed = Directory.Exists(records)
                ? Directory.GetFiles(records, "*.json").Select(f => Path.GetFileName(f)).OrderBy(n => n, StringComparer.Ordinal).ToList()
                : new();
            Assert.Equal(committed, shipped);
            return;
        }

        throw new DirectoryNotFoundException($"Could not find src/AiDotNet.csproj above {AppContext.BaseDirectory}.");
    }
}
