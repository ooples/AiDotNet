using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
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

/// <summary>The check of the starting weights must refuse every start that is not the official one.</summary>
public class WeightStartComparisonTests
{
    private const double Std = 0.3;

    // A 50 x 20 matrix (normal), a table whose first row is zero, a bias at 0 and a norm at 1.
    private static JObject Official() => new()
    {
        ["weights"] = new JObject
        {
            ["linear.weight"] = Drawn("Linear.weight normal", 3.0, 50, 20),
            ["table.weight"] = new JObject(Drawn("Embedding.weight normal", 3.0, 30, 10)) { ["fixedRows"] = new JObject { ["0"] = 0.0 } },
            ["linear.bias"] = new JObject { ["shape"] = new JArray(20), ["value"] = 0.0 },
            ["norm.weight"] = new JObject { ["shape"] = new JArray(20), ["value"] = 1.0 },
        },
        ["pretrained"] = new JObject { ["encoder.weight"] = new JArray(3) },
    };

    private static JObject Drawn(string rule, double kurtosis, params int[] shape) => new()
    {
        ["shape"] = new JArray(shape), ["rule"] = rule, ["mean"] = 0.0, ["std"] = Std, ["kurtosis"] = kurtosis, ["draws"] = 1e6,
    };

    private static double[] Normal(Random random, int count, double std) => Enumerable.Range(0, count)
        .Select(_ => std * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble())).ToArray();

    private static Dictionary<string, double[]> Good(int seed)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        return new Dictionary<string, double[]>
        {
            ["linear.weight"] = Normal(random, 1000, Std),
            ["table.weight"] = new double[10].Concat(Normal(random, 290, Std)).ToArray(),
            ["linear.bias"] = new double[20],
            ["norm.weight"] = Enumerable.Repeat(1.0, 20).ToArray(),
            ["encoder.weight"] = Normal(random, 3, 5.0),
        };
    }

    private static IReadOnlyList<Tensor<double>> Tensors(IEnumerable<double[]> values) => values.Select(TrainingStepComparison.Vec).ToList();

    private static IReadOnlyList<string> Failures(Action<Dictionary<string, double[]>, int>? change = null, JObject? official = null,
        Func<Dictionary<string, double[]>, Dictionary<string, double[]>>? layout = null, int seeds = 200)
    {
        var comparison = new WeightStartComparison(official ?? Official());
        layout ??= values => values;
        comparison.Run(seed =>
        {
            var values = Good(seed);
            change?.Invoke(values, seed);
            return Tensors(layout(values).Values);
        }, tags => Tensors(layout(Good(0).Keys.ToDictionary(name => name, name => tags(name) ?? new[] { 0.5 })).Values), seeds);
        return comparison.Failures;
    }

    [Fact]
    public void TheOfficialStart_Passes() => Assert.Empty(Failures());

    [Fact]
    public void APreciseFirstBuildStillChecksForRepeatedDraws()
    {
        var fixture = Official();
        fixture["weights"] = new JObject { ["wide"] = Drawn("wide normal", 3.0, 30000) };
        fixture.Remove("pretrained");
        var comparison = new WeightStartComparison(fixture);
        var fixedDraw = Normal(RandomHelper.CreateSeededRandom(7), 30000, Std);
        int builds = 0;
        comparison.Run(_ =>
        {
            builds++;
            return Tensors(new[] { fixedDraw });
        }, tags => Tensors(new[] { tags("wide") ?? throw new InvalidOperationException("No wide weight.") }));
        Assert.Equal(2, builds);
        Assert.Contains(comparison.Failures, failure => failure.Contains("same values for two seeds"));
    }

    [Fact]
    public void AnotherLayoutOfTheSameWeights_Passes() => Assert.Empty(Failures(layout: values => new Dictionary<string, double[]>(values)
    {
        ["linear.weight"] = Enumerable.Range(0, 1000).Select(i => values["linear.weight"][i % 50 * 20 + i / 50]).ToArray(),
    }));

    [Theory]
    [InlineData(0.95)]
    [InlineData(1.05)]
    public void AScaleFivePercentOff_Fails(double factor) => Assert.Contains(
        Failures((v, _) => v["linear.weight"] = v["linear.weight"].Select(x => x * factor).ToArray()), f => f.StartsWith("Linear.weight normal: scale", StringComparison.Ordinal));

    [Fact]
    public void AShiftedMean_Fails() => Assert.Contains(
        Failures((v, _) => v["linear.weight"] = v["linear.weight"].Select(x => x + 0.1 * Std).ToArray()), f => f.Contains("mean"));

    [Fact]
    public void UniformInsteadOfNormal_Fails()
    {
        var failure = Assert.Single(Failures((v, seed) =>
        {
            var random = RandomHelper.CreateSeededRandom(1000 + seed);
            v["linear.weight"] = v["linear.weight"].Select(_ => Std * Math.Sqrt(3) * (2 * random.NextDouble() - 1)).ToArray();
        }));
        Assert.Contains("kurtosis", failure);
    }

    [Fact]
    public void ADrawnBiasOrNorm_Fails()
    {
        Assert.Contains(Failures((v, seed) => v["linear.bias"] = Normal(RandomHelper.CreateSeededRandom(seed), 20, 0.01)), f => f.StartsWith("linear.bias", StringComparison.Ordinal));
        Assert.Contains(Failures((v, _) => v["norm.weight"][7] = 0.99), f => f.StartsWith("norm.weight: 1 of 20", StringComparison.Ordinal));
    }

    [Fact]
    public void AZeroStartWhereTheOfficialOneDraws_Fails() => Assert.NotEmpty(Failures((v, _) => v["linear.weight"] = new double[1000]));

    [Fact]
    public void ADrawnPaddingRow_Fails() => Assert.Contains(Failures((v, _) => v["table.weight"][3] = 0.2), f => f.StartsWith("table.weight: 1 of 300", StringComparison.Ordinal));

    [Fact]
    public void AMissingOrExtraWeight_Fails()
    {
        Assert.Contains(Failures(layout: v => v.Where(p => p.Key != "norm.weight").ToDictionary(p => p.Key, p => p.Value)),
            f => f.StartsWith("norm.weight: 20 of 20 values are nowhere", StringComparison.Ordinal));
        Assert.Contains(Failures(layout: v => new Dictionary<string, double[]>(v) { ["extra"] = new[] { 0.5 } }), f => f.Contains("belong to no official weight"));
    }

    [Fact]
    public void ATiedWeightThatStartsApart_Fails()
    {
        Assert.Empty(Failures(layout: v => new Dictionary<string, double[]>(v) { ["tied"] = v["linear.weight"] }));
        bool loading = true;
        Assert.Contains(Failures(layout: v =>
        {
            var tied = v["linear.weight"].ToArray();
            if (!loading) tied[5] += 0.1;
            loading = false;
            return new Dictionary<string, double[]>(v) { ["tied"] = tied };
        }), f => f.Contains("tied"));
    }

    [Fact]
    public void TheSameValuesForEverySeed_Fail()
    {
        var fixedDraw = Good(5)["linear.weight"];
        Assert.Contains(Failures((v, _) => v["linear.weight"] = fixedDraw), f => f.Contains("the same values for two seeds"));
    }

    [Fact]
    public void TwoWeightsWithTheSameDraw_Fail() => Assert.Contains(
        Failures((v, _) => Array.Copy(v["table.weight"], 10, v["linear.weight"], 0, 290)), f => f.Contains("start with the same values"));

    [Fact]
    public void TooFewValues_Fail() => Assert.Contains(Failures(seeds: 2), f => f.Contains("too few"));
}
