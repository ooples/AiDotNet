using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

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
        }, tags => Tensors(new[] { tags("wide")! }));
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
