using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.Functional;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// DirectLiNGAM, ICA-LiNGAM and VAR-LiNGAM against the Python package lingam. Reference results are in
/// ReferenceData/causal_lingam_reference.json (scripts/reference-fixtures/causal_lingam.py).
/// </summary>
public class LingamReferenceTests
{
    private sealed class Case
    {
        public string Algorithm { get; set; } = "";
        public int MaxLag { get; set; } = 1;
        public double[][] Data { get; set; } = Array.Empty<double[]>();
        public double[][] Effects { get; set; } = Array.Empty<double[]>();
    }

    private static readonly Lazy<Case[]> Cases = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery", "ReferenceData",
            "causal_lingam_reference.json");
        return JObject.Parse(File.ReadAllText(path))["cases"]?.ToObject<Case[]>()
            ?? throw new InvalidDataException("The fixture has no cases.");
    });

    private static Case[] Of(string algorithm) => Cases.Value.Where(c => c.Algorithm == algorithm).ToArray();

    private static Matrix<double> ToMatrix(double[][] rows, Func<double, int, double>? change = null)
    {
        var data = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++)
                data[i, j] = change is null ? rows[i][j] : change(rows[i][j], j);
        return data;
    }

    private static CausalDiscoveryBase<double> Method(string algorithm, CausalDiscoveryOptions? options = null)
        => algorithm switch
        {
            "Direct" => new DirectLiNGAMAlgorithm<double>(options),
            "Ica" => new ICALiNGAMAlgorithm<double>(options),
            _ => new VARLiNGAMAlgorithm<double>(options),
        };

    private static void AssertClose(double expected, double actual, string what)
        => Assert.True(expected == 0 ? actual == 0 : Math.Abs(actual - expected) <= 1e-8 * Math.Abs(expected),
            $"{what}: expected {expected:R}, got {actual:R}.");

    [Theory(Timeout = 120000)]
    [InlineData("Direct", 3)]
    [InlineData("Ica", 2)]
    public async Task Effects_AreThoseOfLingam(string algorithm, int count)
    {
        await Task.Yield();
        var cases = Of(algorithm);
        Assert.Equal(count, cases.Length);
        foreach (var testCase in cases)
        {
            var found = Method(algorithm).DiscoverStructure(ToMatrix(testCase.Data)).AdjacencyMatrix;
            for (int target = 0; target < found.Rows; target++)
                for (int source = 0; source < found.Rows; source++)
                    AssertClose(testCase.Effects[target][source], found[source, target], $"{algorithm} {source}->{target}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task VarLingam_ChoosesTheLagAndFindsTheEffectsOfLingam()
    {
        await Task.Yield();
        var cases = Of("Var");
        Assert.Equal(new[] { 1, 4 }, cases.Select(c => c.MaxLag).ToArray());
        foreach (var testCase in cases)
        {
            int n = testCase.Data.Length, d = testCase.Data[0].Length;
            var (lag, raw, _) = LingamSolver.VarEffects(testCase.Data.SelectMany(r => r).ToArray(), n, d, testCase.MaxLag);
            Assert.Equal((testCase.Effects[0].Length / d) - 1, lag);
            var expected = testCase.Effects.SelectMany(r => r).ToArray();
            Assert.Equal(expected.Length, raw.Length);
            for (int k = 0; k < raw.Length; k++) AssertClose(expected[k], raw[k], $"MaxLag {testCase.MaxLag}, effect {k}");

            // The graph shows the strongest effect over the lags, whatever the means of the series are.
            foreach (double shift in new[] { 0.0, 100.0 })
            {
                var graph = new VARLiNGAMAlgorithm<double>(new CausalDiscoveryOptions { MaxLag = testCase.MaxLag })
                    .DiscoverStructure(ToMatrix(testCase.Data, (x, j) => x + (shift * j)));
                for (int target = 0; target < d; target++)
                {
                    for (int source = 0; source < d; source++)
                    {
                        double strongest = source == target ? 0 : Enumerable.Range(0, lag + 1)
                            .Select(l => testCase.Effects[target][(l * d) + source]).OrderByDescending(Math.Abs).First();
                        AssertClose(strongest, graph.AdjacencyMatrix[source, target], $"shift {shift}, {source}->{target}");
                    }
                }
            }
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("Direct")]
    [InlineData("Ica")]
    [InlineData("Var")]
    public async Task EdgeThreshold_DropsWeakStandardizedEffectsOnly(string algorithm)
    {
        await Task.Yield();
        var data = ToMatrix(Of(algorithm)[0].Data);
        var all = Method(algorithm).DiscoverStructure(data).AdjacencyMatrix;
        var strong = Method(algorithm, new CausalDiscoveryOptions { EdgeThreshold = 0.35 }).DiscoverStructure(data).AdjacencyMatrix;
        int kept = 0, dropped = 0;
        for (int i = 0; i < all.Rows; i++)
        {
            for (int j = 0; j < all.Rows; j++)
            {
                if (all[i, j] == 0) Assert.Equal(0.0, strong[i, j]);
                else if (strong[i, j] == 0) dropped++;
                else { kept++; Assert.Equal(all[i, j], strong[i, j]); }
            }
        }

        Assert.True(kept > 0 && dropped > 0, $"{algorithm}: kept {kept}, dropped {dropped}.");
    }

    [Fact(Timeout = 120000)]
    public async Task IcaLingam_UsesMaxIterationsAndSeed()
    {
        await Task.Yield();
        var data = ToMatrix(Of("Ica")[0].Data);
        double[] Run(int? iterations, int? seed) => new ICALiNGAMAlgorithm<double>(
                new CausalDiscoveryOptions { MaxIterations = iterations, Seed = seed })
            .DiscoverStructure(data).AdjacencyMatrix.ToArray();

        // One iteration leaves FastICA near its random start; run to the end, both starts reach the same graph.
        Assert.NotEqual(Run(1, 1), Run(1, 2));
        Assert.Equal(Run(1, 1), Run(1, 1));
        double[] first = Run(null, 1), second = Run(null, 2);
        for (int k = 0; k < first.Length; k++) AssertClose(first[k], second[k], $"entry {k}");
    }

    [Theory(Timeout = 120000)]
    [InlineData("Direct")]
    [InlineData("Ica")]
    [InlineData("Var")]
    public async Task ConstantColumn_StaysWithoutEdges(string algorithm)
    {
        await Task.Yield();
        var rows = Of(algorithm)[0].Data;
        int d = rows[0].Length;
        var without = Method(algorithm).DiscoverStructure(ToMatrix(rows)).AdjacencyMatrix;
        var with = Method(algorithm).DiscoverStructure(ToMatrix(rows.Select(r => r.Append(7.0).ToArray()).ToArray())).AdjacencyMatrix;
        for (int i = 0; i < d; i++)
        {
            Assert.Equal(0.0, with[i, d]);
            Assert.Equal(0.0, with[d, i]);
            for (int j = 0; j < d; j++) AssertClose(without[i, j], with[i, j], $"{algorithm} {i}->{j}");
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("Direct")]
    [InlineData("Ica")]
    [InlineData("Var")]
    public async Task TooFewSamplesOrWrongOptions_Throw(string algorithm)
    {
        await Task.Yield();
        var few = ToMatrix(Of(algorithm)[0].Data.Take(4).ToArray());
        Assert.Throws<ArgumentException>(() => { Method(algorithm).DiscoverStructure(few); });
        Assert.Throws<ArgumentException>(() => { Method(algorithm, new CausalDiscoveryOptions { EdgeThreshold = -1 }); });
        if (algorithm == "Ica")
            Assert.Throws<ArgumentOutOfRangeException>(() => { Method(algorithm, new CausalDiscoveryOptions { MaxIterations = 0 }); });
        if (algorithm == "Var")
            Assert.Throws<ArgumentOutOfRangeException>(() => { Method(algorithm, new CausalDiscoveryOptions { MaxLag = 0 }); });
    }

    [Fact(Timeout = 120000)]
    public async Task IcaLingam_RejectsLinearlyDependentColumns()
    {
        await Task.Yield();
        var rows = Of("Ica")[0].Data.Select(r => r.Append(r[0] + (2 * r[1])).ToArray()).ToArray();
        Assert.Throws<ArgumentException>(() => { new ICALiNGAMAlgorithm<double>().DiscoverStructure(ToMatrix(rows)); });
    }
}
