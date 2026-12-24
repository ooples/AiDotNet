using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.Functional;
using AiDotNet.Enums;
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
    private static Matrix<double> OrthogonalSigns(double first, double second)
    {
        var data = new Matrix<double>(8, 2);
        for (int i = 0; i < data.Rows; i++)
        {
            data[i, 0] = (i % 4 < 2 ? -1 : 1) * first;
            data[i, 1] = (i % 2 == 0 ? -1 : 1) * second;
        }
        return data;
    }

    [Fact]
    public void DirectLingam_ZeroEffectRemainsZeroAcrossExtremeUnits()
    {
        var model = new DirectLiNGAMAlgorithm<double>();
        var graph = model.DiscoverStructure(OrthogonalSigns(1e-200, 1e200));
        Assert.Equal(0.0, graph.AdjacencyMatrix[0, 1]);
        Assert.Equal(0.0, graph.AdjacencyMatrix[1, 0]);
    }

    [Fact]
    public void VarLingam_RejectsUnrepresentableLagInsteadOfDroppingOtherLinks()
    {
        var data = new Matrix<double>(17, 2);
        for (int i = 0; i < 16; i++)
        {
            data[i, 0] = (i % 4 < 2 ? -1 : 1) * 1e200;
            data[i, 1] = (i % 2 == 0 ? -1 : 1) * 1e-200;
        }
        // The normalized y -> x coefficient is 1/8. Converting it to input units
        // overflows and would contaminate even the representable y -> y lag of -1.
        data[16, 0] = 1e200;
        data[16, 1] = -1e-200;
        var model = new VARLiNGAMAlgorithm<double>(new CausalDiscoveryOptions
        {
            MaxLag = 1, PruneLaggedEffects = false, CentreSeries = false
        });

        var error = Assert.Throws<InvalidOperationException>(() => model.DiscoverStructure(data));
        Assert.Contains("VAR", error.Message);
        Assert.Null(model.LaggedGraph);
    }

    [Fact]
    public void VarLingam_ZeroCrossLagStaysZeroAcrossExtremeUnits()
    {
        var data = new double[17 * 2];
        for (int i = 0; i < 17; i++)
        {
            data[2 * i] = (i % 4 < 2 ? -1 : 1) * 1e200;
            data[2 * i + 1] = (i % 2 == 0 ? -1 : 1) * 1e-200;
        }

        var (_, raw, standardized) = LingamSolver.VarEffects(data, 17, 2, 1, prune: false, centre: false);
        // Row y contains x(t), y(t), x(t-1), y(t-1) in that order.
        Assert.Equal(0.0, standardized[6]);
        Assert.Equal(-1.0, raw[7], 12);
        Assert.Equal(-1.0, standardized[7], 12);
    }

    [Fact]
    public void VarLingam_RecoversFiniteLagWhenOnlyTheIntermediateProductOverflows()
    {
        var data = new double[8];
        data[0] = 1e306;
        for (int i = 1; i < data.Length; i++) data[i] = 2 * data[i - 1];

        var (_, raw, standardized) = LingamSolver.VarEffects(data, data.Length, 1, 1, prune: false, centre: false);
        Assert.Equal(2.0, raw[1], 12);
        Assert.Equal(2.0, standardized[1], 12);
    }

    [Fact]
    public void IcaLingam_RejectsWhiteningUnderflowBeforeAssignment()
    {
        var model = new ICALiNGAMAlgorithm<double>();
        var error = Assert.Throws<ArgumentException>(() => model.DiscoverStructure(OrthogonalSigns(1e100, 1e-100)));
        Assert.Contains("whitening", error.Message);
    }

    [Theory]
    [InlineData(1e8)]
    [InlineData(1e12)]
    public void IcaLingam_FindsAnEffectBetweenColumnsOfVeryDifferentScale(double scale)
    {
        // The smaller variance is 1e-16 or 1e-24 of the larger, below the rounding error of a sum of both.
        var random = new Random(4);
        var data = new Matrix<double>(500, 2);
        for (int i = 0; i < data.Rows; i++)
        {
            data[i, 0] = random.NextDouble() - 0.5;
            data[i, 1] = scale * ((1.5 * data[i, 0]) + (0.5 * (random.NextDouble() - 0.5)));
        }

        var found = new ICALiNGAMAlgorithm<double>().DiscoverStructure(data).AdjacencyMatrix;
        Assert.InRange(found[0, 1] / scale, 1.4, 1.6);
        Assert.Equal(0.0, found[1, 0]);
    }

    [Fact]
    public void VarLingam_ALargeOffsetChangesNothing()
    {
        // Steps of 2^-10 are exact beside an offset of 2^40.
        var random = new Random(6);
        double Noise() => Math.Round((random.NextDouble() - 0.5) * 1024) / 1024;
        var centred = new Matrix<double>(400, 2);
        var shifted = new Matrix<double>(400, 2);
        for (int t = 0; t < centred.Rows; t++)
        {
            double before = t == 0 ? 0 : centred[t - 1, 0];
            centred[t, 0] = Math.Round(512 * before) / 1024 + Noise();
            centred[t, 1] = centred[t, 0] + Noise();
            for (int j = 0; j < 2; j++) shifted[t, j] = Math.Pow(2, 40) + centred[t, j];
        }

        var expected = new VARLiNGAMAlgorithm<double>().DiscoverStructure(centred).AdjacencyMatrix;
        var found = new VARLiNGAMAlgorithm<double>().DiscoverStructure(shifted).AdjacencyMatrix;
        Assert.NotEqual(0.0, expected[0, 1]);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) Assert.Equal(expected[i, j], found[i, j], 9);
    }

    [Fact]
    public void IcaLingam_LargeInterceptPreservesCausalEffects()
    {
        var centered = OrthogonalSigns(1, 1);
        var shifted = new Matrix<double>(8, 2);
        for (int i = 0; i < 8; i++)
        {
            centered[i, 1] += 2 * centered[i, 0];
            for (int j = 0; j < 2; j++) shifted[i, j] = 1e13 + centered[i, j];
        }
        var model = new ICALiNGAMAlgorithm<double>();
        var expected = model.DiscoverStructure(centered).AdjacencyMatrix;
        var actual = model.DiscoverStructure(shifted).AdjacencyMatrix;
        Assert.True(expected[0, 1] != 0 || expected[1, 0] != 0);
        Assert.Equal(expected[0, 1], actual[0, 1], 12);
        Assert.Equal(expected[1, 0], actual[1, 0], 12);
    }

    private sealed class Case
    {
        public string Algorithm { get; set; } = "";
        public int MaxLag { get; set; } = 1;
        public double[][] Data { get; set; } = Array.Empty<double[]>();
        public double[][] Effects { get; set; } = Array.Empty<double[]>();
    }

    /// <summary>A result with one option changed, on the data of a case.</summary>
    private sealed class OptionCase
    {
        public int Case { get; set; }
        public double[][]? Effects { get; set; }
        public double[][]? PValues { get; set; }
        public string? Measure { get; set; }
        public int[][]? Required { get; set; }
        public int[][]? Forbidden { get; set; }
        public bool? Softly { get; set; }
        public string? Criterion { get; set; }
        public bool? Prune { get; set; }
        public bool? Centre { get; set; }
    }

    private static readonly Lazy<JObject> Fixture = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery", "ReferenceData",
            "causal_lingam_reference.json");
        return JObject.Parse(File.ReadAllText(path));
    });

    private static readonly Lazy<Case[]> Cases = new(() => Read<Case[]>("cases"));

    private static readonly Lazy<OptionCase[]> OptionCases = new(() => Read<OptionCase[]>("options"));

    private static TValue Read<TValue>(string key) where TValue : class
        => Fixture.Value[key]?.ToObject<TValue>() ?? throw new InvalidDataException($"The fixture has no '{key}'.");

    private static TEnum? Named<TEnum>(string? name) where TEnum : struct
        => name is null ? null : (TEnum)Enum.Parse(typeof(TEnum), name);

    private static (int From, int To)[]? Paths(int[][]? pairs) => pairs?.Select(p => (p[0], p[1])).ToArray();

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

    [Fact(Timeout = 120000)]
    public async Task DirectLingamOptions_GiveTheEffectsOfLingam()
    {
        await Task.Yield();
        var changed = OptionCases.Value.Where(o => Cases.Value[o.Case].Algorithm == "Small" && o.Effects is not null).ToArray();
        Assert.Equal(3, changed.Length);
        foreach (var expected in changed)
        {
            var options = new CausalDiscoveryOptions
            {
                LingamMeasure = Named<LingamMeasure>(expected.Measure),
                RequiredPaths = Paths(expected.Required),
                ForbiddenPaths = Paths(expected.Forbidden),
                ApplyPathsSoftly = expected.Softly,
            };
            var found = new DirectLiNGAMAlgorithm<double>(options)
                .DiscoverStructure(ToMatrix(Cases.Value[expected.Case].Data)).AdjacencyMatrix;
            var effects = expected.Effects ?? throw new InvalidDataException("No effects.");
            for (int target = 0; target < found.Rows; target++)
                for (int source = 0; source < found.Rows; source++)
                    AssertClose(effects[target][source], found[source, target], $"{expected.Measure} {source}->{target}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task VarLingamOptions_GiveTheLaggedEffectsOfLingam()
    {
        await Task.Yield();
        var changed = OptionCases.Value.Where(o => o.Criterion is not null || o.Prune is not null || o.Centre is not null).ToArray();
        Assert.Equal(6, changed.Length);
        foreach (var expected in changed)
        {
            var testCase = Cases.Value[expected.Case];
            var method = new VARLiNGAMAlgorithm<double>(new CausalDiscoveryOptions
            {
                MaxLag = testCase.MaxLag,
                LagSelection = Named<LagSelectionCriterion>(expected.Criterion),
                PruneLaggedEffects = expected.Prune,
                CentreSeries = expected.Centre,
            });
            Assert.Null(method.LaggedGraph);
            method.DiscoverStructure(ToMatrix(testCase.Data), new[] { "a", "b", "c" });
            var lagged = method.LaggedGraph ?? throw new InvalidOperationException("No lagged graph.");
            var effects = expected.Effects ?? throw new InvalidDataException("No effects.");
            string name = $"{expected.Criterion} {expected.Prune} {expected.Centre}";
            Assert.Equal(new[] { "a", "b", "c" }, lagged.FeatureNames);
            Assert.True(effects[0].Length == 3 * (lagged.MaxLag + 1), $"{name}: {lagged.MaxLag} lags.");
            for (int target = 0; target < 3; target++)
            {
                for (int column = 0; column < effects[0].Length; column++)
                {
                    if (column == target) continue;
                    double actual = lagged.GetWeight(column % 3, target, column / 3);
                    Assert.True(Math.Abs(actual - effects[target][column]) <= 1e-9, $"{name}, {column}->{target}: {actual:R}");
                }
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ErrorIndependence_IsThatOfLingam()
    {
        await Task.Yield();
        var expected = Assert.Single(OptionCases.Value, o => o.PValues is not null);
        var pValues = expected.PValues ?? throw new InvalidDataException("No p-values.");
        var data = ToMatrix(Cases.Value[expected.Case].Data);
        var graph = new DirectLiNGAMAlgorithm<double>().DiscoverStructure(data);
        var found = graph.GetErrorIndependencePValues(data);
        for (int i = 0; i < found.Rows; i++)
            for (int j = 0; j < found.Columns; j++)
                Assert.Equal(pValues[i][j], found[i, j], 9);

        Assert.Throws<ArgumentException>(() => { graph.GetErrorIndependencePValues(new Matrix<double>(20, data.Columns + 1)); });
        Assert.Throws<ArgumentException>(() => { graph.GetErrorIndependencePValues(new Matrix<double>(5, data.Columns)); });
        var summary = new VARLiNGAMAlgorithm<double>().DiscoverStructure(data);
        Assert.Throws<InvalidOperationException>(() => { summary.GetErrorIndependencePValues(data); });
        var undirected = new EdgeEndpoint[2, 2];
        undirected[0, 1] = undirected[1, 0] = EdgeEndpoint.Tail;
        var open = new CausalGraph<double>(new Matrix<double>(new double[,] { { 0, 1 }, { 1, 0 } }), new[] { "a", "b" },
            undirected, undirected);
        Assert.Throws<InvalidOperationException>(() => { open.GetErrorIndependencePValues(new Matrix<double>(20, 2)); });
    }

    [Fact(Timeout = 120000)]
    public async Task ContradictoryPaths_Throw()
    {
        await Task.Yield();
        void Rejects((int From, int To)[]? required, (int From, int To)[]? forbidden, bool? softly = null)
            => Assert.Throws<ArgumentException>(() =>
            {
                Method("Direct", new CausalDiscoveryOptions
                {
                    RequiredPaths = required, ForbiddenPaths = forbidden, ApplyPathsSoftly = softly,
                });
            });

        Rejects(new[] { (0, 1), (1, 2), (2, 0) }, null);
        Rejects(new[] { (0, 1) }, new[] { (0, 1) }, true);
        Rejects(new[] { (0, 1), (1, 2) }, new[] { (0, 2) }, true);
        Rejects(new[] { (1, 1) }, null);
        Rejects(null, new[] { (-1, 0) });

        // Each path forbidden in one direction only puts its end first, so these three leave no order.
        var circle = new[] { (0, 1), (1, 2), (2, 0) };
        Rejects(null, circle);
        var data = ToMatrix(Of("Small")[0].Data);
        var guided = Method("Direct", new CausalDiscoveryOptions { ForbiddenPaths = circle, ApplyPathsSoftly = true })
            .DiscoverStructure(data).AdjacencyMatrix;
        foreach (var (from, to) in circle) Assert.Equal(0.0, guided[from, to]);

        // Only the data show that a variable does not exist, and only some methods have these options.
        var tooLarge = Method("Direct", new CausalDiscoveryOptions { RequiredPaths = new[] { (0, 9) } });
        Assert.Throws<ArgumentException>(() => { tooLarge.DiscoverStructure(data); });
        Assert.Throws<ArgumentException>(() => { Method("Ica", new CausalDiscoveryOptions { RequiredPaths = new[] { (0, 1) } }); });
        Assert.Throws<ArgumentException>(() => { Method("Ica", new CausalDiscoveryOptions { LingamMeasure = LingamMeasure.Kernel }); });
        Assert.Throws<ArgumentException>(() => { Method("Direct", new CausalDiscoveryOptions { CentreSeries = false }); });
    }
}
