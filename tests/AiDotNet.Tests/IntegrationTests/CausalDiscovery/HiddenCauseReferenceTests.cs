using System;
using System.Collections.Generic;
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
/// RCD and CAM-UV against the package lingam. scripts/reference-fixtures/causal_hidden_causes.py writes the data, the
/// settings that differ from the defaults, and the graphs that lingam finds.
/// </summary>
public class HiddenCauseReferenceTests
{
    private sealed class Case
    {
        public string Method { get; set; } = "";
        public JObject Options { get; set; } = new();
        public double[][] Data { get; set; } = Array.Empty<double[]>();
        public int[][] Edges { get; set; } = Array.Empty<int[]>();
        public int[][] Confounded { get; set; } = Array.Empty<int[]>();
        public double[][]? Effects { get; set; }

        public string Name => $"{Method} {Options.ToString(Newtonsoft.Json.Formatting.None)}";
    }

    private static readonly Lazy<Case[]> Cases = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery", "ReferenceData",
            "causal_hidden_causes_reference.json");
        return JObject.Parse(File.ReadAllText(path))["cases"]?.ToObject<Case[]>()
            ?? throw new InvalidDataException("The fixture has no cases.");
    });

    private static CausalDiscoveryBase<double> Method(string name, CausalDiscoveryOptions? options = null) => name switch
    {
        "RCD" => new RCDAlgorithm<double>(options),
        "CAMUV" => new CAMUVAlgorithm<double>(options),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static CausalDiscoveryOptions OptionsOf(JObject changed)
    {
        var options = new CausalDiscoveryOptions();
        foreach (var setting in changed.Properties())
        {
            switch (setting.Name)
            {
                case "MaxExplanatoryVariables": options.MaxExplanatoryVariables = (int)setting.Value; break;
                case "CorrelationLevel": options.CorrelationLevel = (double)setting.Value; break;
                case "NonGaussianityLevel": options.NonGaussianityLevel = (double)setting.Value; break;
                case "SignificanceLevel": options.SignificanceLevel = (double)setting.Value; break;
                case "FCorrelationLimit": options.FCorrelationLimit = (double)setting.Value; break;
                case "MaximizeResidualIndependence": options.MaximizeResidualIndependence = (bool)setting.Value; break;
                case "KernelWidth": options.KernelWidth = setting.Value.ToObject<KernelWidthRule>(); break;
                case "ResidualIndependence":
                    options.ResidualIndependence = setting.Value.ToObject<ResidualIndependenceMeasure>();
                    break;
                case "ForbiddenEdges":
                    options.ForbiddenEdges = (setting.Value.ToObject<int[][]>() ?? Array.Empty<int[]>()).Select(e => (e[0], e[1])).ToArray();
                    break;
                default: throw new InvalidDataException($"Unknown option {setting.Name}.");
            }
        }

        // The copy that a builder makes must keep every option.
        return new CausalDiscoveryOptions(options);
    }

    private static Matrix<double> ToMatrix(double[][] rows)
    {
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < rows[0].Length; j++) matrix[i, j] = rows[i][j];
        return matrix;
    }

    private static string EdgesOf(CausalGraph<double> graph, int variables)
    {
        var found = new List<string>();
        for (int i = 0; i < variables; i++)
        {
            for (int j = 0; j < variables; j++)
            {
                var ends = graph.GetEndpoints(i, j);
                if (ends == (EdgeEndpoint.Tail, EdgeEndpoint.Arrow)) found.Add($"{i} -> {j}");
                else if (i < j && ends == (EdgeEndpoint.Arrow, EdgeEndpoint.Arrow)) found.Add($"{i} <-> {j}");
            }
        }

        return string.Join(", ", found.OrderBy(e => e, StringComparer.Ordinal));
    }

    private static string EdgesOf(Case testCase)
        => string.Join(", ", testCase.Edges.Select(e => $"{e[0]} -> {e[1]}")
            .Concat(testCase.Confounded.Select(e => $"{e[0]} <-> {e[1]}")).OrderBy(e => e, StringComparer.Ordinal));

    [Theory(Timeout = 120000)]
    [InlineData("RCD", 13)]
    [InlineData("CAMUV", 8)]
    public async Task Graphs_AreThoseOfLingam(string method, int count)
    {
        await Task.Yield();
        var cases = Cases.Value.Where(c => c.Method == method).ToArray();
        Assert.Equal(count, cases.Length);
        foreach (var testCase in cases)
        {
            int d = testCase.Data[0].Length;
            var graph = Method(method, OptionsOf(testCase.Options)).DiscoverStructure(ToMatrix(testCase.Data));
            Assert.Equal($"{testCase.Name}: {EdgesOf(testCase)}", $"{testCase.Name}: {EdgesOf(graph, d)}");
            if (testCase.Effects is not { } effects) continue;
            foreach (var edge in testCase.Edges)
            {
                double expected = effects[edge[1]][edge[0]], actual = graph.AdjacencyMatrix[edge[0], edge[1]];
                Assert.True(Math.Abs(actual - expected) <= 1e-9 * Math.Abs(expected),
                    $"{testCase.Name} {edge[0]} -> {edge[1]}: {actual:R} instead of {expected:R}.");
            }
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("RCD")]
    [InlineData("CAMUV")]
    public async Task ConstantColumn_StaysWithoutEdges(string method)
    {
        await Task.Yield();
        var testCase = Cases.Value.First(c => c.Method == method);
        var data = ToMatrix(testCase.Data.Select(row => row.Concat(new[] { 0.1 }).ToArray()).ToArray());
        Assert.Equal(EdgesOf(testCase), EdgesOf(Method(method).DiscoverStructure(data), data.Columns));
    }

    [Theory(Timeout = 120000)]
    [InlineData("RCD")]
    [InlineData("CAMUV")]
    public async Task IndependentVariables_GiveAnEmptyGraph(string method)
    {
        await Task.Yield();
        // Shifted low-discrepancy sequences: uniform columns without any relation.
        var data = new Matrix<double>(150, 3);
        double[] steps = { Math.Sqrt(2), Math.Sqrt(3), Math.Sqrt(5) };
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++) data[i, j] = 7 + ((i * steps[j]) % 1.0);
        Assert.Equal(0, Method(method).DiscoverStructure(data).EdgeCount);
    }

    [Theory(Timeout = 120000)]
    [InlineData("RCD")]
    [InlineData("CAMUV")]
    public async Task EdgeThreshold_DropsWeakStandardizedEffects(string method)
    {
        await Task.Yield();
        var data = ToMatrix(Cases.Value.First(c => c.Method == method).Data);
        Assert.NotEqual(0, Method(method).DiscoverStructure(data).EdgeCount);
        var none = Method(method, new CausalDiscoveryOptions { EdgeThreshold = 100 }).DiscoverStructure(data);
        Assert.Equal(0, none.EdgeCount);
        Assert.Equal("", EdgesOf(none, data.Columns));
        Assert.Throws<ArgumentException>(() => { Method(method, new CausalDiscoveryOptions { EdgeThreshold = -1 }); });
    }

    [Theory(Timeout = 120000)]
    [InlineData("RCD")]
    [InlineData("CAMUV")]
    public async Task ImpossibleOrIneffectiveOptions_Throw(string method)
    {
        await Task.Yield();
        void Rejects(CausalDiscoveryOptions options)
            => Assert.ThrowsAny<ArgumentException>(() => { Method(method, options); });

        Rejects(new CausalDiscoveryOptions { MaxExplanatoryVariables = 0 });
        Rejects(new CausalDiscoveryOptions { SignificanceLevel = 0 });
        Rejects(new CausalDiscoveryOptions { SignificanceLevel = double.NaN });
        Rejects(new CausalDiscoveryOptions { FCorrelationLimit = 0.4 });
        Rejects(new CausalDiscoveryOptions { ResidualIndependence = ResidualIndependenceMeasure.FCorrelation, SignificanceLevel = 0.1 });
        Rejects(new CausalDiscoveryOptions { ResidualIndependence = ResidualIndependenceMeasure.FCorrelation, FCorrelationLimit = 2 });
        Rejects(new CausalDiscoveryOptions { ResidualIndependence = (ResidualIndependenceMeasure)7 });
        if (method == "RCD")
        {
            Rejects(new CausalDiscoveryOptions { CorrelationLevel = 1 });
            Rejects(new CausalDiscoveryOptions { NonGaussianityLevel = -0.1 });
            Rejects(new CausalDiscoveryOptions { KernelWidth = (KernelWidthRule)9 });
            Rejects(new CausalDiscoveryOptions { ResidualIndependence = ResidualIndependenceMeasure.FCorrelation, KernelWidth = KernelWidthRule.Scott });
            Rejects(new CausalDiscoveryOptions { MaximizeResidualIndependence = true, MaxExplanatoryVariables = 1 });
            Rejects(new CausalDiscoveryOptions { ForbiddenEdges = new[] { (0, 1) } });
        }
        else
        {
            Rejects(new CausalDiscoveryOptions { CorrelationLevel = 0.05 });
            Rejects(new CausalDiscoveryOptions { NonGaussianityLevel = 0.05 });
            Rejects(new CausalDiscoveryOptions { KernelWidth = KernelWidthRule.Scott });
            Rejects(new CausalDiscoveryOptions { MaximizeResidualIndependence = true });
            var tooLarge = Method(method, new CausalDiscoveryOptions { ForbiddenEdges = new[] { (0, 9) } });
            Assert.Throws<ArgumentException>(() => { tooLarge.DiscoverStructure(new Matrix<double>(20, 3)); });
        }

        Assert.Throws<ArgumentException>(() => { Method(method).DiscoverStructure(new Matrix<double>(5, 3)); });
        Assert.ThrowsAny<ArgumentException>(() =>
        {
            _ = new DirectLiNGAMAlgorithm<double>(new CausalDiscoveryOptions { MaxExplanatoryVariables = 3 });
        });
    }
}
