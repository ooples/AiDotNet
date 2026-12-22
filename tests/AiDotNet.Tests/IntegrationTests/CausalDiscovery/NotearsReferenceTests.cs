using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.CausalDiscovery.TimeSeries;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// The methods that learn a graph by gradients against the authors' code. scripts/reference-fixtures/causal_notears.py
/// writes the data, the settings, the start values and the results.
/// </summary>
public class NotearsReferenceTests
{
    private const double Threshold = 0.3;

    private sealed class Run
    {
        public double[][] Data { get; set; } = Array.Empty<double[]>();
        public double[][] Weights { get; set; } = Array.Empty<double[]>();
        public string Loss { get; set; } = "l2";
        public double Lambda1 { get; set; }
        public double Lambda2 { get; set; }
        public int Basis { get; set; }
        public int Lags { get; set; }
        public int Hidden { get; set; }
        public double[] Start { get; set; } = Array.Empty<double>();
        public double Value { get; set; }
        public double[] Gradient { get; set; } = Array.Empty<double>();
        public int Steps { get; set; }
        public bool EqualVariance { get; set; }
    }

    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery", "ReferenceData", "causal_notears_reference.json"))));

    private static Run Reference(string kind, int index)
        => Fixture.Value[kind]?[index]?.ToObject<Run>() ?? throw new InvalidDataException($"The fixture has no {kind} {index}.");

    private static Matrix<double> Table(double[][] rows)
    {
        var table = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < table.Rows; i++)
            for (int j = 0; j < table.Columns; j++) table[i, j] = rows[i][j];
        return table;
    }

    /// <summary>The edges are those of the reference above the threshold, with its weights.</summary>
    private static void AssertSameEdges(double[][] expected, Matrix<double> actual, double tolerance)
    {
        Assert.Contains(expected, row => row.Any(w => Math.Abs(w) >= Threshold));
        for (int i = 0; i < actual.Rows; i++)
        {
            for (int j = 0; j < actual.Columns; j++)
            {
                double weight = Math.Abs(expected[i][j]) >= Threshold ? expected[i][j] : 0;
                Assert.InRange(actual[i, j], weight - tolerance, weight + tolerance);
            }
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task Linear_FindsTheWeightsOfTheAuthorsCode(int index)
    {
        await Task.Yield();
        var run = Reference("linear", index);
        var method = new NOTEARSLinear<double>(new CausalDiscoveryOptions { LossType = run.Loss, SparsityPenalty = run.Lambda1 });
        AssertSameEdges(run.Weights, method.DiscoverStructure(Table(run.Data)).AdjacencyMatrix, 1e-3);
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task Sobolev_FindsTheWeightsOfTheAuthorsCode(int index)
    {
        await Task.Yield();
        var run = Reference("sobolev", index);
        var method = new NOTEARSSobolev<double>(new CausalDiscoveryOptions
        {
            HiddenUnits = run.Basis,
            SparsityPenalty = run.Lambda1,
            SobolevWeight = run.Lambda2,
        });
        AssertSameEdges(run.Weights, method.DiscoverStructure(Table(run.Data)).AdjacencyMatrix, 1e-2);
    }

    [Theory(Timeout = 300000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task Networks_FollowTheAuthorsCodeFromTheSameStart(int index)
    {
        await Task.Yield();
        var run = Reference("networks", index);
        int n = run.Data.Length, d = run.Data[0].Length;
        var x = run.Data.SelectMany(row => row).ToArray();
        for (int j = 0; j < d && run.Lags > 0; j++)
        {
            double mean = run.Data.Average(row => row[j]);
            double scale = Math.Sqrt(run.Data.Average(row => (row[j] - mean) * (row[j] - mean)));
            for (int i = 0; i < n; i++) x[(i * d) + j] = (x[(i * d) + j] - mean) / scale;
        }

        var model = new NotearsNetworkModel(x, n, d, run.Lags, run.Hidden, new Random(1))
        {
            Lambda1 = run.Lambda1,
            Lambda2 = run.Lambda2,
        };
        Assert.Equal(run.Start.Length, model.Parameters.Length);
        var gradient = new double[run.Start.Length];
        Assert.InRange(model.Lagrangian(run.Start, gradient, 3, 0.7) / run.Value, 1 - 1e-10, 1 + 1e-10);
        double largest = run.Gradient.Max(g => Math.Abs(g));
        for (int k = 0; k < gradient.Length; k++)
            Assert.InRange(gradient[k] - run.Gradient[k], -1e-10 * largest, 1e-10 * largest);

        Array.Copy(run.Start, model.Parameters, run.Start.Length);
        model.Solve();
        Assert.InRange(model.Acyclicity, 0, 1e-8);
        for (int step = 0; step <= run.Lags; step++)
        {
            var norms = model.WeightNorms(run.Lags - step);
            for (int k = 0; k < norms.Length; k++)
            {
                double expected = run.Weights[(step * d) + (k / d)][k % d];
                Assert.Equal(expected >= Threshold, norms[k] >= Threshold);
                Assert.InRange(norms[k], expected - 0.02, expected + 0.02);
            }
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task Golem_FindsTheWeightsOfTheAuthorsCode(int index)
    {
        await Task.Yield();
        var run = Reference("golem", index);
        var method = new GOLEMAlgorithm<double>(new CausalDiscoveryOptions { MaxIterations = run.Steps }, run.EqualVariance);
        AssertSameEdges(run.Weights, method.DiscoverStructure(Table(run.Data)).AdjacencyMatrix, 1e-3);
    }

    [Fact(Timeout = 120000)]
    public async Task NtsNotears_ReportsEachLagAndTheOwnPast()
    {
        await Task.Yield();
        var data = Table(Reference("networks", 2).Data);
        var method = new NTSNOTEARSAlgorithm<double>(new CausalDiscoveryOptions { MaxLag = 1, HiddenUnits = 5 });
        var summary = method.DiscoverStructure(data);
        var graph = method.LaggedGraph ?? throw new InvalidOperationException("The run left no lagged graph.");

        // X0(t-1) -> X0(t), X0(t-1) -> X1(t), and X1(t) -> X2(t) without a delay.
        Assert.True(graph.GetWeight(0, 0, 1) > Threshold);
        Assert.True(graph.GetWeight(0, 1, 1) > Threshold);
        Assert.True(graph.GetWeight(1, 2, 0) > Threshold);
        Assert.Equal(0, graph.GetWeight(2, 1, 0));
        Assert.True(summary.AdjacencyMatrix[0, 1] > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ConstantColumn_GetsNoEdge()
    {
        await Task.Yield();
        var data = Table(Reference("sobolev", 0).Data);
        for (int i = 0; i < data.Rows; i++) data[i, 2] = 5;
        foreach (var method in new CausalDiscoveryBase<double>[]
        {
            new NOTEARSLinear<double>(),
            new NOTEARSNonlinear<double>(new CausalDiscoveryOptions { HiddenUnits = 4 }),
            new NTSNOTEARSAlgorithm<double>(new CausalDiscoveryOptions { HiddenUnits = 4, MaxLag = 1 }),
        })
        {
            var graph = method.DiscoverStructure(data).AdjacencyMatrix;
            for (int j = 0; j < data.Columns; j++)
            {
                Assert.Equal(0, graph[2, j]);
                Assert.Equal(0, graph[j, 2]);
            }
        }

        Assert.Throws<InvalidOperationException>(
            () => new GOLEMAlgorithm<double>(new CausalDiscoveryOptions { MaxIterations = 100 }, false).DiscoverStructure(data));
    }

    [Fact]
    public void ImpossibleSettings_Throw()
    {
        Assert.Throws<ArgumentException>(() => new NOTEARSLinear<double>(new CausalDiscoveryOptions { MaxPenalty = 1 }));
        Assert.Throws<ArgumentException>(() => new NOTEARSNonlinear<double>(new CausalDiscoveryOptions { HiddenUnits = 0 }));
        Assert.Throws<ArgumentException>(() => new NOTEARSNonlinear<double>(new CausalDiscoveryOptions { WeightDecay = -1 }));
        Assert.Throws<ArgumentException>(() => new NOTEARSNonlinear<double>(new CausalDiscoveryOptions { LossType = "logistic" }));
        Assert.Throws<ArgumentException>(() => new NOTEARSSobolev<double>(new CausalDiscoveryOptions { SobolevWeight = double.NaN }));
        Assert.Throws<ArgumentException>(() => new NOTEARSSobolev<double>(new CausalDiscoveryOptions { LossType = "poisson" }));
        Assert.Throws<ArgumentException>(() => new GOLEMAlgorithm<double>(new CausalDiscoveryOptions { LearningRate = 0 }));
        Assert.Throws<ArgumentException>(() => new NTSNOTEARSAlgorithm<double>(new CausalDiscoveryOptions { MaxIterations = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => new NOTEARSLinear<double>(new CausalDiscoveryOptions { SparsityPenalty = double.NaN }));
        Assert.Throws<ArgumentException>(
            () => new NOTEARSLinear<double>(new CausalDiscoveryOptions { LossType = "logistic" })
                .DiscoverStructure(Table(Reference("linear", 0).Data)));
    }

    /// <summary>The Rosenbrock function with the first variable at most 0.5; its minimum there is (0.5, 0.25).</summary>
    [Fact]
    public void Minimizer_StopsAtABound()
    {
        var minimizer = new LbfgsbMinimizer(
            (x, gradient) =>
            {
                double miss = x[1] - (x[0] * x[0]);
                gradient[0] = (-400 * x[0] * miss) - (2 * (1 - x[0]));
                gradient[1] = 200 * miss;
                return (100 * miss * miss) + ((1 - x[0]) * (1 - x[0]));
            },
            new[] { double.NegativeInfinity, double.NegativeInfinity },
            new[] { 0.5, double.PositiveInfinity });
        var point = new[] { -1.2, 1.0 };
        Assert.Equal(0.25, minimizer.Minimize(point), 8);
        Assert.Equal(0.5, point[0]);
        Assert.Equal(0.25, point[1], 5);
    }
}
