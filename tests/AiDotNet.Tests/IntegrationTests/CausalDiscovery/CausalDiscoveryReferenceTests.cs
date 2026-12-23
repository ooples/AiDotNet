using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.ConstraintBased;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.CausalDiscovery.ScoreBased;
using AiDotNet.CausalDiscovery.TimeSeries;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// PC, FCI and GES against causal-learn and PCMCI against tigramite, on the data and results in
/// ReferenceData/causal_discovery_reference.json (scripts/reference-fixtures/causal_discovery.py), and the behaviour
/// every method shares: signed effects, nothing found on unrelated data, clear errors on unusable input.
/// </summary>
public class CausalDiscoveryReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery", "ReferenceData",
        "causal_discovery_reference.json"))));

    private static JToken Item(JToken token, object key)
        => token[key] ?? throw new InvalidDataException($"The fixture has no '{key}'.");

    private static Matrix<double> Data(JToken testCase)
    {
        var rows = Item(testCase, "data").ToObject<double[][]>() ?? throw new InvalidDataException("No data.");
        var data = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++)
                data[i, j] = rows[i][j];
        return data;
    }

    private static double Gaussian(Random rng)
        => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());

    /// <summary>X -&gt; Y with effect -2 and X -&gt; Z with effect 0.5, plus the collider W = Y + Z; non-zero means.</summary>
    private static Matrix<double> SignedModel(int samples)
    {
        var rng = new Random(5);
        var data = new Matrix<double>(samples, 4);
        for (int i = 0; i < samples; i++)
        {
            double x = 10 + Gaussian(rng);
            double y = 4 - 2 * x + Gaussian(rng);
            double z = 0.5 * x + Gaussian(rng);
            data[i, 0] = x;
            data[i, 1] = y;
            data[i, 2] = z;
            data[i, 3] = y + z + Gaussian(rng);
        }

        return data;
    }

    // FCI and causal-learn 0.1.4.8 differ on 6 of 200 random linear models with 0 to 2 hidden variables, compared with a
    // Python port of FCIAlgorithm. What was established about each (generator seed, samples x variables):
    //  13 (1000 x 5), 82 (1000 x 6): causal-learn keeps an edge that a tested set separates. Its search over Possible-D-SEP
    //      reads each candidate set after its generator has overwritten it with the next one, and so skips the first set
    //      of every size. With that list copied it gives AiDotNet's graph.
    //  51 (200 x 7), 107 (5000 x 7), 159 (200 x 7): same edges, different marks. causal-learn's marks depend on the order
    //      of the columns (3, 4 and 3 graphs in 12 random orders). AiDotNet gives one graph in all 12, which is also
    //      causal-learn's in some of them.
    //  91 (1000 x 7): same edges, one different mark. Here AiDotNet's graph depends on the column order (two graphs, 6
    //      orders each) and causal-learn's does not. Two discriminating paths end in the same edge, and rule R4 follows the
    //      one it finds first. The true graph doesn't have that edge, so neither result is shown right.
    // With exact independences instead of tests, on 400 random models, AiDotNet's marks are all correct and causal-learn's
    // are wrong in 2 graphs.
    [Theory(Timeout = 120000)]
    [InlineData("PC")]
    [InlineData("FCI")]
    [InlineData("GES")]
    public async Task Graph_EqualsCausalLearn(string algorithm)
    {
        await Task.Yield();
        var cases = Item(Fixture.Value, "graphs").Where(c => (string?)c["algorithm"] == algorithm).ToList();
        Assert.Equal(4, cases.Count);
        for (int k = 0; k < cases.Count; k++)
        {
            var options = new CausalDiscoveryOptions { SignificanceLevel = (double?)cases[k]["alpha"] };
            CausalDiscoveryBase<double> method = algorithm switch
            {
                "PC" => new PCAlgorithm<double>(options),
                "FCI" => new FCIAlgorithm<double>(options),
                _ => new GESAlgorithm<double>(options),
            };
            var graph = method.DiscoverStructure(Data(cases[k]));

            var marks = Item(cases[k], "marks").ToObject<int[][]>() ?? throw new InvalidDataException("No marks.");
            var endpoints = new[] { EdgeEndpoint.None, EdgeEndpoint.Tail, EdgeEndpoint.Arrow, EdgeEndpoint.Circle };
            for (int i = 0; i < marks.Length; i++)
            {
                for (int j = i + 1; j < marks.Length; j++)
                {
                    // A directed edge is stored from its cause only.
                    var (from, to) = marks[i][j] == 1 && marks[j][i] == 2 ? (j, i) : (i, j);
                    var expected = (endpoints[marks[to][from]], endpoints[marks[from][to]]);
                    Assert.True(expected == graph.GetEndpoints(from, to),
                        $"{algorithm} case {k}, edge {from}-{to}: {graph.GetEndpoints(from, to)}, reference {expected}");
                }
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Pcmci_EqualsTigramite()
    {
        await Task.Yield();
        foreach (var testCase in Item(Fixture.Value, "lagged"))
        {
            int maxLag = (int)Item(testCase, "maxLag");
            var method = new PCMCIAlgorithm<double>(new CausalDiscoveryOptions
            {
                MaxLag = maxLag,
                SignificanceLevel = (double)Item(testCase, "alpha"),
                ConditionSelectionAlpha = (double?)testCase["selectionAlpha"],
                MinLag = (int?)testCase["minLag"],
                FalseDiscoveryRateMethod = (string?)testCase["correction"] is { } correction
                    ? (FalseDiscoveryRateMethod)Enum.Parse(typeof(FalseDiscoveryRateMethod), correction)
                    : null,
            });
            method.DiscoverStructure(Data(testCase));
            var lagged = method.LaggedGraph ?? throw new InvalidOperationException("No lagged graph.");

            var graph = Item(testCase, "graph").ToObject<string[][][]>() ?? throw new InvalidDataException("No graph.");
            var values = Item(testCase, "values").ToObject<double[][][]>() ?? throw new InvalidDataException("No values.");
            var pValues = Item(testCase, "pValues").ToObject<double[][][]>() ?? throw new InvalidDataException("No p.");
            for (int i = 0; i < graph.Length; i++)
            {
                for (int j = 0; j < graph.Length; j++)
                {
                    for (int lag = 0; lag <= maxLag; lag++)
                    {
                        if (lag == 0 && i == j) continue;
                        var expected = graph[i][j][lag] switch
                        {
                            "" => (EdgeEndpoint.None, EdgeEndpoint.None),
                            "-->" => (EdgeEndpoint.Tail, EdgeEndpoint.Arrow),
                            "o-o" => (EdgeEndpoint.Circle, EdgeEndpoint.Circle),
                            var other => throw new InvalidDataException(other),
                        };
                        Assert.Equal(expected, lagged.GetEndpoints(i, j, lag));
                        if (graph[i][j][lag].Length == 0) continue;
                        Assert.Equal(values[i][j][lag], lagged.GetWeight(i, j, lag), 9);
                        Assert.Equal(pValues[i][j][lag], lagged.GetPValue(i, j, lag) ?? double.NaN, 9);
                    }
                }
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Weights_AreSignedEffects_AndDoShiftsTheTarget()
    {
        await Task.Yield();
        var data = SignedModel(4000);
        var graph = new HillClimbingAlgorithm<double>().DiscoverStructure(data);
        foreach (var (from, to, effect) in new[] { (0, 1, -2.0), (0, 2, 0.5) })
        {
            // The direction within the equivalence class is not identified; the regression slope of either direction is.
            bool forward = graph.AdjacencyMatrix[from, to] != 0;
            Assert.True(forward || graph.AdjacencyMatrix[to, from] != 0);
            if (forward) Assert.InRange(graph.AdjacencyMatrix[from, to], effect - 0.1, effect + 0.1);
            else Assert.Equal(Math.Sign(effect), Math.Sign(graph.AdjacencyMatrix[to, from]));
        }

        var known = new CausalGraph<double>(new Matrix<double>(new double[,] { { 0, -2 }, { 0, 0 } }), ["X", "Y"]);
        var pair = new Matrix<double>(data.Rows, 2);
        for (int i = 0; i < data.Rows; i++)
        {
            pair[i, 0] = data[i, 0];
            pair[i, 1] = data[i, 1];
        }

        double low = known.ComputeInterventionalDistribution(0, 10.0, 1, pair).Samples.Average();
        double high = known.ComputeInterventionalDistribution(0, 11.0, 1, pair).Samples.Average();
        Assert.Equal(-2.0, high - low, 6);
        Assert.Equal(-16.0, low, 1);
    }

    [Theory(Timeout = 120000)]
    [InlineData(CausalDiscoveryAlgorithmType.PC)]
    [InlineData(CausalDiscoveryAlgorithmType.FCI)]
    [InlineData(CausalDiscoveryAlgorithmType.GES)]
    [InlineData(CausalDiscoveryAlgorithmType.NOTEARSLinear)]
    [InlineData(CausalDiscoveryAlgorithmType.DAGMALinear)]
    [InlineData(CausalDiscoveryAlgorithmType.MCSL)]
    [InlineData(CausalDiscoveryAlgorithmType.VARLiNGAM)]
    [InlineData(CausalDiscoveryAlgorithmType.DYNOTEARS)]
    public async Task UnrelatedColumns_GiveAnEmptyGraph(CausalDiscoveryAlgorithmType type)
    {
        await Task.Yield();

        // Orthogonal cosines with different means and scales: every sample correlation is 0 up to rounding.
        int n = 256;
        var data = new Matrix<double>(n, 3);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 3; j++)
                data[i, j] = 5 * j + (1 + 0.1 * j) * Math.Cos(2 * Math.PI * (17 + 30 * j) * i / n);

        var method = CausalDiscoveryAlgorithmFactory<double>.Create(type, new CausalDiscoveryOptions());
        var graph = method.DiscoverStructure(data);
        Assert.Equal(0, graph.EdgeCount);
    }

    [Theory(Timeout = 120000)]
    [InlineData(CausalDiscoveryAlgorithmType.PC)]
    [InlineData(CausalDiscoveryAlgorithmType.FCI)]
    [InlineData(CausalDiscoveryAlgorithmType.GES)]
    [InlineData(CausalDiscoveryAlgorithmType.PCMCI)]
    public async Task ConstantColumn_HasNoEdges_AndNonFiniteDataThrows(CausalDiscoveryAlgorithmType type)
    {
        await Task.Yield();
        var data = SignedModel(300);
        for (int i = 0; i < data.Rows; i++) data[i, 3] = 7;
        var graph = CausalDiscoveryAlgorithmFactory<double>.Create(type, new CausalDiscoveryOptions()).DiscoverStructure(data);
        for (int j = 0; j < 3; j++)
        {
            Assert.Equal(0.0, graph.AdjacencyMatrix[j, 3]);
            Assert.Equal(0.0, graph.AdjacencyMatrix[3, j]);
        }

        foreach (double bad in new[] { double.NaN, double.PositiveInfinity })
        {
            data[5, 1] = bad;
            var method = CausalDiscoveryAlgorithmFactory<double>.Create(type, new CausalDiscoveryOptions());
            Assert.Throws<ArgumentException>(() => method.DiscoverStructure(data));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Pc_MaxConditioningSetSizeZero_KeepsMarginallyDependentPairs()
    {
        await Task.Yield();

        // X1 <- X0 -> X2: only conditioning on X0 removes X1 - X2.
        var rng = new Random(9);
        var data = new Matrix<double>(1000, 3);
        for (int i = 0; i < data.Rows; i++)
        {
            data[i, 0] = Gaussian(rng);
            data[i, 1] = data[i, 0] + 0.5 * Gaussian(rng);
            data[i, 2] = data[i, 0] + 0.5 * Gaussian(rng);
        }

        var options = new CausalDiscoveryOptions { SignificanceLevel = 1e-4 };
        var full = new PCAlgorithm<double>(options).DiscoverStructure(data);
        options.MaxConditioningSetSize = 0;
        var marginal = new PCAlgorithm<double>(options).DiscoverStructure(data);
        Assert.Equal(EdgeEndpoint.None, full.GetEndpoints(1, 2).AtFrom);
        Assert.NotEqual(EdgeEndpoint.None, marginal.GetEndpoints(1, 2).AtFrom);
    }

    /// <summary>
    /// The graph x -> a, a -> c, a &lt;- L1 -> b, b &lt;- L2 -> c with L1 and L2 hidden, worked out by hand. The only
    /// independences are x _|_ b and x _|_ c given a. So a is a collider on x - a - b (R0); it is none on x - a - c, which
    /// gives a -> c (R1); and b *-> a -> c gives b *-> c (R2). The path x, a, b, c of 3 edges is then discriminating for b,
    /// and b isn't in the set that separates x and c, so rule R4 puts arrowheads at b on both its edges. Without R4 they
    /// stay circles.
    /// </summary>
    [Theory]
    [InlineData(null, EdgeEndpoint.Arrow)]
    [InlineData(3, EdgeEndpoint.Arrow)]
    [InlineData(2, EdgeEndpoint.Circle)]
    public void MaxPathLength_LimitsTheDiscriminatingPathInEdges(int? limit, EdgeEndpoint atB)
    {
        // Cosines over a full period grid are exactly uncorrelated, so the independences hold to rounding.
        const int rows = 2000;
        double Source(int k, int row) => Math.Cos(Math.PI * k * (2 * row + 1) / (2.0 * rows));
        var data = new Matrix<double>(rows, 4);
        for (int i = 0; i < rows; i++)
        {
            double hidden1 = Source(1, i), hidden2 = Source(2, i);
            double x = Source(3, i);
            double a = x + hidden1 + Source(4, i);
            data[i, 0] = x;
            data[i, 1] = a;
            data[i, 2] = (2 * hidden1) + hidden2 + Source(5, i);
            data[i, 3] = a + (2 * hidden2) + Source(6, i);
        }

        var graph = new FCIAlgorithm<double>(new CausalDiscoveryOptions { MaxPathLength = limit }).DiscoverStructure(data);

        void AssertEdge(int from, int to, EdgeEndpoint atFrom, EdgeEndpoint atTo)
        {
            var edge = graph.GetEndpoints(from, to);
            Assert.Equal((atFrom, atTo), (edge.AtFrom, edge.AtTo));
        }

        AssertEdge(0, 1, EdgeEndpoint.Circle, EdgeEndpoint.Arrow);
        AssertEdge(1, 3, EdgeEndpoint.Tail, EdgeEndpoint.Arrow);
        AssertEdge(1, 2, EdgeEndpoint.Arrow, atB);
        AssertEdge(2, 3, atB, EdgeEndpoint.Arrow);
        AssertEdge(0, 2, EdgeEndpoint.None, EdgeEndpoint.None);
        AssertEdge(0, 3, EdgeEndpoint.None, EdgeEndpoint.None);
    }

    [Fact]
    public void InvalidOptions_Throw()
    {
        Assert.ThrowsAny<ArgumentException>(() => new PCAlgorithm<double>(new CausalDiscoveryOptions { SignificanceLevel = 1.5 }));
        Assert.ThrowsAny<ArgumentException>(() => new FCIAlgorithm<double>(new CausalDiscoveryOptions { MaxConditioningSetSize = -1 }));
        Assert.ThrowsAny<ArgumentException>(() => new PCMCIAlgorithm<double>(new CausalDiscoveryOptions { SignificanceLevel = 0 }));
    }

    [Theory]
    [InlineData(nameof(CausalDiscoveryOptions.ConditionSelectionAlpha), CausalDiscoveryAlgorithmType.PCMCI)]
    [InlineData(nameof(CausalDiscoveryOptions.MinLag), CausalDiscoveryAlgorithmType.PCMCI)]
    [InlineData(nameof(CausalDiscoveryOptions.FalseDiscoveryRateMethod), CausalDiscoveryAlgorithmType.PCMCI, CausalDiscoveryAlgorithmType.GrangerCausality, CausalDiscoveryAlgorithmType.CCM)]
    [InlineData(nameof(CausalDiscoveryOptions.EmbeddingDimension), CausalDiscoveryAlgorithmType.CCM)]
    [InlineData(nameof(CausalDiscoveryOptions.CrossMapSamples), CausalDiscoveryAlgorithmType.CCM)]
    [InlineData(nameof(CausalDiscoveryOptions.ConditionOnOtherSeries), CausalDiscoveryAlgorithmType.GrangerCausality)]
    [InlineData(nameof(CausalDiscoveryOptions.MaxPathLength), CausalDiscoveryAlgorithmType.FCI)]
    [InlineData(nameof(CausalDiscoveryOptions.WeightDecay), CausalDiscoveryAlgorithmType.DAGMANonlinear,
        CausalDiscoveryAlgorithmType.NOTEARSNonlinear, CausalDiscoveryAlgorithmType.NTSNOTEARS)]
    [InlineData(nameof(CausalDiscoveryOptions.LaggedSparsityPenalty), CausalDiscoveryAlgorithmType.DYNOTEARS)]
    [InlineData(nameof(CausalDiscoveryOptions.RisingConceptStart), CausalDiscoveryAlgorithmType.CausalVAE)]
    [InlineData(nameof(CausalDiscoveryOptions.CentreSeries), CausalDiscoveryAlgorithmType.VARLiNGAM,
        CausalDiscoveryAlgorithmType.DYNOTEARS)]
    [InlineData(nameof(CausalDiscoveryOptions.SeriesLengths), CausalDiscoveryAlgorithmType.PCMCI,
        CausalDiscoveryAlgorithmType.GrangerCausality, CausalDiscoveryAlgorithmType.CCM,
        CausalDiscoveryAlgorithmType.VARLiNGAM, CausalDiscoveryAlgorithmType.DYNOTEARS, CausalDiscoveryAlgorithmType.NTSNOTEARS)]
    public void OptionOfSomeMethods_ThrowsForEveryOther(string option, params CausalDiscoveryAlgorithmType[] owners)
    {
        var options = new CausalDiscoveryOptions();
        switch (option)
        {
            case nameof(CausalDiscoveryOptions.ConditionSelectionAlpha): options.ConditionSelectionAlpha = 0.1; break;
            case nameof(CausalDiscoveryOptions.MinLag): options.MinLag = 1; break;
            case nameof(CausalDiscoveryOptions.FalseDiscoveryRateMethod):
                options.FalseDiscoveryRateMethod = FalseDiscoveryRateMethod.BenjaminiHochberg;
                break;
            case nameof(CausalDiscoveryOptions.MaxPathLength): options.MaxPathLength = 5; break;
            case nameof(CausalDiscoveryOptions.LaggedSparsityPenalty): options.LaggedSparsityPenalty = 0.1; break;
            case nameof(CausalDiscoveryOptions.RisingConceptStart): options.RisingConceptStart = true; break;
            case nameof(CausalDiscoveryOptions.CentreSeries): options.CentreSeries = false; break;
            case nameof(CausalDiscoveryOptions.SeriesLengths): options.SeriesLengths = new[] { 50, 50 }; break;
            case nameof(CausalDiscoveryOptions.ConditionOnOtherSeries): options.ConditionOnOtherSeries = true; break;
            case nameof(CausalDiscoveryOptions.EmbeddingDimension): options.EmbeddingDimension = 2; break;
            case nameof(CausalDiscoveryOptions.CrossMapSamples): options.CrossMapSamples = 50; break;
            default: options.WeightDecay = 0.1; break;
        }

        foreach (var type in CausalDiscoveryAlgorithmFactory<double>.GetAvailableAlgorithms())
        {
            if (owners.Contains(type))
            {
                Assert.NotNull(CausalDiscoveryAlgorithmFactory<double>.Create(type, options));
                continue;
            }

            var error = Assert.Throws<ArgumentException>(() => CausalDiscoveryAlgorithmFactory<double>.Create(type, options));
            Assert.Contains(option, error.Message);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task DagmaNonlinear_EqualsTheReferenceFromTheSameStart(int run)
    {
        await Task.Yield();
        var fixture = JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "IntegrationTests",
            "CausalDiscovery", "ReferenceData", "dagma_nonlinear_reference.json")));
        var reference = Item(Item(fixture, "runs"), run);
        var method = new DAGMANonlinear<double>(new CausalDiscoveryOptions
        {
            LearningRate = (double)Item(reference, "learningRate"),
            MaxIterations = (int)Item(reference, "iterations"),
            SparsityPenalty = (double)Item(reference, "lambda1"),
            WeightDecay = (double)Item(reference, "lambda2"),
            EdgeThreshold = 0,
        })
        {
            InitialOutputLayer = Item(reference, "start").ToObject<double[]>(),
        };

        // The reference returns weights that may still form a cycle; AiDotNet drops the weakest edges that close one.
        var graph = method.DiscoverStructure(Data(fixture));
        var weights = Item(reference, "weights").ToObject<double[][]>() ?? throw new InvalidDataException("No weights.");
        int kept = 0;
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                if (graph.AdjacencyMatrix[i, j] == 0) continue;
                kept++;
                Assert.Equal(weights[i][j], graph.AdjacencyMatrix[i, j], 9);
            }
        }

        Assert.Equal(3, kept);
    }

    [Fact(Timeout = 120000)]
    public async Task Pcmci_SummaryRefusesInterventions()
    {
        await Task.Yield();
        var data = Data(Item(Item(Fixture.Value, "lagged"), 0));
        var graph = new PCMCIAlgorithm<double>().DiscoverStructure(data);
        Assert.Throws<InvalidOperationException>(() => graph.ComputeInterventionalDistribution(0, 1.0, 1, data));
    }

    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Golem_WeightsNearTheTrueEffects(bool equalVariance)
    {
        await Task.Yield();

        // X0 -> X1 -> X2 with equal noise variances and large means.
        var rng = new Random(21);
        var data = new Matrix<double>(1000, 3);
        for (int i = 0; i < data.Rows; i++)
        {
            double x0 = Gaussian(rng);
            double x1 = 1.5 * x0 + Gaussian(rng);
            data[i, 0] = 50 + x0;
            data[i, 1] = 20 + x1;
            data[i, 2] = -30 - 1.2 * x1 + Gaussian(rng);
        }

        var graph = new GOLEMAlgorithm<double>(new CausalDiscoveryOptions { MaxIterations = 10000 }, equalVariance)
            .DiscoverStructure(data);
        if (!equalVariance)
        {
            // The direction is not identified without equal variances; the skeleton is.
            Assert.Equal(2, graph.EdgeCount);
            return;
        }

        Assert.InRange(graph.AdjacencyMatrix[0, 1], 1.3, 1.6);
        Assert.InRange(graph.AdjacencyMatrix[1, 2], -1.3, -1.0);
        Assert.Equal(2, graph.EdgeCount);
    }
}
