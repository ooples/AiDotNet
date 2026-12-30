using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.CausalDiscovery.Functional;
using AiDotNet.CausalDiscovery.ScoreBased;
using AiDotNet.CausalDiscovery.TimeSeries;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Serialization;
using Newtonsoft.Json;
using Xunit;
using System;
using System.Linq;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// Endpoint-marked causal graphs: DAG, CPDAG, PAG, ADMG and cyclic kinds, directed-only parent/child
/// queries, mark validation, JSON round-trip of the marks, and lag-resolved time-series graphs.
/// </summary>
public class CausalGraphEndpointTests
{
    private static double Gaussian(Random rng)
        => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());

    /// <summary>The issue's 5-node DAG 0 -&gt; 2 &lt;- 1, 2 -&gt; 3, 2 -&gt; 4, 3 -&gt; 4 (n = 2000).</summary>
    private static Matrix<double> FiveNode(bool gaussian, int seed)
    {
        var rng = new Random(seed);
        int n = 2000;
        var x = new Matrix<double>(n, 5);
        double Noise() => gaussian ? Gaussian(rng) : (rng.NextDouble() * 2 - 1) * Math.Sqrt(3);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = Noise();
            x[i, 1] = Noise();
            x[i, 2] = 1.2 * x[i, 0] - 0.9 * x[i, 1] + Noise();
            x[i, 3] = 0.8 * x[i, 2] + Noise();
            x[i, 4] = -1.0 * x[i, 2] + 1.1 * x[i, 3] + Noise();
        }
        return x;
    }

    [Fact(Timeout = 120000)]
    public async Task GES_Chain_IsFullyUndirectedEquivalenceClass()
    {
        await Task.Yield();
        // Textbook Markov equivalence: X0 -> X1 -> X2, X0 <- X1 <- X2 and X0 <- X1 -> X2 imply the same
        // independences, so the CPDAG is X0 — X1 — X2 with no directed edge.
        var rng = new Random(3);
        int n = 2000;
        var data = new Matrix<double>(n, 3);
        for (int i = 0; i < n; i++)
        {
            data[i, 0] = Gaussian(rng);
            data[i, 1] = 0.8 * data[i, 0] + Gaussian(rng);
            data[i, 2] = 0.8 * data[i, 1] + Gaussian(rng);
        }

        var graph = new GESAlgorithm<double>().DiscoverStructure(data);

        Assert.Equal(CausalGraphKind.Cpdag, graph.Kind);
        Assert.True(graph.IsUndirected(0, 1));
        Assert.True(graph.IsUndirected(1, 2));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Tail), graph.GetEndpoints(0, 1));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Tail), graph.GetEndpoints(1, 0));
        Assert.Equal((EdgeEndpoint.None, EdgeEndpoint.None), graph.GetEndpoints(0, 2));
        Assert.Equal(new[] { 0, 2 }, graph.GetNeighbors(1).OrderBy(v => v).ToArray());
        for (int v = 0; v < 3; v++)
        {
            Assert.Empty(graph.GetParents(v));
            Assert.Empty(graph.GetChildren(v));
        }
        Assert.False(graph.IsDAG());
        Assert.Throws<InvalidOperationException>(() => graph.TopologicalSort());
        Assert.Throws<InvalidOperationException>(() => graph.ComputeInterventionalDistribution(0, 1.0, 2, data));
    }

    [Fact(Timeout = 120000)]
    public async Task GES_VStructure_UndirectedEdgeIsNotParentOrChild()
    {
        await Task.Yield();
        var graph = new GESAlgorithm<double>().DiscoverStructure(FiveNode(true, 1));

        Assert.Equal(CausalGraphKind.Cpdag, graph.Kind);
        Assert.True(graph.IsUndirected(3, 4));
        Assert.Equal(new[] { 4 }, graph.GetNeighbors(3));
        Assert.Equal(new[] { 0, 1 }, graph.GetParents(2).OrderBy(v => v).ToArray());
        Assert.Equal(new[] { 2 }, graph.GetParents(3));
        Assert.Equal(new[] { 2 }, graph.GetParents(4));
        Assert.Empty(graph.GetChildren(3));
        Assert.Equal(new[] { 3, 4 }, graph.GetChildren(2).OrderBy(v => v).ToArray());
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), graph.GetEndpoints(0, 2));
        Assert.Equal((EdgeEndpoint.None, EdgeEndpoint.None), graph.GetEndpoints(2, 0));
        Assert.DoesNotContain(3, graph.GetDescendants(3));
    }

    [Fact(Timeout = 300000)]
    public async Task DagAlgorithms_ReportDagKind()
    {
        await Task.Yield();
        var uniform = FiveNode(false, 2);
        Assert.Equal(CausalGraphKind.Dag, new DirectLiNGAMAlgorithm<double>().DiscoverStructure(uniform).Kind);
        Assert.Equal(CausalGraphKind.Dag, new ICALiNGAMAlgorithm<double>().DiscoverStructure(uniform).Kind);
        Assert.Equal(CausalGraphKind.Dag, new RCDAlgorithm<double>().DiscoverStructure(uniform).Kind);
        var notears = new NOTEARSLinear<double>().DiscoverStructure(FiveNode(true, 1));
        Assert.Equal(CausalGraphKind.Dag, notears.Kind);
        Assert.True(notears.IsDAG());
    }

    private static CausalGraph<double> PagFixture()
    {
        // 0 o-> 2 (Circle at 0, Arrow at 2), 1 — 2 undirected; non-directed edges are mirrored.
        var weights = new Matrix<double>(new double[,] { { 0, 0, 0.5 }, { 0, 0, 0.7 }, { 0, 0.7, 0 } });
        var (source, target) = Marks(3,
            (0, 2, EdgeEndpoint.Circle, EdgeEndpoint.Arrow), (2, 0, EdgeEndpoint.Arrow, EdgeEndpoint.Circle),
            (1, 2, EdgeEndpoint.Tail, EdgeEndpoint.Tail), (2, 1, EdgeEndpoint.Tail, EdgeEndpoint.Tail));
        return new CausalGraph<double>(weights, ["A", "B", "C"], source, target);
    }

    /// <summary>Per-entry marks: each (i, j, at i, at j) sets the marks of the edge recorded at [i, j].</summary>
    private static (EdgeEndpoint[,] Source, EdgeEndpoint[,] Target) Marks(int d,
        params (int I, int J, EdgeEndpoint AtI, EdgeEndpoint AtJ)[] entries)
    {
        var source = new EdgeEndpoint[d, d];
        var target = new EdgeEndpoint[d, d];
        foreach (var (i, j, atI, atJ) in entries)
        {
            source[i, j] = atI;
            target[i, j] = atJ;
        }
        return (source, target);
    }

    [Fact(Timeout = 120000)]
    public async Task Serialization_RoundTripsEndpointMarks()
    {
        await Task.Yield();
        var graph = PagFixture();
        var settings = new JsonSerializerSettings { Converters = JsonConverterRegistry.GetAllConverters() };

        string json = JsonConvert.SerializeObject(graph, settings);
        var restored = JsonConvert.DeserializeObject<CausalGraph<double>>(json, settings);

        Assert.NotNull(restored);
        if (restored is null) return;
        Assert.Equal(CausalGraphKind.Pag, restored.Kind);
        Assert.Equal(graph.FeatureNames, restored.FeatureNames);
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                Assert.Equal(graph.GetEndpoints(i, j), restored.GetEndpoints(i, j));
                Assert.Equal(graph.AdjacencyMatrix[i, j], restored.AdjacencyMatrix[i, j]);
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Pag_CircleEdgeIsNeitherDirectedNorUndirected()
    {
        await Task.Yield();
        var graph = PagFixture();
        Assert.Equal(CausalGraphKind.Pag, graph.Kind);
        Assert.Empty(graph.GetParents(2));
        Assert.Equal(new[] { 1 }, graph.GetNeighbors(2));
        Assert.False(graph.IsUndirected(0, 2));
        Assert.False(graph.IsDAG());
    }

    [Fact(Timeout = 120000)]
    public async Task EdgeSetters_UpdateMarksAndKind()
    {
        await Task.Yield();
        var graph = new CausalGraph<double>(new Matrix<double>(3, 3), ["A", "B", "C"]);
        Assert.Equal(CausalGraphKind.Dag, graph.Kind);

        graph.SetUndirectedEdge(0, 1, 0.4);
        Assert.Equal(CausalGraphKind.Cpdag, graph.Kind);
        Assert.Empty(graph.GetParents(1));

        graph.SetDirectedEdge(1, 0, 0.4);
        Assert.Equal(CausalGraphKind.Dag, graph.Kind);
        Assert.Equal(new[] { 1 }, graph.GetParents(0));
        Assert.Equal(0.0, graph.AdjacencyMatrix[0, 1]);

        // Adding the reverse directed edge keeps 1 -> 0: a directed 2-cycle.
        graph.SetDirectedEdge(0, 1, 0.2);
        Assert.Equal(CausalGraphKind.Cyclic, graph.Kind);
        Assert.Equal(new[] { 1 }, graph.GetParents(0));
        Assert.Equal(new[] { 0 }, graph.GetParents(1));
        Assert.Equal(0.4, graph.AdjacencyMatrix[1, 0]);
        graph.SetDirectedEdge(0, 2, 0.0);
        Assert.True(graph.HasEdge(0, 2));
        Assert.Equal(new[] { 0 }, graph.GetParents(2));
        Assert.Throws<ArgumentException>(() => graph.SetDirectedEdge(0, 0, 0.0));
        Assert.Throws<ArgumentException>(() => graph.SetUndirectedEdge(2, 2, 1.0));
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_NullMarks_TwoWayWeightsAreDirectedTwoCycle()
    {
        await Task.Yield();
        var graph = new CausalGraph<double>(new Matrix<double>(new double[,] { { 0, 1 }, { 0.5, 0 } }), ["A", "B"]);
        Assert.Equal(CausalGraphKind.Cyclic, graph.Kind);
        Assert.False(graph.IsUndirected(0, 1));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), graph.GetEndpoints(0, 1));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), graph.GetEndpoints(1, 0));
        Assert.Equal(new[] { 1 }, graph.GetParents(0));
        Assert.Equal(new[] { 1 }, graph.GetChildren(0));
        Assert.False(graph.IsDAG());
        Assert.Throws<InvalidOperationException>(() => graph.TopologicalSort());
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_RejectsMarksThatDoNotMatchWeights()
    {
        await Task.Yield();
        var weights = new Matrix<double>(new double[,] { { 0, 1, 0 }, { 0, 0, 0 }, { 0, 0, 0 } });
        string[] names = ["A", "B", "C"];

        // Wrong shape.
        Assert.Throws<ArgumentException>(() =>
            new CausalGraph<double>(weights, names, new EdgeEndpoint[2, 2], new EdgeEndpoint[2, 2]));

        // Only one of the two mark matrices.
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, new EdgeEndpoint[3, 3]));

        // Weight 0 -> 1 without marks.
        Assert.Throws<ArgumentException>(() =>
            new CausalGraph<double>(weights, names, new EdgeEndpoint[3, 3], new EdgeEndpoint[3, 3]));

        // Mark at only one end.
        var (oneEndSource, oneEndTarget) = Marks(3, (0, 1, EdgeEndpoint.None, EdgeEndpoint.Arrow));
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, oneEndSource, oneEndTarget));

        // An explicitly marked directed edge can have a zero coefficient.
        var (extraSource, extraTarget) = Marks(3,
            (0, 1, EdgeEndpoint.Tail, EdgeEndpoint.Arrow), (1, 2, EdgeEndpoint.Tail, EdgeEndpoint.Arrow));
        var marked = new CausalGraph<double>(weights, names, extraSource, extraTarget);
        Assert.True(marked.HasEdge(1, 2));
        Assert.Equal(0.0, marked.GetEdgeWeight(1, 2));
        Assert.Equal(new[] { 1 }, marked.GetParents(2));

        // (Arrow, Tail) at [0, 1]: the directed edge 1 -> 0 must be recorded at [1, 0].
        var (againstSource, againstTarget) = Marks(3, (0, 1, EdgeEndpoint.Arrow, EdgeEndpoint.Tail));
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, againstSource, againstTarget));

        // An undirected edge that is not mirrored.
        var (unmirroredSource, unmirroredTarget) = Marks(3, (0, 1, EdgeEndpoint.Tail, EdgeEndpoint.Tail));
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, unmirroredSource, unmirroredTarget));

        // Diagonal mark.
        var (diagonalSource, diagonalTarget) = Marks(3,
            (0, 1, EdgeEndpoint.Tail, EdgeEndpoint.Arrow), (2, 2, EdgeEndpoint.Tail, EdgeEndpoint.Arrow));
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, diagonalSource, diagonalTarget));

        // The matching marks are accepted.
        var (validSource, validTarget) = Marks(3, (0, 1, EdgeEndpoint.Tail, EdgeEndpoint.Arrow));
        Assert.Equal(new[] { 0 }, new CausalGraph<double>(weights, names, validSource, validTarget).GetParents(1));
    }

    [Fact(Timeout = 120000)]
    public async Task BidirectedEdge_GivesAdmg_EvenWithUndirectedEdges()
    {
        await Task.Yield();
        // 0 <-> 1 bidirected, 1 — 2 undirected: no Circle, so the bidirected edge makes it an ADMG.
        var weights = new Matrix<double>(new double[,] { { 0, 0.3, 0 }, { 0.3, 0, 0.6 }, { 0, 0.6, 0 } });
        var (source, target) = Marks(3,
            (0, 1, EdgeEndpoint.Arrow, EdgeEndpoint.Arrow), (1, 0, EdgeEndpoint.Arrow, EdgeEndpoint.Arrow),
            (1, 2, EdgeEndpoint.Tail, EdgeEndpoint.Tail), (2, 1, EdgeEndpoint.Tail, EdgeEndpoint.Tail));
        var graph = new CausalGraph<double>(weights, ["A", "B", "C"], source, target);

        Assert.Equal(CausalGraphKind.Admg, graph.Kind);
        Assert.Empty(graph.GetParents(1));
        Assert.Equal(new[] { 2 }, graph.GetNeighbors(1));
        Assert.False(graph.IsDAG());
        Assert.Throws<InvalidOperationException>(() => graph.TopologicalSort());
        Assert.Throws<InvalidOperationException>(() =>
            graph.ComputeInterventionalDistribution(0, 1.0, 2, new Matrix<double>(new double[,] { { 0, 0, 0 }, { 1, 1, 1 } })));
    }

    /// <summary>Bivariate feedback VAR(1): X_t = 0.6 Y_{t-1} + e, Y_t = 0.6 X_{t-1} + e (n = 1000).</summary>
    private static Matrix<double> FeedbackVar()
    {
        var rng = new Random(11);
        int n = 1000;
        var data = new Matrix<double>(n, 2);
        for (int t = 1; t < n; t++)
        {
            data[t, 0] = 0.6 * data[t - 1, 1] + Gaussian(rng);
            data[t, 1] = 0.6 * data[t - 1, 0] + Gaussian(rng);
        }
        return data;
    }

    private static void AssertFeedbackRecovered(TimeSeriesCausalBase<double> algorithm, CausalGraph<double> graph)
    {
        // Lag-resolved: X(t-1) -> Y(t) and Y(t-1) -> X(t), directed, with p-values.
        var lagged = algorithm.LaggedGraph;
        Assert.NotNull(lagged);
        if (lagged is null) return;
        Assert.True(lagged.HasLink(0, 1, 1));
        Assert.True(lagged.HasLink(1, 0, 1));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), lagged.GetEndpoints(0, 1, 1));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), lagged.GetEndpoints(1, 0, 1));
        Assert.True(lagged.GetPValue(0, 1, 1) < 0.01);
        Assert.True(lagged.GetPValue(1, 0, 1) < 0.01);
        Assert.False(lagged.HasLink(0, 1, 0));

        // Summary: the exact directed 2-cycle X -> Y -> X, not an undirected or bidirected edge.
        Assert.Equal(CausalGraphKind.Cyclic, graph.Kind);
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), graph.GetEndpoints(0, 1));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), graph.GetEndpoints(1, 0));
        Assert.False(graph.IsUndirected(0, 1));
        Assert.Equal(new[] { 1 }, graph.GetParents(0));
        Assert.Equal(new[] { 0 }, graph.GetParents(1));
        Assert.Throws<InvalidOperationException>(() => graph.TopologicalSort());

        var summary = lagged.ToSummaryGraph();
        Assert.Equal(CausalGraphKind.Cyclic, summary.Kind);
        Assert.Equal(graph.AdjacencyMatrix[0, 1], summary.AdjacencyMatrix[0, 1]);
        Assert.Equal(graph.AdjacencyMatrix[1, 0], summary.AdjacencyMatrix[1, 0]);
    }

    [Fact(Timeout = 120000)]
    public async Task Granger_Feedback_IsDirectedTwoCycle()
    {
        await Task.Yield();
        var granger = new GrangerCausalityAlgorithm<double>();
        var graph = granger.DiscoverStructure(FeedbackVar());
        AssertFeedbackRecovered(granger, graph);
    }

    [Fact(Timeout = 120000)]
    public async Task Pcmci_Feedback_IsDirectedTwoCycle()
    {
        await Task.Yield();
        var pcmci = new PCMCIAlgorithm<double>();
        var graph = pcmci.DiscoverStructure(FeedbackVar());
        AssertFeedbackRecovered(pcmci, graph);
    }

    [Fact(Timeout = 120000)]
    public async Task LaggedGraph_ConfoundedLink_SummaryStaysBidirected()
    {
        await Task.Yield();
        // X0(t-1) <-> X1(t) (latent common cause) next to the directed X0(t-2) -> X1(t): the confounded link
        // keeps the summary bidirected (ADMG), not a directed edge or 2-cycle.
        var lagged = new LaggedCausalGraph<double>(2, 2, ["X", "Y"]);
        lagged.SetLink(0, 1, 1, 0.4, null, EdgeEndpoint.Arrow, EdgeEndpoint.Arrow);
        lagged.SetLink(0, 1, 2, 0.3, 0.001);

        var summary = lagged.ToSummaryGraph();
        Assert.Equal(CausalGraphKind.Admg, summary.Kind);
        Assert.Equal((EdgeEndpoint.Arrow, EdgeEndpoint.Arrow), summary.GetEndpoints(0, 1));
        Assert.Equal((EdgeEndpoint.Arrow, EdgeEndpoint.Arrow), summary.GetEndpoints(1, 0));
        Assert.Empty(summary.GetParents(1));
        Assert.Equal(0.4, summary.AdjacencyMatrix[0, 1]);
        Assert.Equal(0.4, summary.AdjacencyMatrix[1, 0]);

        // Without the confounded link the same pair is the directed edge X -> Y.
        lagged.SetLink(0, 1, 1, 0.0);
        var directed = lagged.ToSummaryGraph();
        Assert.Equal(CausalGraphKind.Dag, directed.Kind);
        Assert.Equal(new[] { 0 }, directed.GetParents(1));
        Assert.Equal(0.3, directed.AdjacencyMatrix[0, 1]);
    }

    [Fact(Timeout = 120000)]
    public async Task LaggedGraph_ContemporaneousUndirectedEdge_IsMirrored()
    {
        await Task.Yield();
        var lagged = new LaggedCausalGraph<double>(3, 1);
        lagged.SetLink(0, 1, 0, 0.5, null, EdgeEndpoint.Tail, EdgeEndpoint.Tail);
        lagged.SetLink(1, 2, 1, -0.7, 0.02);

        Assert.True(lagged.HasLink(1, 0, 0));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Tail), lagged.GetEndpoints(1, 0, 0));
        Assert.Throws<ArgumentException>(() => lagged.SetLink(0, 0, 0, 1.0));
        Assert.Throws<ArgumentException>(() => lagged.SetLink(1, 2, 1, 1.0, null, EdgeEndpoint.Arrow, EdgeEndpoint.Tail));

        var summary = lagged.ToSummaryGraph();
        Assert.Equal(CausalGraphKind.Cpdag, summary.Kind);
        Assert.True(summary.IsUndirected(0, 1));
        Assert.Equal(new[] { 1 }, summary.GetParents(2));
        Assert.Equal(-0.7, summary.AdjacencyMatrix[1, 2]);
        Assert.Equal(3, lagged.GetLinks().Count);
    }

    [Fact(Timeout = 120000)]
    public async Task LaggedGraph_Serialization_RoundTrips()
    {
        await Task.Yield();
        var granger = new GrangerCausalityAlgorithm<double>();
        granger.DiscoverStructure(FeedbackVar(), ["X", "Y"]);
        var lagged = granger.LaggedGraph;
        Assert.NotNull(lagged);
        if (lagged is null) return;
        lagged.SetLink(0, 1, 0, 0.25, null, EdgeEndpoint.Arrow, EdgeEndpoint.Arrow);

        var settings = new JsonSerializerSettings { Converters = JsonConverterRegistry.GetAllConverters() };
        string json = JsonConvert.SerializeObject(lagged, settings);
        var restored = JsonConvert.DeserializeObject<LaggedCausalGraph<double>>(json, settings);

        Assert.NotNull(restored);
        if (restored is null) return;
        Assert.Equal(lagged.NumVariables, restored.NumVariables);
        Assert.Equal(lagged.MaxLag, restored.MaxLag);
        Assert.Equal(new[] { "X", "Y" }, restored.FeatureNames);
        for (int i = 0; i < 2; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                for (int lag = 0; lag <= lagged.MaxLag; lag++)
                {
                    Assert.Equal(lagged.GetEndpoints(i, j, lag), restored.GetEndpoints(i, j, lag));
                    Assert.Equal(lagged.GetWeight(i, j, lag), restored.GetWeight(i, j, lag));
                    Assert.Equal(lagged.GetPValue(i, j, lag), restored.GetPValue(i, j, lag));
                }
            }
        }
        Assert.Equal(CausalGraphKind.Admg, restored.ToSummaryGraph().Kind);
    }

    [Fact(Timeout = 120000)]
    public async Task LaggedGraph_IsResetForEachRun()
    {
        await Task.Yield();
        var granger = new GrangerCausalityAlgorithm<double>();
        Assert.Null(granger.LaggedGraph);
        granger.DiscoverStructure(FeedbackVar());
        var first = granger.LaggedGraph;
        granger.DiscoverStructure(FeedbackVar());
        Assert.NotNull(granger.LaggedGraph);
        Assert.NotSame(first, granger.LaggedGraph);
    }

    [Fact(Timeout = 300000)]
    public async Task Facade_TimeSeriesAlgorithm_ExposesLaggedGraph()
    {
        var data = FeedbackVar();
        int n = data.Rows;
        var x = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        for (int t = 0; t < n; t++)
        {
            x[t, 0] = data[t, 0];
            x[t, 1] = data[t, 1];
            y[t] = 0.5 * data[t, 0] - 0.2 * data[t, 1] + 0.01 * t;
        }

        var options = new AiDotNet.Models.Options.CausalDiscoveryOptions
        {
            Algorithm = CausalDiscoveryAlgorithmType.GrangerCausality
        };
        var algorithm = CausalDiscoveryAlgorithmFactory<double>.Create(
            CausalDiscoveryAlgorithmType.GrangerCausality, options);
        var graph = algorithm.DiscoverStructure(x, y, options.FeatureNames);
        var causal = new CausalDiscoveryResult<double>(
            graph: graph,
            algorithmUsed: CausalDiscoveryAlgorithmType.GrangerCausality,
            category: CausalDiscoveryAlgorithmFactory<double>.GetCategory(CausalDiscoveryAlgorithmType.GrangerCausality),
            elapsedTime: TimeSpan.Zero)
        {
            LaggedGraph = (algorithm as TimeSeriesCausalBase<double>)?.LaggedGraph
        };

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new AiDotNet.Regression.MultipleRegression<double>())
            .BuildAsync();
        result.SetCausalDiscoveryResult(causal);

        causal = result.CausalDiscoveryResult;
        Assert.NotNull(causal);
        if (causal is null) return;
        var lagged = causal.LaggedGraph;
        Assert.NotNull(lagged);
        if (lagged is null) return;
        Assert.Equal(causal.Graph.NumVariables, lagged.NumVariables);
        Assert.Equal(causal.Graph.FeatureNames, lagged.FeatureNames);
        var summary = lagged.ToSummaryGraph();
        for (int i = 0; i < summary.NumVariables; i++)
        {
            for (int j = 0; j < summary.NumVariables; j++)
            {
                Assert.Equal(causal.Graph.AdjacencyMatrix[i, j], summary.AdjacencyMatrix[i, j]);
                Assert.Equal(causal.Graph.GetEndpoints(i, j), summary.GetEndpoints(i, j));
            }
        }
    }
}
