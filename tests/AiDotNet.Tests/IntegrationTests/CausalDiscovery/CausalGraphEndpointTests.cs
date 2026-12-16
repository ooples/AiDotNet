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
/// Endpoint-marked causal graphs: DAG, CPDAG and PAG kinds, directed-only parent/child queries,
/// mark validation and JSON round-trip of the marks.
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
        Assert.Equal(EdgeEndpoint.None, graph.GetEndpoint(0, 2));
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
        Assert.Equal(EdgeEndpoint.Arrow, graph.GetEndpoint(0, 2));
        Assert.Equal(EdgeEndpoint.Tail, graph.GetEndpoint(2, 0));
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
        // 0 o-> 2 (Circle at 0, Arrow at 2), 1 — 2 undirected.
        var weights = new Matrix<double>(new double[,] { { 0, 0, 0.5 }, { 0, 0, 0.7 }, { 0, 0.7, 0 } });
        var marks = new EdgeEndpoint[3, 3];
        marks[0, 2] = EdgeEndpoint.Arrow;
        marks[2, 0] = EdgeEndpoint.Circle;
        marks[1, 2] = EdgeEndpoint.Tail;
        marks[2, 1] = EdgeEndpoint.Tail;
        return new CausalGraph<double>(weights, ["A", "B", "C"], marks);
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
                Assert.Equal(graph.GetEndpoint(i, j), restored.GetEndpoint(i, j));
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
        Assert.Throws<ArgumentException>(() => graph.SetDirectedEdge(0, 2, 0.0));
        Assert.Throws<ArgumentException>(() => graph.SetUndirectedEdge(2, 2, 1.0));
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_NullMarks_TwoWayWeightsAreUndirected()
    {
        await Task.Yield();
        var graph = new CausalGraph<double>(new Matrix<double>(new double[,] { { 0, 1 }, { 1, 0 } }), ["A", "B"]);
        Assert.Equal(CausalGraphKind.Cpdag, graph.Kind);
        Assert.True(graph.IsUndirected(0, 1));
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_RejectsMarksThatDoNotMatchWeights()
    {
        await Task.Yield();
        var weights = new Matrix<double>(new double[,] { { 0, 1, 0 }, { 0, 0, 0 }, { 0, 0, 0 } });
        string[] names = ["A", "B", "C"];

        // Wrong shape.
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, new EdgeEndpoint[2, 2]));

        // Weight 0 -> 1 without marks.
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, new EdgeEndpoint[3, 3]));

        // Mark at only one end.
        var oneEnd = new EdgeEndpoint[3, 3];
        oneEnd[0, 1] = EdgeEndpoint.Arrow;
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, oneEnd));

        // Marks without a weight.
        var extra = new EdgeEndpoint[3, 3];
        extra[0, 1] = EdgeEndpoint.Arrow;
        extra[1, 0] = EdgeEndpoint.Tail;
        extra[1, 2] = EdgeEndpoint.Tail;
        extra[2, 1] = EdgeEndpoint.Tail;
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, extra));

        // Directed 1 -> 0 while the weight is at [0, 1].
        var against = new EdgeEndpoint[3, 3];
        against[1, 0] = EdgeEndpoint.Arrow;
        against[0, 1] = EdgeEndpoint.Tail;
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, against));

        // Diagonal mark.
        var diagonal = new EdgeEndpoint[3, 3];
        diagonal[0, 1] = EdgeEndpoint.Arrow;
        diagonal[1, 0] = EdgeEndpoint.Tail;
        diagonal[2, 2] = EdgeEndpoint.Tail;
        Assert.Throws<ArgumentException>(() => new CausalGraph<double>(weights, names, diagonal));

        // The matching marks are accepted.
        var valid = new EdgeEndpoint[3, 3];
        valid[0, 1] = EdgeEndpoint.Arrow;
        valid[1, 0] = EdgeEndpoint.Tail;
        Assert.Equal(new[] { 0 }, new CausalGraph<double>(weights, names, valid).GetParents(1));
    }

    [Fact(Timeout = 120000)]
    public async Task BidirectedEdge_GivesAdmg_EvenWithUndirectedEdges()
    {
        await Task.Yield();
        // 0 <-> 1 bidirected, 1 — 2 undirected: no Circle, so the bidirected edge makes it an ADMG.
        var weights = new Matrix<double>(new double[,] { { 0, 0.3, 0 }, { 0.3, 0, 0.6 }, { 0, 0.6, 0 } });
        var marks = new EdgeEndpoint[3, 3];
        marks[0, 1] = EdgeEndpoint.Arrow;
        marks[1, 0] = EdgeEndpoint.Arrow;
        marks[1, 2] = EdgeEndpoint.Tail;
        marks[2, 1] = EdgeEndpoint.Tail;
        var graph = new CausalGraph<double>(weights, ["A", "B", "C"], marks);

        Assert.Equal(CausalGraphKind.Admg, graph.Kind);
        Assert.Empty(graph.GetParents(1));
        Assert.Equal(new[] { 2 }, graph.GetNeighbors(1));
        Assert.False(graph.IsDAG());
        Assert.Throws<InvalidOperationException>(() => graph.TopologicalSort());
        Assert.Throws<InvalidOperationException>(() =>
            graph.ComputeInterventionalDistribution(0, 1.0, 2, new Matrix<double>(new double[,] { { 0, 0, 0 }, { 1, 1, 1 } })));
    }

    [Fact(Timeout = 120000)]
    public async Task Granger_Feedback_IsBidirectedNotUndirected()
    {
        await Task.Yield();
        // X_t = 0.6 Y_{t-1} + e, Y_t = 0.6 X_{t-1} + e: each series Granger-causes the other. The summary
        // graph has weights both ways, which for a time-series algorithm means feedback (Arrow at both ends),
        // not an undirected edge.
        var rng = new Random(11);
        int n = 1000;
        var data = new Matrix<double>(n, 2);
        for (int t = 1; t < n; t++)
        {
            data[t, 0] = 0.6 * data[t - 1, 1] + Gaussian(rng);
            data[t, 1] = 0.6 * data[t - 1, 0] + Gaussian(rng);
        }

        var graph = new GrangerCausalityAlgorithm<double>().DiscoverStructure(data);

        Assert.Equal(EdgeEndpoint.Arrow, graph.GetEndpoint(0, 1));
        Assert.Equal(EdgeEndpoint.Arrow, graph.GetEndpoint(1, 0));
        Assert.False(graph.IsUndirected(0, 1));
        Assert.Equal(CausalGraphKind.Admg, graph.Kind);
    }
}
