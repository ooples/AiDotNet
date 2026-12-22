using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.CausalDiscovery.Functional;
using AiDotNet.CausalDiscovery.ScoreBased;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using Xunit;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// Structure recovery on data simulated from a known 5-node DAG (n = 2000):
/// 0 -&gt; 2 (1.2), 1 -&gt; 2 (-0.9), 2 -&gt; 3 (0.8), 2 -&gt; 4 (-1.0), 3 -&gt; 4 (1.1), a v-structure at 2.
/// Expected outputs are those of causal-learn 0.1.4.8 (GES, DirectLiNGAM), lingam 1.13.0 (RCD, CAM-UV) and the
/// reference NOTEARS implementation (notears/linear.py) on the same data.
/// </summary>
public class CausalDiscoveryKnownDagTests
{
    private static readonly (int From, int To)[] TrueEdges = [(0, 2), (1, 2), (2, 3), (2, 4), (3, 4)];

    private static Matrix<double> Simulate(bool gaussian, int seed)
    {
        var rng = new Random(seed);
        int n = 2000;
        var x = new Matrix<double>(n, 5);
        double Noise() => gaussian
            ? Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble())
            : (rng.NextDouble() * 2 - 1) * Math.Sqrt(3);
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

    private static HashSet<(int, int)> Edges(Matrix<double> adjacency)
    {
        var edges = new HashSet<(int, int)>();
        for (int i = 0; i < adjacency.Rows; i++)
            for (int j = 0; j < adjacency.Columns; j++)
                if (Math.Abs(adjacency[i, j]) > 1e-9) edges.Add((i, j));
        return edges;
    }

    private static string Describe(HashSet<(int, int)> edges)
        => string.Join(" ", edges.OrderBy(e => e.Item1).ThenBy(e => e.Item2).Select(e => $"{e.Item1}->{e.Item2}"));

    private static void AssertExactDag(Matrix<double> adjacency, string algorithm)
    {
        var edges = Edges(adjacency);
        var expected = new HashSet<(int, int)>(TrueEdges);
        Assert.True(expected.SetEquals(edges), $"{algorithm}: expected {Describe(expected)}, got {Describe(edges)}");
    }

    /// <summary>
    /// The true CPDAG: 0 -&gt; 2 &lt;- 1 compelled by the v-structure, 2 -&gt; 3 and 2 -&gt; 4 compelled by
    /// Meek's rule R1, and 3 — 4 undirected (an undirected edge has a weight in both directions).
    /// </summary>
    private static void AssertTrueCpdag(Matrix<double> adjacency, string algorithm)
    {
        var edges = Edges(adjacency);
        var expected = new HashSet<(int, int)> { (0, 2), (1, 2), (2, 3), (2, 4), (3, 4), (4, 3) };
        Assert.True(expected.SetEquals(edges), $"{algorithm}: expected CPDAG {Describe(expected)}, got {Describe(edges)}");
    }

    /// <summary>Checks the directed edges, and after them the edges with an arrowhead at both ends.</summary>
    private static void AssertGraph(CausalGraph<double> graph, string expected)
    {
        var directed = new List<string>();
        var twoHeaded = new List<string>();
        for (int i = 0; i < 5; i++)
        {
            for (int j = 0; j < 5; j++)
            {
                var ends = graph.GetEndpoints(i, j);
                if (ends == (EdgeEndpoint.Tail, EdgeEndpoint.Arrow)) directed.Add($"{i}->{j}");
                else if (i < j && ends == (EdgeEndpoint.Arrow, EdgeEndpoint.Arrow)) twoHeaded.Add($"{i}<->{j}");
            }
        }

        Assert.Equal(expected, string.Join(" ", directed.Concat(twoHeaded)));
    }

    [Fact(Timeout = 120000)]
    public async Task GES_RecoversTrueCpdag()
    {
        await Task.Yield();
        AssertTrueCpdag(new GESAlgorithm<double>().DiscoverStructure(Simulate(true, 1)).AdjacencyMatrix, "GES");
    }

    [Fact(Timeout = 120000)]
    public async Task FGES_RecoversTrueCpdag()
    {
        await Task.Yield();
        AssertTrueCpdag(new FGESAlgorithm<double>().DiscoverStructure(Simulate(true, 1)).AdjacencyMatrix, "FGES");
    }

    [Fact(Timeout = 120000)]
    public async Task DirectLiNGAM_RecoversExactDagWithDirectEffects()
    {
        await Task.Yield();
        var adjacency = new DirectLiNGAMAlgorithm<double>().DiscoverStructure(Simulate(false, 2)).AdjacencyMatrix;
        AssertExactDag(adjacency, "DirectLiNGAM");

        // Direct effects in the data's own units (ICALiNGAM / causal-learn give 1.23, -0.91, 0.80, -1.00, 1.12).
        Assert.Equal(1.2, adjacency[0, 2], 0.1);
        Assert.Equal(-0.9, adjacency[1, 2], 0.1);
        Assert.Equal(0.8, adjacency[2, 3], 0.1);
        Assert.Equal(-1.0, adjacency[2, 4], 0.1);
        Assert.Equal(1.1, adjacency[3, 4], 0.1);
    }

    [Fact(Timeout = 120000)]
    public async Task RCD_FindsTheGraphOfLingam()
    {
        await Task.Yield();
        // lingam 1.13.0 finds these edges here too. The tests are at level 0.01, so a true edge can still be turned round
        // (4 -> 3) or explained by a hidden cause (2 <-> 4), also with 2000 samples.
        AssertGraph(new RCDAlgorithm<double>().DiscoverStructure(Simulate(false, 2)),
            "0->2 1->2 2->3 4->3 0<->4 1<->4 2<->4");
    }

    [Fact(Timeout = 300000)]
    public async Task CAMUV_FindsTheGraphOfLingam()
    {
        await Task.Yield();
        // lingam 1.13.0 finds these edges here too: at level 0.01 it misses 2 -> 4 and reports a hidden cause of 3 and 4.
        AssertGraph(new CAMUVAlgorithm<double>().DiscoverStructure(Simulate(false, 2)), "0->2 1->2 2->3 3<->4");
    }

    [Fact(Timeout = 300000)]
    public async Task CAMUV_FindsTrueAdjacenciesOnGaussianData()
    {
        await Task.Yield();
        var edges = Edges(new CAMUVAlgorithm<double>().DiscoverStructure(Simulate(true, 1)).AdjacencyMatrix);
        foreach (var (from, to) in TrueEdges)
            Assert.True(edges.Contains((from, to)) || edges.Contains((to, from)),
                $"CAM-UV: missing adjacency {from}-{to}; got {Describe(edges)}");
    }

    [Fact(Timeout = 300000)]
    public async Task NOTEARSLinear_MatchesReferenceOnCenteredData()
    {
        await Task.Yield();
        var adjacency = new NOTEARSLinear<double>().DiscoverStructure(Simulate(true, 1)).AdjacencyMatrix;
        AssertExactDag(adjacency, "NOTEARSLinear");

        // Reference notears/linear.py (lambda1 = 0.1, w_threshold = 0.3) on the same data.
        Assert.Equal(1.09, adjacency[0, 2], 0.05);
        Assert.Equal(-0.78, adjacency[1, 2], 0.05);
        Assert.Equal(0.76, adjacency[2, 3], 0.05);
        Assert.Equal(-0.83, adjacency[2, 4], 0.05);
        Assert.Equal(0.95, adjacency[3, 4], 0.05);
    }

    private static Matrix<double> ScaleColumn(Matrix<double> data, int column, double factor)
    {
        var scaled = new Matrix<double>(data.Rows, data.Columns);
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++)
                scaled[i, j] = j == column ? data[i, j] * factor : data[i, j];
        return scaled;
    }

    [Fact(Timeout = 120000)]
    public async Task DirectLiNGAM_GraphDoesNotDependOnColumnUnits()
    {
        await Task.Yield();
        // The edge threshold compares standardized effects: shrinking the response 4 by 0.05 or the
        // root 0 by 4e-7 must not drop an edge, and huge finite values must not overflow.
        var data = Simulate(false, 2);
        AssertExactDag(new DirectLiNGAMAlgorithm<double>().DiscoverStructure(ScaleColumn(data, 4, 0.05)).AdjacencyMatrix,
            "DirectLiNGAM (column 4 x 0.05)");
        AssertExactDag(new DirectLiNGAMAlgorithm<double>().DiscoverStructure(ScaleColumn(data, 0, 4e-7)).AdjacencyMatrix,
            "DirectLiNGAM (column 0 x 4e-7)");

        var huge = new Matrix<double>(data.Rows, data.Columns);
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++)
                huge[i, j] = data[i, j] * 1e200;
        AssertExactDag(new DirectLiNGAMAlgorithm<double>().DiscoverStructure(huge).AdjacencyMatrix, "DirectLiNGAM (x 1e200)");
    }

    [Fact(Timeout = 120000)]
    public async Task CAMUV_RejectsFewerThanSixSamples()
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0, 0 }, { 1, 2 }, { 2, 4 }, { 3, 6 }, { 4, 9 } });
        Assert.Throws<ArgumentException>(() => new CAMUVAlgorithm<double>().DiscoverStructure(data));
    }

    [Fact(Timeout = 300000)]
    public async Task CAMUV_SubsampleKeepsInformativeRows()
    {
        await Task.Yield();
        // Even rows are (0, 0); odd rows carry all the variation. A fixed even stride over 2000 rows
        // kept only the (0, 0) rows, so both columns looked constant and no edge was reported.
        var rng = new Random(7);
        int n = 2000;
        var data = new Matrix<double>(n, 2);
        for (int i = 1; i < n; i += 2)
        {
            double z = rng.NextDouble() * 2 - 1;
            data[i, 0] = z;
            data[i, 1] = 2 * z + 0.1 * (rng.NextDouble() * 2 - 1);
        }
        var graph = new CAMUVAlgorithm<double>().DiscoverStructure(data);
        Assert.True(graph.HasEdge(0, 1) || graph.HasEdge(1, 0), "CAM-UV: the dependent pair 0-1 has no edge");
    }
}
