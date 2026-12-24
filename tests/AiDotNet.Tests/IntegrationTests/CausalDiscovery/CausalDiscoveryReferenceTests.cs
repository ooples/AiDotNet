using System;
using System.Collections.Generic;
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
/// PC, FCI and GES against causal-learn, on the data and results in
/// ReferenceData/causal_discovery_reference.json (scripts/reference-fixtures/causal_discovery.py), and the behaviour
/// every method shares: signed effects, nothing found on unrelated data, clear errors on unusable input.
/// </summary>
public class CausalDiscoveryReferenceTests
{
    private sealed class TwoColliderTest : IIndependenceTest
    {
        public int Variables => 6;
        public double PValue(int i, int j, int[] given, int count)
            => i == 0 && j == 1 && count == 2 && given.Take(count).Contains(2) && given.Take(count).Contains(4) ? 1 : 0;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PossibleDSep_FollowsTheActualEdgeAfterEachCollider(bool orderIndependent)
    {
        // The only separating set for 0-1 contains 2 and 4. Reaching 4 requires 0 -> 2 <-> 3 <- 4.
        // The circles on 3-5-4 let 3 be a possible ancestor of 4.
        var marks = new EdgeEndpoint[6, 6];
        marks[0, 1] = marks[1, 0] = EdgeEndpoint.Circle;
        marks[0, 2] = marks[2, 3] = marks[3, 2] = marks[4, 3] = EdgeEndpoint.Arrow;
        marks[2, 0] = marks[3, 4] = EdgeEndpoint.Tail;
        marks[3, 5] = marks[5, 3] = marks[4, 5] = marks[5, 4] = EdgeEndpoint.Circle;
        var separators = new Dictionary<(int, int), HashSet<int>>();
        var graph = new FCIAlgorithm<double>.Pag(marks, separators, new TwoColliderTest(), new EdgeKnowledge(null, null),
            0.05, 2, int.MaxValue, orderIndependent, false);
        graph.RemoveEdgesByPossibleDSep();
        Assert.Equal(EdgeEndpoint.None, marks[0, 1]);
        Assert.Equal(EdgeEndpoint.None, marks[1, 0]);
        Assert.True(separators[(0, 1)].SetEquals(new[] { 2, 4 }));
    }

    /// <summary>Independences read off a causal graph with hidden variables, by d-separation: no sample and no error.</summary>
    private sealed class DSeparation : IIndependenceTest
    {
        private readonly (int From, int To)[] _edges;

        public DSeparation(int variables, params (int From, int To)[] edges)
        {
            Variables = variables;
            _edges = edges;
        }

        public int Variables { get; }

        public double PValue(int i, int j, int[] given, int count)
        {
            // i and j are d-separated when no path avoids the condition in the moral graph of the ancestors of all of them.
            var condition = new HashSet<int>(given.Take(count));
            var kept = new HashSet<int>(condition) { i, j };
            while (_edges.Any(e => kept.Contains(e.To) && kept.Add(e.From))) { }

            var links = _edges.Where(e => kept.Contains(e.To)).ToList();
            links.AddRange(links.SelectMany(e => links.Where(f => f.To == e.To && f.From != e.From), (e, f) => (e.From, f.From))
                .ToList());
            var reached = new HashSet<int> { i };
            while (links.Any(e => (reached.Contains(e.From) && !condition.Contains(e.To) && reached.Add(e.To))
                || (reached.Contains(e.To) && !condition.Contains(e.From) && reached.Add(e.From)))) { }

            return reached.Contains(j) ? 0 : 1;
        }
    }

    private sealed class OracleFci : FCIAlgorithm<double>
    {
        private readonly IIndependenceTest _oracle;

        public OracleFci(IIndependenceTest oracle, bool orderIndependent)
            : base(new CausalDiscoveryOptions { OrderIndependentOrientation = orderIndependent }) => _oracle = oracle;

        private protected override IIndependenceTest IndependenceTestOf(Matrix<double> data) => _oracle;
    }

    /// <summary>
    /// The graph x &lt;-&gt; a &lt;-&gt; b &lt;- c -&gt; d &lt;-&gt; e &lt;-&gt; y with a -&gt; y, b -&gt; y, d -&gt; x and
    /// e -&gt; x, where every &lt;-&gt; is a hidden common cause. x and y are not adjacent, and only all of a, b, c, d, e
    /// separate them: a and e lie on x &lt;-&gt; a -&gt; y and x &lt;- e &lt;-&gt; y; given these, b and d are needed for
    /// x &lt;-&gt; a &lt;-&gt; b -&gt; y and x &lt;- d &lt;-&gt; e &lt;-&gt; y; and given those, c for the whole chain.
    /// </summary>
    /// <remarks>
    /// c is no neighbour of x or y, so the adjacency search never tries that set and keeps x - y. By the definition,
    /// Possible-D-SEP(x, y) holds all five: a, d and e are neighbours of x, a is a collider on x, a, b, and b is one on a, b, c.
    /// A search that goes on from x instead of from the last edge doesn't reach c, and one that asks for possible ancestors of
    /// x drops b, whose only way out leads to y. Either keeps the wrong edge.
    /// </remarks>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PossibleDSep_HoldsWhatTheDefinitionSays(bool orderIndependent)
    {
        const int x = 0, y = 1, a = 2, b = 3, c = 4, d = 5, e = 6;
        var oracle = new DSeparation(7, (a, y), (b, y), (c, b), (c, d), (d, x), (e, x),
            (7, x), (7, a), (8, a), (8, b), (9, d), (9, e), (10, e), (10, y));
        Assert.Equal(1.0, oracle.PValue(x, y, new[] { a, b, c, d, e }, 5));
        foreach (int left in new[] { a, b, c, d, e })
            Assert.Equal(0.0, oracle.PValue(x, y, new[] { a, b, c, d, e }.Where(v => v != left).ToArray(), 4));

        // The data only give the weights.
        var random = new Random(1);
        var data = new Matrix<double>(50, 7);
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++) data[i, j] = Gaussian(random);
        var graph = new OracleFci(oracle, orderIndependent).DiscoverStructure(data);

        const EdgeEndpoint arrow = EdgeEndpoint.Arrow, tail = EdgeEndpoint.Tail, circle = EdgeEndpoint.Circle;
        var expected = new Dictionary<(int, int), (EdgeEndpoint, EdgeEndpoint)>
        {
            [(x, a)] = (arrow, arrow), [(a, b)] = (arrow, arrow), [(d, e)] = (arrow, arrow), [(y, e)] = (arrow, arrow),
            [(a, y)] = (tail, arrow), [(b, y)] = (tail, arrow), [(d, x)] = (tail, arrow), [(e, x)] = (tail, arrow),
            [(c, b)] = (circle, arrow), [(c, d)] = (circle, arrow),
        };
        for (int i = 0; i < 7; i++)
        {
            for (int j = i + 1; j < 7; j++)
            {
                var (from, to) = expected.ContainsKey((j, i)) ? (j, i) : (i, j);
                expected.TryGetValue((from, to), out var marks);
                Assert.True((marks.Item1, marks.Item2) == graph.GetEndpoints(from, to),
                    $"edge {from}-{to}: {graph.GetEndpoints(from, to)}, expected {marks}");
            }
        }
    }

    [Fact]
    public void GaussianStatistics_KeepTheEffectOnAColumnWithALargeOffset()
    {
        // y = 1e14 + 2 x with x = -2 to 2: the variation is far below the rounding error of a sum of the column.
        var values = new double[10];
        for (int i = 0; i < 5; i++) (values[2 * i], values[(2 * i) + 1]) = (i - 2, 1e14 + (2 * (i - 2)));
        var statistics = new GaussianStatistics(values, 5, 2);
        Assert.Equal(2.0, statistics.RegressionCoefficients(1, new[] { 0 })[0], 9);
        Assert.Equal(1.0, statistics.Correlation(0, 1), 12);
    }

    [Fact]
    public void PC_InSinglePrecision_TakesRoundingForWhatItIs()
    {
        // Two equal columns that are 0.1 times the first one, rounded. Given the first column they hold only their
        // rounding errors, which are the same in both and must not count as a dependence between them.
        var rng = new Random(3);
        var exact = new Matrix<double>(300, 3);
        var single = new Matrix<float>(300, 3);
        for (int i = 0; i < 300; i++)
        {
            float x = (float)Gaussian(rng);
            for (int j = 0; j < 3; j++)
            {
                exact[i, j] = j == 0 ? x : 0.1 * x;
                single[i, j] = j == 0 ? x : 0.1f * x;
            }
        }

        var expected = new PCAlgorithm<double>(new CausalDiscoveryOptions()).DiscoverStructure(exact);
        var actual = new PCAlgorithm<float>(new CausalDiscoveryOptions()).DiscoverStructure(single);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                Assert.Equal(expected.GetEndpoints(i, j), actual.GetEndpoints(i, j));
    }

    private sealed class ScoringProbe : ScoreBasedBase<double>
    {
        public override string Name => nameof(ScoringProbe);

        public double Score(Matrix<double> data) => ComputeBIC(data, 0, new());

        protected override Matrix<double> DiscoverStructureCore(Matrix<double> data)
        {
            _ = Score(data);
            throw new InvalidOperationException("Simulate failure after statistics are cached.");
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ScoringOutsideDiscovery_SeesInPlaceEditsEvenAfterFailure(bool failFirst)
    {
        var data = new Matrix<double>(new double[,] { { -1, 0 }, { -1, 1 }, { 1, 0 }, { 1, 1 } });
        var probe = new ScoringProbe();
        double before = probe.Score(data);
        if (failFirst) Assert.Throws<InvalidOperationException>(() => probe.DiscoverStructure(data));
        for (int i = 0; i < data.Rows; i++) data[i, 0] *= 2;
        Assert.Equal(before - 4 * Math.Log(4), probe.Score(data), 12);
    }

    [Theory]
    [InlineData(CausalDiscoveryAlgorithmType.PC, EdgeEndpoint.Tail, CausalGraphKind.Cpdag)]
    [InlineData(CausalDiscoveryAlgorithmType.FCI, EdgeEndpoint.Circle, CausalGraphKind.Pag)]
    public void KernelIndependence_KeepsDependenceWithZeroLinearSlope(
        CausalDiscoveryAlgorithmType type, EdgeEndpoint mark, CausalGraphKind kind)
    {
        // X and X² are dependent but uncorrelated. A linear independence test removes this pair.
        var data = new Matrix<double>(128, 2);
        double[] samples = [-2, -1, 1, 2];
        for (int row = 0; row < data.Rows; row++)
        {
            double x = samples[row % samples.Length];
            data[row, 0] = x;
            data[row, 1] = x * x;
        }

        var options = new CausalDiscoveryOptions { IndependenceTest = ConditionalIndependenceTest.Kernel };
        var graph = CausalDiscoveryAlgorithmFactory<double>.Create(type, options).DiscoverStructure(data);
        Assert.Equal(kind, graph.Kind);
        Assert.Equal(2, graph.EdgeCount);
        Assert.Equal(1.0, graph.Density);
        foreach (var (i, j) in new[] { (0, 1), (1, 0) })
        {
            Assert.True(graph.HasEdge(i, j));
            Assert.Equal((mark, mark), graph.GetEndpoints(i, j));
            Assert.Equal(0.0, graph.GetEdgeWeight(i, j));
            Assert.Contains((i, j, 0.0), graph.GetEdges());
        }
        Assert.Empty(graph.GetEdges(0.001));

        // Resolving the direction keeps exactly the marked slot, including a zero coefficient.
        options.RequiredEdges = [(1, 0)];
        var directed = CausalDiscoveryAlgorithmFactory<double>.Create(type, options).DiscoverStructure(data);
        Assert.Equal((1, 0, 0.0), Assert.Single(directed.GetEdges()));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), directed.GetEndpoints(1, 0));
        Assert.Equal(new[] { 1 }, directed.GetParents(0));
        Assert.False(directed.HasEdge(0, 1));

        var linear = CausalDiscoveryAlgorithmFactory<double>.Create(type, new CausalDiscoveryOptions());
        Assert.Empty(linear.DiscoverStructure(data).GetEdges());
    }

    [Fact]
    public void KernelIndependence_DetectsVariationAtLargeOffsets()
    {
        const double offset = 1125899906842624.0; // 2^50
        var data = new double[128];
        for (int i = 0; i < 64; i++) data[2 * i] = data[2 * i + 1] = offset + (i % 2 == 0 ? 1 : -1);
        var test = new KernelIndependence(data, 64, 2);
        Assert.InRange(test.PValue(0, 1, Array.Empty<int>(), 0), 0.0, 0.001);
    }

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

    // The FCI cases are data on which causal-learn 0.1.4.8 gives the graph that the definition of Possible-D-SEP gives.
    // FCIAlgorithm lists where causal-learn departs from it, and PossibleDSep_HoldsWhatTheDefinitionSays has a graph on which
    // that shows.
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
            AssertMarks(marks, graph, $"{algorithm} case {k}");
        }
    }

    internal static void AssertMarks(int[][] marks, CausalGraph<double> graph, string name)
    {
        var endpoints = new[] { EdgeEndpoint.None, EdgeEndpoint.Tail, EdgeEndpoint.Arrow, EdgeEndpoint.Circle };
        Assert.Equal(marks.Length, graph.FeatureNames.Length);
        for (int from = 0; from < marks.Length; from++)
        {
            for (int to = 0; to < marks.Length; to++)
            {
                if (from == to) continue;
                // Pair marks describe both ends. A directed edge has only a cause-to-effect
                // entry in CausalGraph. Check both slots, even for an expected absent edge,
                // so an unexpected edge in the reverse slot cannot escape the comparison.
                var pair = (endpoints[marks[to][from]], endpoints[marks[from][to]]);
                var expected = pair == (EdgeEndpoint.Arrow, EdgeEndpoint.Tail)
                    ? (EdgeEndpoint.None, EdgeEndpoint.None)
                    : pair;
                var actual = graph.GetEndpoints(from, to);
                Assert.True(expected == actual, $"{name}, slot [{from},{to}] has {actual}, expected {expected}");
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
            bool forward = graph.HasEdge(from, to);
            Assert.NotEqual(forward, graph.HasEdge(to, from));
            // X and the noise have unit variance. The reverse slope is Cov(X, child) / Var(child).
            double expected = forward ? effect : effect / (effect * effect + 1);
            double actual = forward ? graph.GetEdgeWeight(from, to) : graph.GetEdgeWeight(to, from);
            Assert.InRange(actual, expected - 0.1, expected + 0.1);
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
    }

    [Theory]
    [InlineData(nameof(CausalDiscoveryOptions.MaxPathLength), CausalDiscoveryAlgorithmType.FCI)]
    [InlineData(nameof(CausalDiscoveryOptions.WeightDecay), CausalDiscoveryAlgorithmType.DAGMANonlinear)]
    public void OptionOfOneMethod_ThrowsForEveryOther(string option, CausalDiscoveryAlgorithmType owner)
    {
        var options = new CausalDiscoveryOptions();
        switch (option)
        {
            case nameof(CausalDiscoveryOptions.MaxPathLength): options.MaxPathLength = 5; break;
            default: options.WeightDecay = 0.1; break;
        }

        foreach (var type in CausalDiscoveryAlgorithmFactory<double>.GetAvailableAlgorithms())
        {
            if (type == owner)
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
    public async Task LaggedSummary_RefusesInterventions()
    {
        await Task.Yield();
        var data = Data(Item(Item(Fixture.Value, "lagged"), 0));
        var algorithm = new GrangerCausalityAlgorithm<double>();
        var graph = algorithm.DiscoverStructure(data);
        Assert.Throws<InvalidOperationException>(() => graph.ComputeInterventionalDistribution(0, 1.0, 1, data));
        var summary = Assert.IsType<LaggedCausalGraph<double>>(algorithm.LaggedGraph).ToSummaryGraph();
        Assert.Throws<InvalidOperationException>(() => summary.ComputeInterventionalDistribution(0, 1.0, 1, data));
        Assert.Throws<InvalidOperationException>(() => summary.GetErrorIndependencePValues(data));
    }
}
