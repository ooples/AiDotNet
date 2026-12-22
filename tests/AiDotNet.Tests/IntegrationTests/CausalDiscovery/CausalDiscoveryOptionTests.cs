using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.ConstraintBased;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// The options of PC, FCI and DAGMA Linear at other values than the default. Reference results are in
/// ReferenceData/causal_options_reference.json (scripts/reference-fixtures/causal_options.py).
/// </summary>
public class CausalDiscoveryOptionTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "CausalDiscovery", "ReferenceData",
        "causal_options_reference.json"))));

    private static JToken Item(JToken token, object key)
        => token[key] ?? throw new InvalidDataException($"The fixture has no '{key}'.");

    private static TValue Read<TValue>(JToken token, object key) where TValue : class
        => Item(token, key).ToObject<TValue>() ?? throw new InvalidDataException($"The fixture's '{key}' is empty.");

    private static double[][] Rows(JToken testCase, string key = "data") => Read<double[][]>(testCase, key);

    private static Matrix<double> ToMatrix(double[][] rows, int[]? columns = null)
    {
        columns ??= Enumerable.Range(0, rows[0].Length).ToArray();
        var data = new Matrix<double>(rows.Length, columns.Length);
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++)
                data[i, j] = rows[i][columns[j]];
        return data;
    }

    private static (int From, int To)[]? Edges(JToken testCase, string key)
    {
        var edges = Read<int[][]>(testCase, key);
        return edges.Length == 0 ? null : edges.Select(e => (e[0], e[1])).ToArray();
    }

    private static TEnum? Named<TEnum>(JToken testCase, string key) where TEnum : struct
        => (string?)testCase[key] is { } name ? (TEnum)Enum.Parse(typeof(TEnum), name) : null;

    [Fact(Timeout = 120000)]
    public async Task EveryPriorityTestAndKnownEdge_GivesCausalLearnsGraph()
    {
        await Task.Yield();
        var cases = Item(Fixture.Value, "graphs").ToList();
        Assert.Equal(12, cases.Count);
        var endpoints = new[] { EdgeEndpoint.None, EdgeEndpoint.Tail, EdgeEndpoint.Arrow, EdgeEndpoint.Circle };
        foreach (var testCase in cases)
        {
            var options = new CausalDiscoveryOptions
            {
                ColliderPriority = Named<ColliderPriority>(testCase, "priority"),
                IndependenceTest = Named<ConditionalIndependenceTest>(testCase, "test"),
                RequiredEdges = Edges(testCase, "required"),
                ForbiddenEdges = Edges(testCase, "forbidden"),
            };
            bool isPc = (string?)testCase["algorithm"] == "PC";
            string name = $"{testCase["algorithm"]} {testCase["priority"]} {testCase["test"]}";
            CausalDiscoveryBase<double> Method(CausalDiscoveryOptions? chosen)
                => isPc ? new PCAlgorithm<double>(chosen) : new FCIAlgorithm<double>(chosen);
            var data = ToMatrix(Rows(testCase));

            AssertMarks(Read<int[][]>(testCase, "marks"), Method(options).DiscoverStructure(data), name);
            AssertMarks(Read<int[][]>(testCase, "default"), Method(null).DiscoverStructure(data), name + " by default");
        }

        // Without this the options could be ignored and still match.
        Assert.All(cases, c => Assert.False(JToken.DeepEquals(Item(c, "marks"), Item(c, "default"))));

        void AssertMarks(int[][] marks, CausalGraph<double> graph, string name)
        {
            for (int i = 0; i < marks.Length; i++)
            {
                for (int j = i + 1; j < marks.Length; j++)
                {
                    // A directed edge is stored from its cause only.
                    var (from, to) = marks[i][j] == 1 && marks[j][i] == 2 ? (j, i) : (i, j);
                    var expected = (endpoints[marks[to][from]], endpoints[marks[from][to]]);
                    Assert.True(expected == graph.GetEndpoints(from, to),
                        $"{name}, edge {from}-{to}: {graph.GetEndpoints(from, to)}, reference {expected}");
                }
            }
        }
    }

    /// <summary>causal-learn drops small eigenvalues in the kernel test, which moves its p-value by up to about 3e-5.</summary>
    [Fact(Timeout = 120000)]
    public async Task PValues_EqualCausalLearns()
    {
        await Task.Yield();
        foreach (var testCase in Item(Fixture.Value, "pValues"))
        {
            var rows = Rows(testCase);
            var values = rows.SelectMany(r => r).ToArray();
            var kind = Named<ConditionalIndependenceTest>(testCase, "test");
            IIndependenceTest test = kind == ConditionalIndependenceTest.Kernel
                ? new KernelIndependence(values, rows.Length, rows[0].Length)
                : new CountIndependence(values, rows.Length, rows[0].Length, kind == ConditionalIndependenceTest.GSquare);
            double tolerance = kind == ConditionalIndependenceTest.Kernel ? 5e-5 : 1e-12;
            foreach (var query in Item(testCase, "queries"))
            {
                var given = Read<int[]>(query, "given");
                double p = test.PValue((int)Item(query, "i"), (int)Item(query, "j"), given, given.Length);
                Assert.InRange(p - (double)Item(query, "p"), -tolerance, tolerance);
            }
        }
    }

    [Fact]
    public void AConstantColumn_IsIndependentOfEverything()
    {
        var random = new Random(3);
        var values = new double[40 * 3];
        for (int i = 0; i < 40; i++)
        {
            values[i * 3] = random.NextDouble();
            values[(i * 3) + 1] = 0.1;
            values[(i * 3) + 2] = random.NextDouble();
        }

        foreach (IIndependenceTest test in new IIndependenceTest[]
        {
            new KernelIndependence(values, 40, 3), new CountIndependence(values, 40, 3, false),
            new CountIndependence(values, 40, 3, true),
        })
        {
            Assert.Equal(1, test.PValue(0, 1, Array.Empty<int>(), 0));
            Assert.Equal(1, test.PValue(0, 1, new[] { 2 }, 1));
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task DagmaLinear_EqualsTheReference(int run)
    {
        await Task.Yield();
        var reference = Item(Item(Fixture.Value, "dagma"), run);
        var forbidden = Edges(reference, "forbidden");
        var graph = new DAGMALinear<double>(new CausalDiscoveryOptions
        {
            LossType = (string?)reference["loss"],
            SparsityPenalty = (double?)reference["lambda1"],
            LearningRate = (double?)reference["learningRate"],
            MaxIterations = (int?)reference["iterations"],
            RequiredEdges = Edges(reference, "required"),
            ForbiddenEdges = forbidden,
            EdgeThreshold = 0,
        }).DiscoverStructure(ToMatrix(Rows(reference)));

        // The reference returns weights that may still form a cycle; AiDotNet drops the weakest edges that close one.
        var weights = Rows(reference, "weights");
        int kept = 0;
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                if (graph.AdjacencyMatrix[i, j] == 0) continue;
                kept++;
                Assert.Equal(weights[i][j], graph.AdjacencyMatrix[i, j], 8);
            }
        }

        Assert.Equal(6 - (forbidden is null ? 0 : 1), kept);
    }

    [Fact(Timeout = 120000)]
    public async Task OrderIndependentOrientation_GivesOneGraphForEveryColumnOrder()
    {
        await Task.Yield();
        var rows = Rows(Fixture.Value, "contradicting");
        int count = rows[0].Length;
        var orders = Enumerable.Range(0, count).Select(shift => Enumerable.Range(0, count).Select(k => (k + shift) % count).ToArray())
            .Concat(new[] { Enumerable.Range(0, count).Reverse().ToArray() }).ToList();

        int Graphs(bool? independent) => orders.Select(order =>
        {
            var graph = new FCIAlgorithm<double>(new CausalDiscoveryOptions { OrderIndependentOrientation = independent })
                .DiscoverStructure(ToMatrix(rows, order));
            var place = Enumerable.Range(0, count).Select(v => Array.IndexOf(order, v)).ToArray();
            var ends = new List<string>();
            for (int i = 0; i < count; i++)
            {
                for (int j = i + 1; j < count; j++)
                {
                    var (atFrom, atTo) = graph.GetEndpoints(place[i], place[j]);
                    if (atFrom == EdgeEndpoint.None)
                    {
                        // A directed edge is stored from its cause only.
                        var (cause, effect) = graph.GetEndpoints(place[j], place[i]);
                        (atFrom, atTo) = (effect, cause);
                    }

                    ends.Add($"{atFrom}-{atTo}");
                }
            }

            return string.Join(" ", ends);
        }).Distinct().Count();

        Assert.True(Graphs(null) > 1, "The data no longer show that the default depends on the order.");
        Assert.Equal(1, Graphs(true));
    }

    [Fact]
    public void AForbiddenEdge_LeavesAHiddenCauseOpenOnlyWhenAsked()
    {
        var random = new Random(7);
        var data = new Matrix<double>(200, 2);
        for (int i = 0; i < 200; i++)
        {
            data[i, 0] = random.NextDouble();
            data[i, 1] = data[i, 0] + (0.3 * random.NextDouble());
        }

        (EdgeEndpoint, EdgeEndpoint) Ends(int from, int to, CausalDiscoveryOptions options)
            => new FCIAlgorithm<double>(options).DiscoverStructure(data).GetEndpoints(from, to);

        Assert.Equal((EdgeEndpoint.Circle, EdgeEndpoint.Circle), Ends(0, 1, new CausalDiscoveryOptions()));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), Ends(1, 0, new CausalDiscoveryOptions { ForbiddenEdges = [(0, 1)] }));
        Assert.Equal((EdgeEndpoint.Arrow, EdgeEndpoint.Circle), Ends(0, 1, new CausalDiscoveryOptions
        {
            ForbiddenEdges = [(0, 1)],
            ForbiddenEdgesAllowHiddenCauses = true,
        }));
        Assert.Equal((EdgeEndpoint.Tail, EdgeEndpoint.Arrow), Ends(1, 0, new CausalDiscoveryOptions
        {
            RequiredEdges = [(1, 0)],
            ForbiddenEdgesAllowHiddenCauses = true,
        }));
    }

    [Fact]
    public void ImpossibleKnowledgeAndValues_Throw()
    {
        foreach (var options in new[]
        {
            new CausalDiscoveryOptions { RequiredEdges = [(0, 1)], ForbiddenEdges = [(0, 1)] },
            new CausalDiscoveryOptions { RequiredEdges = [(0, 1), (1, 2), (2, 0)] },
            new CausalDiscoveryOptions { ForbiddenEdges = [(1, 1)] },
            new CausalDiscoveryOptions { ForbiddenEdges = [(-1, 1)] },
        })
        {
            Assert.Throws<ArgumentException>(() => new PCAlgorithm<double>(options));
            Assert.Throws<ArgumentException>(() => new FCIAlgorithm<double>(options));
            Assert.Throws<ArgumentException>(() => new DAGMALinear<double>(options));
        }

        var data = ToMatrix(Rows(Fixture.Value, "contradicting"));
        var beyond = new CausalDiscoveryOptions { RequiredEdges = [(0, 7)] };
        Assert.Throws<ArgumentException>(() => new PCAlgorithm<double>(beyond).DiscoverStructure(data));
        Assert.Throws<ArgumentException>(() => new DAGMALinear<double>(beyond).DiscoverStructure(data));

        Assert.ThrowsAny<ArgumentException>(
            () => new PCAlgorithm<double>(new CausalDiscoveryOptions { ColliderPriority = (ColliderPriority)9 }));
        Assert.ThrowsAny<ArgumentException>(
            () => new FCIAlgorithm<double>(new CausalDiscoveryOptions { IndependenceTest = (ConditionalIndependenceTest)9 }));
        Assert.Throws<ArgumentException>(() => new DAGMALinear<double>(new CausalDiscoveryOptions { LossType = "poisson" }));
        Assert.Throws<ArgumentException>(
            () => new DAGMALinear<double>(new CausalDiscoveryOptions { LossType = "logistic" }).DiscoverStructure(data));
    }

    [Theory]
    [InlineData(nameof(CausalDiscoveryOptions.ColliderPriority), new[] { CausalDiscoveryAlgorithmType.PC })]
    [InlineData(nameof(CausalDiscoveryOptions.IndependenceTest),
        new[] { CausalDiscoveryAlgorithmType.PC, CausalDiscoveryAlgorithmType.FCI })]
    [InlineData(nameof(CausalDiscoveryOptions.RequiredEdges), new[]
    {
        CausalDiscoveryAlgorithmType.PC, CausalDiscoveryAlgorithmType.FCI, CausalDiscoveryAlgorithmType.DAGMALinear,
    })]
    [InlineData(nameof(CausalDiscoveryOptions.ForbiddenEdges), new[]
    {
        CausalDiscoveryAlgorithmType.PC, CausalDiscoveryAlgorithmType.FCI, CausalDiscoveryAlgorithmType.DAGMALinear,
        CausalDiscoveryAlgorithmType.CAMUV,
    })]
    [InlineData(nameof(CausalDiscoveryOptions.OrderIndependentOrientation), new[] { CausalDiscoveryAlgorithmType.FCI })]
    [InlineData(nameof(CausalDiscoveryOptions.ForbiddenEdgesAllowHiddenCauses), new[] { CausalDiscoveryAlgorithmType.FCI })]
    public void AnOption_IsCopied_AndThrowsForMethodsWithoutIt(string option, CausalDiscoveryAlgorithmType[] owners)
    {
        var property = typeof(CausalDiscoveryOptions).GetProperty(option) ?? throw new InvalidOperationException(option);
        object value = option switch
        {
            nameof(CausalDiscoveryOptions.ColliderPriority) => ColliderPriority.Overwrite,
            nameof(CausalDiscoveryOptions.IndependenceTest) => ConditionalIndependenceTest.Kernel,
            nameof(CausalDiscoveryOptions.RequiredEdges) or nameof(CausalDiscoveryOptions.ForbiddenEdges)
                => new (int From, int To)[] { (0, 1) },
            _ => true,
        };
        var options = new CausalDiscoveryOptions();
        property.SetValue(options, value);
        Assert.Equal(value, property.GetValue(new CausalDiscoveryOptions(options)));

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
}
