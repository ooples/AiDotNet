using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Each sampler of GraphTrainingOptions through AiModelBuilder, each of its settings at another value, and the parts that a
/// user can supply.
/// </summary>
public class GraphBuilderSamplerTests
{
    private const int Nodes = 36;
    private const int FeatureCount = 4;
    private const int Classes = 3;

    // Three groups of twelve nodes: rings with chords, and one connection from each group to the next.
    private static GraphData<double> Graph(bool isolateNodeZero = false)
    {
        var random = new Random(1);
        var features = new Tensor<double>([Nodes, FeatureCount]);
        var graph = new Tensor<double>([Nodes, Nodes]);
        var labels = new Tensor<double>([Nodes, Classes]);
        void Connect(int a, int b)
        {
            if (isolateNodeZero && (a == 0 || b == 0)) return;
            graph[a, b] = graph[b, a] = 1.0;
        }

        for (int node = 0; node < Nodes; node++)
        {
            int group = node / 12;
            for (int j = 0; j < FeatureCount; j++) features[node, j] = random.NextDouble() - 0.5 + (j == group ? 1.0 : 0.0);
            for (int step = 1; step <= 3; step++) Connect(node, (group * 12) + ((node + step) % 12));
            labels[node, group] = 1.0;
        }

        // A hub, so that degrees differ.
        for (int node = 1; node < 12; node++) Connect(5, node == 5 ? 4 : node);
        Connect(3, 15);
        Connect(16, 30);
        return new GraphData<double>
        {
            NodeFeatures = features, AdjacencyMatrix = graph, NodeLabels = labels, TrainMask = Mask(node => node % 6 < 4),
            ValMask = Mask(node => node % 6 == 4), TestMask = Mask(node => node % 6 == 5),
        };
    }

    private static Tensor<double> Mask(Func<int, bool> selected)
        => new([Nodes], new Vector<double>(Enumerable.Range(0, Nodes).Select(node => selected(node) ? 1.0 : 0.0).ToArray()));

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: FeatureCount, outputSize: Classes);

    private static NeuralNetworkBase<double> Network(string name) => name switch
    {
        "GCN" => new GraphNeuralNetwork<double>(Architecture(), options: new GraphNeuralNetworkOptions { HiddenSize = 6, DropoutRate = 0.0, Seed = 5 }),
        "GraphSAGE" => new GraphSAGENetwork<double>(Architecture(), options: new GraphSAGEOptions { HiddenSize = 6, Seed = 5 }),
        "GraphSAGE LSTM" => new GraphSAGENetwork<double>(Architecture(), options: new GraphSAGEOptions
        {
            HiddenSize = 6, Seed = 5, AggregatorType = SAGEAggregatorType.Lstm, LstmHiddenSize = 4,
        }),
        // Without graph pooling it predicts nodes.
        "GIN" => new GraphIsomorphismNetwork<double>(Architecture(), options: new GraphIsomorphismNetworkOptions { GraphPooling = null, Seed = 5 }),
        "GAT" => new GraphAttentionNetwork<double>(Architecture(), options: new GraphAttentionNetworkOptions { Seed = 5 }),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static async Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
        GraphTrainingOptions? options, string network = "GCN", GraphData<double>? graph = null, int epochs = 4)
    {
        var model = Network(network);
        return await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(new InMemoryGraphDataLoader<double>(graph ?? Graph()), options)
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                model, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.02, MaxIterations = epochs }))
            .BuildAsync();
    }

    private static double[] Weights(AiModelResult<double, Tensor<double>, Tensor<double>> result)
        => (result.OptimizationResult.BestSolution ?? throw new InvalidOperationException("no model")).GetParameters().ToArray();

    private static async Task<double[]> Trained(GraphTrainingOptions? options, string network = "GCN", GraphData<double>? graph = null)
        => Weights(await Build(options, network, graph));

    private static double Difference(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
    }

    private static GraphTrainingOptions Options(string sampler) => sampler switch
    {
        "Neighbors" => new GraphTrainingOptions { NodeBatchSize = 8, NeighborSampleSizes = [3, 2], Seed = 2 },
        "NeighborsWithRepeats" => new GraphTrainingOptions
        {
            Sampler = GraphSamplerType.NeighborsWithRepeats, NodeBatchSize = 8, NeighborSampleSizes = [3, 2], Seed = 2,
        },
        "Clusters" => new GraphTrainingOptions { Sampler = GraphSamplerType.Clusters, ClusterCount = 6, Seed = 2 },
        "Custom" => new GraphTrainingOptions { Sampler = GraphSamplerType.Custom, CustomSampler = new EgoSampler(), Seed = 2 },
        _ => new GraphTrainingOptions
        {
            Sampler = GraphSamplerType.RandomSubgraph, SubgraphSize = 6, Seed = 2, SampleCoverage = 5,
            SubgraphMethod = (GraphSubgraphMethod)Enum.Parse(typeof(GraphSubgraphMethod), sampler),
            FrontierSize = sampler == "Frontier" ? 3 : null,
        },
    };

    /// <summary>One step for each fourth training node, with its neighbours.</summary>
    private sealed class EgoSampler : IGraphSampler
    {
        internal List<int> Epochs { get; } = [];

        internal List<double> Draws { get; } = [];

        public IEnumerable<GraphSample> SampleEpoch(GraphTopology graph, IReadOnlyList<int> trainingNodes, int epoch, Random random)
        {
            Epochs.Add(epoch);
            Draws.Add(random.NextDouble());
            foreach (int node in trainingNodes.Where((_, index) => index % 4 == epoch % 4))
                yield return new GraphSample([.. graph.GetNeighbors(node).Append(node).Distinct()], [node]);
        }
    }

    private sealed class FixedSampler(Func<GraphTopology, IReadOnlyList<int>, IEnumerable<GraphSample>> sample) : IGraphSampler
    {
        public IEnumerable<GraphSample> SampleEpoch(GraphTopology graph, IReadOnlyList<int> trainingNodes, int epoch, Random random)
            => sample(graph, trainingNodes);
    }

    private sealed class FixedClusterer(Func<GraphTopology, int, IReadOnlyList<int>> assign) : IGraphClusterer
    {
        internal int Calls { get; private set; }

        public IReadOnlyList<int> AssignClusters(GraphTopology graph, int clusterCount, Random random)
        {
            Calls++;
            return assign(graph, clusterCount);
        }
    }

    public static TheoryData<string, string> Runs()
    {
        var runs = new TheoryData<string, string>();
        foreach (string sampler in new[] { "Neighbors", "NeighborsWithRepeats", "Clusters", "Nodes", "Edges", "RandomWalks", "Frontier", "Custom" })
            runs.Add(sampler, "GCN");
        foreach (string network in new[] { "GraphSAGE", "GraphSAGE LSTM", "GIN", "GAT" })
        {
            runs.Add("NeighborsWithRepeats", network);
            runs.Add("Clusters", network);
            runs.Add("RandomWalks", network);
        }

        return runs;
    }

    [Theory]
    [MemberData(nameof(Runs))]
    public async Task EachSampler_TrainsRepeatably_AndTheResultPredictsTheSameAfterLoading(string sampler, string network)
    {
        var result = await Build(Options(sampler), network);
        var weights = Weights(result);
        Assert.All(weights, weight => Assert.False(double.IsNaN(weight) || double.IsInfinity(weight)));
        Assert.Equal(0.0, Difference(weights, await Trained(Options(sampler), network)));
        Assert.True(Difference(weights, await Trained(new GraphTrainingOptions { Seed = 2 }, network)) > 1e-6, "the whole graph gives the same");

        var graph = Graph();
        var predicted = result.Predict(graph.NodeFeatures).ToVector().ToArray();
        Assert.Equal(Nodes * Classes, predicted.Length);
        var loaded = new AiModelResult<double, Tensor<double>, Tensor<double>>();
        loaded.Deserialize(result.Serialize());
        Assert.Equal(0.0, Difference(predicted, loaded.Predict(graph.NodeFeatures).ToVector().ToArray()));
    }

    public static TheoryData<string, string> Settings() => new()
    {
        { "Neighbors", "Seed" }, { "Neighbors", "Shuffle" }, { "NeighborsWithRepeats", "Seed" }, { "NeighborsWithRepeats", "Shuffle" },
        { "NeighborsWithRepeats", "NodeBatchSize" }, { "NeighborsWithRepeats", "NeighborSampleSizes" }, { "NeighborsWithRepeats", "MaxNeighborsKept" },
        { "Clusters", "Seed" }, { "Clusters", "Shuffle" }, { "Clusters", "ClusterCount" }, { "Clusters", "ClustersPerBatch" },
        { "Clusters", "ClusterAssignments" }, { "Clusters", "Clusterer" }, { "Clusters", "HideHeldOutNodes" },
        { "RandomWalks", "Seed" }, { "RandomWalks", "SubgraphSize" }, { "RandomWalks", "WalkLength" }, { "RandomWalks", "SampleCoverage" },
        { "RandomWalks", "SampleCoverage0" }, { "RandomWalks", "StepsPerEpoch" }, { "RandomWalks", "SubgraphMethod" },
        { "Frontier", "FrontierSize" }, { "Frontier", "MaxFrontierDegree" }, { "Custom", "CustomSampler" },
    };

    [Theory]
    [MemberData(nameof(Settings))]
    public async Task EachSetting_ChangesTheTraining(string sampler, string setting)
    {
        var changed = Options(sampler);
        switch (setting)
        {
            case "Seed": changed.Seed = 3; break;
            case "Shuffle": changed.Shuffle = false; break;
            case "NodeBatchSize": changed.NodeBatchSize = 5; break;
            case "NeighborSampleSizes": changed.NeighborSampleSizes = [1, 2]; break;
            case "MaxNeighborsKept": changed.MaxNeighborsKept = 3; break;
            case "ClusterCount": changed.ClusterCount = 4; break;
            case "ClustersPerBatch": changed.ClustersPerBatch = 2; break;
            case "ClusterAssignments": changed.ClusterAssignments = [.. Enumerable.Range(0, Nodes).Select(node => node % 6)]; break;
            case "Clusterer": changed.Clusterer = new FixedClusterer((graph, count) => [.. Enumerable.Range(0, graph.NodeCount).Select(node => node % count)]); break;
            case "HideHeldOutNodes": changed.HideHeldOutNodes = true; break;
            case "SubgraphSize": changed.SubgraphSize = 9; break;
            case "WalkLength": changed.WalkLength = 1; break;
            case "SampleCoverage": changed.SampleCoverage = 20; break;
            case "SampleCoverage0": changed.SampleCoverage = 0; break;
            case "StepsPerEpoch": changed.StepsPerEpoch = 5; break;
            case "SubgraphMethod": changed.SubgraphMethod = GraphSubgraphMethod.Nodes; break;
            case "FrontierSize": changed.FrontierSize = 2; break;
            case "MaxFrontierDegree": changed.MaxFrontierDegree = 1; break;
            case "CustomSampler": changed.CustomSampler = new FixedSampler((graph, nodes) => [new GraphSample([.. nodes], [nodes[0]])]); break;
            default: throw new ArgumentOutOfRangeException(nameof(setting));
        }

        Assert.True(Difference(await Trained(Options(sampler)), await Trained(changed)) > 1e-9, $"{setting} has no effect");
        Assert.Equal(0.0, Difference(await Trained(changed), await Trained(new GraphTrainingOptions(changed))));
    }

    [Fact]
    public async Task OneClusterOrOneSampleWithEverything_IsTheWholeGraphStep()
    {
        var whole = await Trained(new GraphTrainingOptions());
        Assert.InRange(Difference(whole, await Trained(new GraphTrainingOptions { Sampler = GraphSamplerType.WholeGraph })), 0.0, 0.0);
        Assert.InRange(
            Difference(whole, await Trained(new GraphTrainingOptions { Sampler = GraphSamplerType.Clusters, ClusterCount = 1 })), 0.0, 1e-9);
        var everything = new FixedSampler((graph, nodes) => [new GraphSample([.. Enumerable.Range(0, graph.NodeCount)], nodes)]);
        var weighted = new FixedSampler((graph, nodes) =>
        [
            new GraphSample([.. Enumerable.Range(0, graph.NodeCount)], nodes)
            {
                Edges = [.. Enumerable.Range(0, graph.NodeCount).SelectMany(node => graph.GetNeighbors(node).SelectMany(other => new[] { (node, other), (node, other) }))],
                EdgeWeights = [.. Enumerable.Repeat(0.5, 2 * graph.EdgeCount)],
                LossWeights = [.. Enumerable.Repeat(1.0 / nodes.Count, nodes.Count)],
            },
        ]);
        foreach (var sampler in new[] { everything, weighted })
        {
            var options = new GraphTrainingOptions { Sampler = GraphSamplerType.Custom, CustomSampler = sampler };
            Assert.InRange(Difference(whole, await Trained(options)), 0.0, 1e-9);
        }
    }

    [Fact]
    public async Task CustomSampler_SeesEachEpochOnce_WithItsOwnRepeatableRandomNumbers()
    {
        EgoSampler first = new(), second = new();
        await Build(new GraphTrainingOptions { Sampler = GraphSamplerType.Custom, CustomSampler = first, Seed = 4 });
        await Build(new GraphTrainingOptions { Sampler = GraphSamplerType.Custom, CustomSampler = second, Seed = 4 });
        Assert.Equal([0, 1, 2, 3], first.Epochs);
        Assert.Equal(4, first.Draws.Distinct().Count());
        Assert.Equal(first.Draws, second.Draws);
    }

    public static TheoryData<string> WrongSamples() =>
    [
        "no steps", "node outside", "node twice", "nothing scored", "scored twice", "scored outside the step", "test node scored",
        "missing edge", "edge outside", "weights without edges", "edge weights", "loss weights", "infinite loss weight",
    ];

    [Theory]
    [MemberData(nameof(WrongSamples))]
    public async Task CustomSampler_WithAWrongSample_StopsTheBuildAndIsNamed(string mistake)
    {
        // Nodes 0 to 3 are training nodes and connected; 5 is a test node; 0 and 20 are not connected.
        var sample = mistake switch
        {
            "node outside" => new GraphSample([0, Nodes], [0]),
            "node twice" => new GraphSample([0, 1, 1], [0]),
            "nothing scored" => new GraphSample([0, 1], []),
            "scored twice" => new GraphSample([0, 1], [0, 0]),
            "scored outside the step" => new GraphSample([0, 1], [2]),
            "test node scored" => new GraphSample([0, 5], [5]),
            "missing edge" => new GraphSample([0, 20], [0]) { Edges = [(0, 20)] },
            "edge outside" => new GraphSample([0, 1], [0]) { Edges = [(0, 2)] },
            "weights without edges" => new GraphSample([0, 1], [0]) { EdgeWeights = [1.0] },
            "edge weights" => new GraphSample([0, 1], [0]) { Edges = [(0, 1)], EdgeWeights = [1.0, 1.0] },
            "loss weights" => new GraphSample([0, 1], [0]) { LossWeights = [1.0, 1.0] },
            "infinite loss weight" => new GraphSample([0, 1], [0]) { LossWeights = [double.PositiveInfinity] },
            _ => null,
        };
        var sampler = new FixedSampler((_, _) => sample is null ? [] : [sample]);
        var error = await Assert.ThrowsAsync<InvalidOperationException>(
            () => Build(new GraphTrainingOptions { Sampler = GraphSamplerType.Custom, CustomSampler = sampler }));
        Assert.Contains(nameof(FixedSampler), error.Message);
    }

    [Fact]
    public async Task Clusterer_IsCalledOnce_WithTheTrainingGraphOnly()
    {
        int seen = 0;
        var clusterer = new FixedClusterer((graph, count) =>
        {
            seen = graph.NodeCount;
            return [.. Enumerable.Range(0, graph.NodeCount).Select(node => node % count)];
        });
        await Build(new GraphTrainingOptions { Sampler = GraphSamplerType.Clusters, ClusterCount = 3, Clusterer = clusterer, HideHeldOutNodes = true });
        Assert.Equal((1, Nodes / 6 * 4), (clusterer.Calls, seen));

        foreach (var wrong in new Func<GraphTopology, int, IReadOnlyList<int>>[]
                 {
                     (_, _) => [0], (graph, count) => [.. Enumerable.Repeat(count, graph.NodeCount)],
                     (graph, _) => [.. Enumerable.Repeat(-1, graph.NodeCount)],
                 })
        {
            var error = await Assert.ThrowsAsync<InvalidOperationException>(
                () => Build(new GraphTrainingOptions { Sampler = GraphSamplerType.Clusters, Clusterer = new FixedClusterer(wrong) }));
            Assert.Contains(nameof(FixedClusterer), error.Message);
        }
    }

    [Fact]
    public async Task ClusterAssignments_KeepTheirNodes_WhenHeldOutNodesAreHidden()
    {
        var byGroup = Enumerable.Range(0, Nodes).Select(node => node / 12).ToArray();
        var assigned = new GraphTrainingOptions { Sampler = GraphSamplerType.Clusters, ClusterAssignments = byGroup, HideHeldOutNodes = true };
        // The training graph keeps two thirds of each group, in order.
        var same = new GraphTrainingOptions
        {
            Sampler = GraphSamplerType.Clusters, ClusterCount = 3, HideHeldOutNodes = true,
            Clusterer = new FixedClusterer((graph, _) => [.. Enumerable.Range(0, graph.NodeCount).Select(node => node / 8)]),
        };
        Assert.Equal(0.0, Difference(await Trained(assigned), await Trained(same)));
        await Assert.ThrowsAsync<ArgumentException>(
            () => Build(new GraphTrainingOptions { Sampler = GraphSamplerType.Clusters, ClusterAssignments = [0, 1] }));
    }

    [Theory]
    [InlineData("Neighbors")]
    [InlineData("Clusters")]
    [InlineData("Custom")]
    public async Task AModelThatPredictsWholeGraphs_RejectsSamplersOfNodes(string sampler)
    {
        var model = new GraphIsomorphismNetwork<double>(Architecture(), options: new GraphIsomorphismNetworkOptions { Seed = 5 });
        await Assert.ThrowsAsync<NotSupportedException>(() => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(new InMemoryGraphDataLoader<double>(Graph()), Options(sampler))
            .ConfigureModel(model)
            .BuildAsync());
    }

    [Fact]
    public async Task NeighborsWithRepeats_LeavesOutTrainingNodesWithoutNeighbours()
    {
        var graph = Graph(isolateNodeZero: true);
        var changed = Graph(isolateNodeZero: true);
        for (int j = 0; j < FeatureCount; j++) changed.NodeFeatures[0, j] += 5.0;
        // Without validation nodes the last epoch is returned, so only training decides the weights.
        foreach (var each in new[] { graph, changed })
        {
            each.ValMask = Mask(_ => false);
            each.TestMask = Mask(node => node % 6 >= 4);
        }

        Assert.Equal(
            0.0, Difference(await Trained(Options("NeighborsWithRepeats"), graph: graph), await Trained(Options("NeighborsWithRepeats"), graph: changed)));
        Assert.True(Difference(await Trained(Options("Neighbors"), graph: graph), await Trained(Options("Neighbors"), graph: changed)) > 1e-9);
    }

    [Theory]
    [InlineData(GraphSubgraphMethod.Nodes)]
    [InlineData(GraphSubgraphMethod.Edges)]
    [InlineData(GraphSubgraphMethod.RandomWalks)]
    [InlineData(GraphSubgraphMethod.Frontier)]
    public void RandomSubgraph_DrawsWithTheChancesOfThePaper(GraphSubgraphMethod method)
    {
        // A star: node 0 with four leaves, of which nodes 0 to 3 are training nodes, and the pair 5-6.
        var graph = new Tensor<double>([7, 7]);
        foreach (var (a, b) in new[] { (0, 1), (0, 2), (0, 3), (0, 4), (5, 6) }) graph[a, b] = graph[b, a] = 1.0;
        var options = new GraphTrainingOptions
        {
            Sampler = GraphSamplerType.RandomSubgraph, SubgraphMethod = method, SampleCoverage = 0,
            SubgraphSize = method == GraphSubgraphMethod.Frontier ? 2 : 1, FrontierSize = method == GraphSubgraphMethod.Frontier ? 1 : null,
            WalkLength = method == GraphSubgraphMethod.RandomWalks ? 1 : null,
        };
        options.Validate();
        var random = new Random(4);
        var sampler = new GraphSubgraphSampler<double>(new GraphEdges<double>(graph), [0, 1, 2, 3], options, random);
        const int draws = 40000;
        var counts = new int[7];
        for (int i = 0; i < draws; i++)
            foreach (int node in sampler.ForStep(i, random)) counts[node]++;

        double[] expected = method switch
        {
            // By degree among the training nodes: 4, 1, 1, 1.
            GraphSubgraphMethod.Nodes => [4 / 7.0, 1 / 7.0, 1 / 7.0, 1 / 7.0, 0, 0, 0],
            // 1 / 4 + 1 for each connection of the star, 1 + 1 for the pair, 7 in all.
            GraphSubgraphMethod.Edges => [5 / 7.0, 1.25 / 7, 1.25 / 7, 1.25 / 7, 1.25 / 7, 2 / 7.0, 2 / 7.0],
            // From node 0 to a leaf, or from a leaf to node 0. Both nodes are kept.
            GraphSubgraphMethod.RandomWalks => [1, 5 / 16.0, 5 / 16.0, 5 / 16.0, 1 / 16.0, 0, 0],
            // The one node of the frontier moves once and only its new place is kept.
            _ => [3 / 4.0, 1 / 16.0, 1 / 16.0, 1 / 16.0, 1 / 16.0, 0, 0],
        };
        // Five standard deviations of a share of 1/2.
        for (int node = 0; node < 7; node++) Assert.InRange((double)counts[node] / draws, expected[node] - 0.0125, expected[node] + 0.0125);
    }

    [Theory]
    [InlineData(400, 8)]
    [InlineData(1000, 25)]
    [InlineData(50, 49)]
    [InlineData(5, 9)]
    public void BuiltInClusters_AreBalancedAndCutFewConnections(int nodes, int clusters)
    {
        // Points in the plane, each connected to its nearest ones, in a random order.
        var random = new Random(6);
        var points = Enumerable.Range(0, nodes).Select(_ => (X: random.NextDouble(), Y: random.NextDouble())).ToArray();
        var targets = new List<int>();
        var sources = new List<int>();
        for (int node = 0; node < nodes; node++)
        {
            foreach (int other in Enumerable.Range(0, nodes).Where(other => other != node)
                .OrderBy(other => Math.Pow(points[other].X - points[node].X, 2) + Math.Pow(points[other].Y - points[node].Y, 2)).Take(6))
            {
                targets.Add(node);
                sources.Add(other);
            }
        }

        var assigned = GraphClusterPartitioner.Assign(targets, sources, nodes, clusters, new Random(1));
        var sizes = Enumerable.Range(0, clusters).Select(cluster => assigned.Count(own => own == cluster)).ToArray();
        Assert.Equal(nodes, sizes.Sum());
        Assert.InRange(sizes.Max(), 1, Math.Max((int)Math.Ceiling((double)nodes / clusters), (int)(1.03 * nodes / clusters)));
        if (nodes >= clusters) Assert.True(sizes.Min() > 0, "a cluster is empty");
        if (nodes < 100) return;
        double cut = (double)targets.Where((target, edge) => assigned[target] != assigned[sources[edge]]).Count() / targets.Count;
        // A division at random cuts 1 - 1/clusters of the connections.
        Assert.InRange(cut, 0.0, 0.35);
    }

    [Fact]
    public void Options_RejectSettingsThatTheSamplerWouldIgnoreOrMiss()
    {
        const GraphSamplerType clusters = GraphSamplerType.Clusters, subgraph = GraphSamplerType.RandomSubgraph, repeats = GraphSamplerType.NeighborsWithRepeats;
        foreach (var options in new GraphTrainingOptions[]
                 {
                     new() { Sampler = (GraphSamplerType)9 }, new() { Sampler = GraphSamplerType.Neighbors }, new() { Sampler = repeats },
                     new() { Sampler = GraphSamplerType.WholeGraph, NodeBatchSize = 4 }, new() { Sampler = clusters, NodeBatchSize = 4 },
                     new() { MaxNeighborsKept = 5 }, new() { NodeBatchSize = 4, MaxNeighborsKept = 5 },
                     new() { Sampler = repeats, NodeBatchSize = 4, MaxNeighborsKept = 0 },
                     new() { Sampler = repeats, NodeBatchSize = 4, NeighborSampleSizes = [-1] },
                     new() { Sampler = repeats, NodeBatchSize = 4, NeighborSampleSizes = [6], MaxNeighborsKept = 5 },
                     new() { ClusterCount = 3 }, new() { ClustersPerBatch = 3 }, new() { ClusterAssignments = [0] },
                     new() { Clusterer = new FixedClusterer((_, _) => []) },
                     new() { Sampler = clusters, ClusterCount = 0 }, new() { Sampler = clusters, ClustersPerBatch = 0 },
                     new() { Sampler = clusters, ClusterAssignments = [0, -1] }, new() { Sampler = clusters, ClusterAssignments = [0, 2], ClusterCount = 2 },
                     new() { Sampler = clusters, ClusterAssignments = [0], Clusterer = new FixedClusterer((_, _) => []) },
                     new() { Sampler = subgraph }, new() { SubgraphSize = 5 }, new() { SubgraphMethod = GraphSubgraphMethod.Nodes },
                     new() { SampleCoverage = 5 }, new() { StepsPerEpoch = 5 }, new() { WalkLength = 1 }, new() { FrontierSize = 1 },
                     new() { Sampler = subgraph, SubgraphSize = 0 }, new() { Sampler = subgraph, SubgraphSize = 5, WalkLength = -1 },
                     new() { Sampler = subgraph, SubgraphSize = 5, SampleCoverage = -1 }, new() { Sampler = subgraph, SubgraphSize = 5, StepsPerEpoch = 0 },
                     new() { Sampler = subgraph, SubgraphSize = 5, SubgraphMethod = (GraphSubgraphMethod)9 },
                     new() { Sampler = subgraph, SubgraphSize = 5, SubgraphMethod = GraphSubgraphMethod.Nodes, WalkLength = 1 },
                     new() { Sampler = subgraph, SubgraphSize = 5, FrontierSize = 1 }, new() { Sampler = subgraph, SubgraphSize = 5, MaxFrontierDegree = 1 },
                     new() { Sampler = subgraph, SubgraphSize = 5, SubgraphMethod = GraphSubgraphMethod.Frontier },
                     new() { Sampler = subgraph, SubgraphSize = 5, SubgraphMethod = GraphSubgraphMethod.Frontier, FrontierSize = 6 },
                     new() { Sampler = subgraph, SubgraphSize = 5, SubgraphMethod = GraphSubgraphMethod.Frontier, FrontierSize = 2, MaxFrontierDegree = 0 },
                     new() { Sampler = subgraph, SubgraphSize = 5, Shuffle = false },
                     new() { Sampler = GraphSamplerType.Custom }, new() { CustomSampler = new EgoSampler() },
                     new() { Sampler = GraphSamplerType.Custom, CustomSampler = new EgoSampler(), Shuffle = true },
                 })
        {
            Assert.Throws<ArgumentException>(options.Validate);
        }

        new GraphTrainingOptions { Sampler = clusters, ClusterAssignments = [0, 0], ClusterCount = 2 }.Validate();
    }

    [Fact]
    public void Defaults_AreThoseOfTheOfficialPrograms()
    {
        var options = new GraphTrainingOptions { Sampler = GraphSamplerType.RandomSubgraph, SubgraphSize = 10 };
        // GraphSAINT: training nodes over walks times steps, rounded up.
        Assert.Equal(6, GraphSubgraphSampler<double>.StepsPerEpoch(options, 101));
        options.SubgraphMethod = GraphSubgraphMethod.Edges;
        Assert.Equal(6, GraphSubgraphSampler<double>.StepsPerEpoch(options, 101));
        options.SubgraphMethod = GraphSubgraphMethod.Nodes;
        Assert.Equal(11, GraphSubgraphSampler<double>.StepsPerEpoch(options, 101));
        Assert.Equal(128, GraphTrainingOptions.DefaultMaxNeighborsKept);
    }

    [Fact]
    public void Topology_ListsTheSourcesOfEachTarget_AndRejectsUnknownNodes()
    {
        var graph = new GraphTopology(3, [2, 0, 2], [0, 1, 1]);
        Assert.Equal((3, 3), (graph.NodeCount, graph.EdgeCount));
        Assert.Equal([1], graph.GetNeighbors(0));
        Assert.Empty(graph.GetNeighbors(1));
        Assert.Equal([0, 1], graph.GetNeighbors(2));
        Assert.Throws<ArgumentOutOfRangeException>(() => graph.GetNeighbors(3));
        Assert.Throws<ArgumentException>(() => new GraphTopology(2, [2], [0]));
        Assert.Throws<ArgumentException>(() => new GraphTopology(2, [0, 1], [0]));
    }
}
