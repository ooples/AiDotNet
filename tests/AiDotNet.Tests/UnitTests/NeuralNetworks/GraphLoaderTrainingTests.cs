using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Graphs.Extensions;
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
/// Trains a graph network through AiModelBuilder on whole graphs, on sampled nodes and on several graphs.
/// </summary>
public class GraphLoaderTrainingTests
{
    private const int FeatureCount = 4;
    private const int Classes = 3;
    private const int Epochs = 4;

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: FeatureCount, outputSize: Classes);

    private static GraphSAGENetwork<double> Create()
        => new(Architecture(), options: new GraphSAGEOptions { HiddenSize = 6, Seed = 5 });

    // Rings with chords, so that every node has neighbours and the sizes can differ.
    private static GraphData<double> Graph(int nodes, int seed)
    {
        var random = new Random(seed);
        var features = new Tensor<double>([nodes, FeatureCount]);
        var adjacency = new Tensor<double>([nodes, nodes]);
        var labels = new Tensor<double>([nodes, Classes]);
        for (int i = 0; i < nodes; i++)
        {
            for (int j = 0; j < FeatureCount; j++) features[i, j] = random.NextDouble() - 0.5;
            adjacency[i, (i + 1) % nodes] = 1.0;
            adjacency[i, (i + 2) % nodes] = 1.0;
            labels[i, random.Next(Classes)] = 1.0;
        }

        return new GraphData<double> { NodeFeatures = features, AdjacencyMatrix = adjacency, NodeLabels = labels };
    }

    private static Tensor<double> Mask(int nodes, Func<int, bool> selected)
        => new([nodes], new Vector<double>(Enumerable.Range(0, nodes).Select(i => selected(i) ? 1.0 : 0.0).ToArray()));

    private static GraphData<double> Masked(int nodes, int seed, Func<int, bool> train, Func<int, bool> validation, Func<int, bool> test)
    {
        var graph = Graph(nodes, seed);
        graph.TrainMask = Mask(nodes, train);
        graph.ValMask = Mask(nodes, validation);
        graph.TestMask = Mask(nodes, test);
        return graph;
    }

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam(GraphSAGENetwork<double> network) => new(
        network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = 0.02, MaxIterations = Epochs, BatchSize = 8,
        });

    private static Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
        IGraphDataLoader<double> loader, GraphTrainingOptions? options = null)
    {
        var network = Create();
        return new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(Adam(network))
            .ConfigureDataLoader(loader, options)
            .BuildAsync();
    }

    // The same training without the builder.
    private static GraphSAGENetwork<double> TrainDirectly(GraphData<double> graph, bool[]? mask)
    {
        var network = Create();
        network.SetBaseTrainOptimizer(Adam(network));
        network.TrainOnGraph(
            graph.NodeFeatures, graph.AdjacencyMatrix ?? throw new InvalidOperationException("no graph"),
            graph.NodeLabels ?? throw new InvalidOperationException("no labels"), mask, Epochs);
        return network;
    }

    private static double Difference(Tensor<double> a, Tensor<double> b)
    {
        Assert.Equal(a.Shape.ToArray(), b.Shape.ToArray());
        return a.ToVector().ToArray().Zip(b.ToVector().ToArray(), (x, y) => Math.Abs(x - y)).Max();
    }

    [Fact]
    public async Task WholeGraph_TrainsOnTheMaskedNodesOnly()
    {
        var graph = Masked(12, 1, i => i < 8, _ => false, i => i >= 8);
        var result = await Build(new InMemoryGraphDataLoader<double>(graph), new GraphTrainingOptions { HideHeldOutNodes = false });
        var direct = TrainDirectly(graph, Enumerable.Range(0, 12).Select(i => i < 8).ToArray());
        Assert.InRange(Difference(direct.Predict(graph.NodeFeatures), result.Predict(graph.NodeFeatures)), 0.0, 1e-9);
        Assert.True(Difference(Create().Predict(graph.NodeFeatures), result.Predict(graph.NodeFeatures)) > 1e-6, "nothing was trained");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TestLabels_NeverInfluenceTrainingOrTheReturnedEpoch(bool sampled)
    {
        var options = sampled ? new GraphTrainingOptions { NodeBatchSize = 3, Seed = 2 } : null;
        GraphData<double> Data(bool otherTestLabels)
        {
            var graph = Masked(12, 1, i => i < 6, i => i is >= 6 and < 9, i => i >= 9);
            if (otherTestLabels)
            {
                var labels = graph.NodeLabels ?? throw new InvalidOperationException("no labels");
                for (int node = 9; node < 12; node++)
                    for (int c = 0; c < Classes; c++)
                        labels[node, c] = 1.0 - labels[node, c];
            }

            return graph;
        }

        var graph = Data(false);
        var first = await Build(new InMemoryGraphDataLoader<double>(graph), options);
        var second = await Build(new InMemoryGraphDataLoader<double>(Data(true)), options);
        Assert.Equal(0.0, Difference(first.Predict(graph.NodeFeatures), second.Predict(graph.NodeFeatures)));
        Assert.Equal(first.ReturnedEpoch, second.ReturnedEpoch);
        Assert.Equal([3, Classes], first.OptimizationResult.TestResult.Y.Shape.ToArray());
    }

    [Theory]
    [InlineData(null, null)]
    [InlineData(null, 3)]
    [InlineData(true, null)]
    [InlineData(true, 3)]
    public async Task HiddenNodes_CannotInfluenceTraining(bool? hide, int? nodeBatchSize)
    {
        var options = new GraphTrainingOptions { HideHeldOutNodes = hide, NodeBatchSize = nodeBatchSize, Seed = 2 };
        var first = await Build(new InMemoryGraphDataLoader<double>(WithHeldOutNodes(0.0)), options);
        var second = await Build(new InMemoryGraphDataLoader<double>(WithHeldOutNodes(7.0)), options);
        Assert.Equal(Weights(first), Weights(second));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(3)]
    public async Task VisibleNodes_InfluenceTrainingThroughTheirFeatures(int? nodeBatchSize)
    {
        var options = new GraphTrainingOptions { HideHeldOutNodes = false, NodeBatchSize = nodeBatchSize, Seed = 2 };
        var first = await Build(new InMemoryGraphDataLoader<double>(WithHeldOutNodes(0.0)), options);
        var second = await Build(new InMemoryGraphDataLoader<double>(WithHeldOutNodes(7.0)), options);
        Assert.NotEqual(Weights(first), Weights(second));
    }

    // Null validates on the full graph as the authors do; true keeps the test nodes out of the validation graph too.
    [Theory]
    [InlineData(null, true)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void TestNodes_AffectValidationUnlessHiddenExplicitly(bool? hide, bool affected)
    {
        Tensor<double> Validation(GraphData<double> graph)
        {
            var network = Create();
            var set = new GraphTrainingSet<double>(
                [graph], new GraphTrainingOptions { HideHeldOutNodes = hide }, modelSeed: 1, hideHeldOutNodes: hide ?? true,
                wholeGraphs: false, graphLabels: null, layers: network.Layers);
            var (features, labels, predictions) = set.Evaluate(GraphSplit.Validation, network.Forward);
            var expected = graph.NodeLabels ?? throw new InvalidOperationException("no labels");
            for (int row = 0; row < 3; row++)
            {
                for (int j = 0; j < FeatureCount; j++) Assert.Equal(graph.NodeFeatures[4 + row, j], features[row, j]);
                for (int c = 0; c < Classes; c++) Assert.Equal(expected[4 + row, c], labels[row, c]);
            }

            return predictions;
        }

        // The test nodes come before the validation nodes, so hiding them moves every validation row.
        var plain = Masked(12, 1, i => i >= 7, i => i is >= 4 and < 7, i => i < 4);
        var other = Masked(12, 1, i => i >= 7, i => i is >= 4 and < 7, i => i < 4);
        var graphOfOther = other.AdjacencyMatrix ?? throw new InvalidOperationException("no graph");
        for (int node = 0; node < 4; node++)
        {
            for (int j = 0; j < FeatureCount; j++) other.NodeFeatures[node, j] += 7.0;
            graphOfOther[5, node] = 1.0;
        }

        Assert.Equal(affected, Difference(Validation(plain), Validation(other)) > 0.0);
    }

    // Changes everything about the four held-out nodes: features, labels and connections. Without validation nodes the
    // last epoch is returned, so only training decides the weights.
    private static GraphData<double> WithHeldOutNodes(double change)
    {
        var graph = Masked(12, 1, i => i < 8, _ => false, i => i >= 8);
        if (change == 0.0) return graph;
        var adjacency = graph.AdjacencyMatrix ?? throw new InvalidOperationException("no graph");
        var labels = graph.NodeLabels ?? throw new InvalidOperationException("no labels");
        for (int node = 8; node < 12; node++)
        {
            for (int j = 0; j < FeatureCount; j++) graph.NodeFeatures[node, j] += change;
            for (int c = 0; c < Classes; c++) labels[node, c] = 1.0 - labels[node, c];
            for (int other = 0; other < 8; other++)
            {
                adjacency[node, other] = 1.0;
                adjacency[other, node] = 1.0;
            }
        }

        return graph;
    }

    private static double[] Weights(AiModelResult<double, Tensor<double>, Tensor<double>> result)
        => (result.OptimizationResult.BestSolution ?? throw new InvalidOperationException("no model")).GetParameters().ToArray();

    [Fact]
    public async Task WithoutMasks_TheNodesAreSplitSeventyFifteenFifteen()
    {
        var result = await Build(new InMemoryGraphDataLoader<double>(Graph(20, 1)));
        Assert.Equal(14, result.OptimizationResult.TrainingResult.Y.Shape[0]);
        Assert.Equal(3, result.OptimizationResult.ValidationResult.Y.Shape[0]);
        Assert.Equal(3, result.OptimizationResult.TestResult.Y.Shape[0]);
    }

    [Fact]
    public async Task IncompleteOrOverlappingMasks_Throw()
    {
        var partial = Graph(12, 1);
        partial.TrainMask = Mask(12, i => i < 6);
        await Assert.ThrowsAsync<InvalidOperationException>(() => Build(new InMemoryGraphDataLoader<double>(partial)));

        var overlapping = Masked(12, 1, i => i < 8, i => i == 7, i => i > 8);
        await Assert.ThrowsAsync<InvalidOperationException>(() => Build(new InMemoryGraphDataLoader<double>(overlapping)));
    }

    [Fact]
    public async Task SampledNodes_EqualTheWholeGraph_WhenNothingIsLeftOut()
    {
        var graph = Masked(12, 1, i => i < 8, _ => false, i => i >= 8);
        var whole = await Build(new InMemoryGraphDataLoader<double>(graph));
        var sampled = await Build(
            new InMemoryGraphDataLoader<double>(graph), new GraphTrainingOptions { NodeBatchSize = 12, NeighborSampleSizes = [-1] });
        Assert.InRange(Difference(whole.Predict(graph.NodeFeatures), sampled.Predict(graph.NodeFeatures)), 0.0, 1e-9);
    }

    [Theory]
    [InlineData("NodeBatchSize")]
    [InlineData("NeighborSampleSizes")]
    [InlineData("Shuffle")]
    [InlineData("Seed")]
    [InlineData("HideHeldOutNodes")]
    public async Task EachOption_ChangesTheTraining(string option)
    {
        var changed = new GraphTrainingOptions { NodeBatchSize = 3, NeighborSampleSizes = [-1], Shuffle = true, Seed = 2 };
        var plain = new GraphTrainingOptions(changed);
        switch (option)
        {
            case "NodeBatchSize": changed.NodeBatchSize = 5; break;
            case "NeighborSampleSizes": changed.NeighborSampleSizes = [1]; break;
            case "Shuffle": changed.Shuffle = false; break;
            case "Seed": changed.Seed = 3; break;
            case "HideHeldOutNodes": changed.HideHeldOutNodes = false; break;
        }

        var graph = Masked(12, 1, i => i < 8, _ => false, i => i >= 8);
        var first = await Build(new InMemoryGraphDataLoader<double>(graph), plain);
        var again = await Build(new InMemoryGraphDataLoader<double>(graph), plain);
        var other = await Build(new InMemoryGraphDataLoader<double>(graph), changed);
        Assert.Equal(0.0, Difference(first.Predict(graph.NodeFeatures), again.Predict(graph.NodeFeatures)));
        Assert.True(Difference(first.Predict(graph.NodeFeatures), other.Predict(graph.NodeFeatures)) > 1e-9, $"{option} has no effect");
    }

    [Fact]
    public async Task SeveralGraphs_TrainAsSeparateBlocks()
    {
        // Two graphs are too few to hold any out, so both train, joined into one batch.
        var first = Graph(5, 1);
        var second = Graph(8, 2);
        var result = await Build(
            new InMemoryGraphDataLoader<double>([first, second]), new GraphTrainingOptions { Shuffle = false });

        // The order of the split is random, but the mean loss over all nodes of one batch does not depend on it.
        var joined = new GraphData<double>
        {
            NodeFeatures = new Tensor<double>([13, FeatureCount]),
            AdjacencyMatrix = new Tensor<double>([13, 13]),
            NodeLabels = new Tensor<double>([13, Classes]),
        };
        int start = 0;
        foreach (var graph in new[] { first, second })
        {
            int nodes = graph.NumNodes;
            for (int i = 0; i < nodes; i++)
            {
                for (int j = 0; j < FeatureCount; j++) joined.NodeFeatures[start + i, j] = graph.NodeFeatures[i, j];
                for (int j = 0; j < Classes; j++) (joined.NodeLabels ?? throw new InvalidOperationException())[start + i, j] = (graph.NodeLabels ?? throw new InvalidOperationException())[i, j];
                for (int j = 0; j < nodes; j++) (joined.AdjacencyMatrix ?? throw new InvalidOperationException())[start + i, start + j] = (graph.AdjacencyMatrix ?? throw new InvalidOperationException())[i, j];
            }

            start += nodes;
        }

        var direct = TrainDirectly(joined, null);
        var unseen = Graph(7, 3);
        var graphOfUnseen = unseen.AdjacencyMatrix ?? throw new InvalidOperationException("no graph");
        var predicted = result.PredictOnGraph(graphOfUnseen, unseen.NodeFeatures);
        Assert.InRange(Difference(direct.Forward(unseen.NodeFeatures, graphOfUnseen), predicted), 0.0, 1e-9);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(6)]
    public async Task SeveralGraphsOfDifferentSizes_AreSplitByGraph(int? nodeBatchSize)
    {
        var graphs = Enumerable.Range(0, 10).Select(i => Graph(4 + i, i)).ToList();
        var result = await Build(
            new InMemoryGraphDataLoader<double>(graphs), new GraphTrainingOptions { NodeBatchSize = nodeBatchSize, Seed = 4 });
        var scores = result.OptimizationResult;
        int[] sizes = [scores.TrainingResult.Y.Shape[0], scores.ValidationResult.Y.Shape[0], scores.TestResult.Y.Shape[0]];
        Assert.Equal(graphs.Sum(graph => graph.NumNodes), sizes.Sum());
        Assert.All(sizes, size => Assert.True(size > 0));

        var unseen = Graph(9, 50);
        var output = result.PredictOnGraph(unseen.AdjacencyMatrix ?? throw new InvalidOperationException("no graph"), unseen.NodeFeatures);
        Assert.Equal([9, Classes], output.Shape.ToArray());
    }

    [Fact]
    public async Task EdgeIndex_GivesTheSameTrainingAsItsAdjacencyMatrix()
    {
        var graph = Masked(12, 1, i => i < 8, _ => false, i => i >= 8);
        var edges = new Tensor<double>([24, 2]);
        for (int i = 0; i < 24; i++)
        {
            edges[i, 0] = i / 2;
            edges[i, 1] = ((i / 2) + 1 + (i % 2)) % 12;
        }

        var byMatrix = await Build(new InMemoryGraphDataLoader<double>(graph));
        graph.AdjacencyMatrix = null;
        graph.EdgeIndex = edges;
        var byEdges = await Build(new InMemoryGraphDataLoader<double>(graph));
        Assert.Equal(0.0, Difference(byMatrix.Predict(graph.NodeFeatures), byEdges.Predict(graph.NodeFeatures)));
    }

    [Fact]
    public async Task PlainLoader_WithAGraphOnTheModel_TrainsOnTheWholeGraph()
    {
        var graph = Graph(20, 1);
        var expected = await Build(new InMemoryGraphDataLoader<double>(graph));
        var network = Create();
        network.SetAdjacencyMatrix(graph.AdjacencyMatrix ?? throw new InvalidOperationException("no graph"));
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(Adam(network))
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(
                graph.NodeFeatures, graph.NodeLabels ?? throw new InvalidOperationException("no labels")))
            .BuildAsync();
        Assert.Equal(0.0, Difference(expected.Predict(graph.NodeFeatures), result.Predict(graph.NodeFeatures)));
    }

    [Fact]
    public async Task SavedResult_PredictsTheSameOnTheTrainingGraphAndOnAnother()
    {
        var graph = Graph(20, 1);
        var other = Graph(9, 2);
        var otherGraph = other.AdjacencyMatrix ?? throw new InvalidOperationException("no graph");
        var result = await Build(new InMemoryGraphDataLoader<double>(graph));
        string path = Path.Combine(Path.GetTempPath(), $"graph-loader-{Guid.NewGuid():N}.bin");
        try
        {
            result.SaveModel(path);
            var loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => Create());
            Assert.Equal(0.0, Difference(result.Predict(graph.NodeFeatures), loaded.Predict(graph.NodeFeatures)));
            Assert.Equal(
                0.0, Difference(result.PredictOnGraph(otherGraph, other.NodeFeatures), loaded.PredictOnGraph(otherGraph, other.NodeFeatures)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task UnsupportedModelsAndSettings_ThrowInsteadOfTrainingOnSomethingElse()
    {
        var loader = new InMemoryGraphDataLoader<double>(Graph(20, 1));
        await Assert.ThrowsAsync<NotSupportedException>(() => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new FeedForwardNeuralNetwork<double>(Architecture()))
            .ConfigureDataLoader(loader)
            .BuildAsync());

        var error = await Assert.ThrowsAsync<NotSupportedException>(() => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Create())
            .ConfigureUncertaintyQuantification()
            .ConfigureDataLoader(loader)
            .BuildAsync());
        Assert.Contains("ConfigureUncertaintyQuantification", error.Message);
    }

    [Fact]
    public void Options_RejectInvalidValues()
    {
        foreach (var options in new[]
                 {
                     new GraphTrainingOptions { NodeBatchSize = 0 },
                     new GraphTrainingOptions { NeighborSampleSizes = [5] },
                     new GraphTrainingOptions { NodeBatchSize = 4, NeighborSampleSizes = [] },
                     new GraphTrainingOptions { NodeBatchSize = 4, NeighborSampleSizes = [5, 0] },
                 })
        {
            Assert.Throws<ArgumentException>(options.Validate);
        }

        new GraphTrainingOptions { NodeBatchSize = 4, NeighborSampleSizes = [5, -1] }.Validate();
    }
}
