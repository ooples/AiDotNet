using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Graphs.Extensions;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// GraphIsomorphismNetwork against the authors' PyTorch model in double precision: scores, gradients, losses and weights
/// over three training steps on graphs of different sizes. Fixture: tools/reference-data/gin_reference.py.
/// </summary>
[Collection("NonParallelIntegration")]
public class GraphIsomorphismReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        const string name = "gin_reference.json";
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static int Int(string name) => Fixture.Value.GetProperty(name).GetInt32();

    private static double[] Values(JsonElement element) => element.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: Int("features"), outputSize: Int("classes"));

    private static List<Tensor<double>> Features() => Fixture.Value.GetProperty("graphs").EnumerateArray()
        .Select(graph => new Tensor<double>([graph.GetProperty("nodes").GetInt32(), Int("features")], new Vector<double>(Values(graph.GetProperty("x")))))
        .ToList();

    private static List<Tensor<double>> Graphs() => Fixture.Value.GetProperty("graphs").EnumerateArray().Select(graph =>
    {
        int nodes = graph.GetProperty("nodes").GetInt32();
        var adjacency = new Tensor<double>([nodes, nodes]);
        foreach (var edge in graph.GetProperty("edges").EnumerateArray()) adjacency[edge[0].GetInt32(), edge[1].GetInt32()] = 1.0;
        return adjacency;
    }).ToList();

    private static Tensor<double> Labels()
    {
        var classes = Fixture.Value.GetProperty("graphs").EnumerateArray().Select(graph => graph.GetProperty("label").GetInt32()).ToArray();
        var labels = new Tensor<double>([classes.Length, Int("classes")]);
        for (int i = 0; i < classes.Length; i++) labels[i, classes[i]] = 1.0;
        return labels;
    }

    private static GraphIsomorphismNetworkOptions Small() => new()
    {
        NumLayers = 3, HiddenSize = 5, FinalDropoutRate = 0.0, Seed = 5,
    };

    private static GraphIsomorphismNetwork<double> Create(GraphIsomorphismNetworkOptions? options = null)
        => new(Architecture(), options: options ?? Small());

    private static double[] Flat(Tensor<double> tensor) => tensor.ToVector().ToArray();

    private static double Difference(Tensor<double> a, Tensor<double> b)
    {
        Assert.Equal(a.Shape.ToArray(), b.Shape.ToArray());
        return Flat(a).Zip(Flat(b), (x, y) => Math.Abs(x - y)).Max();
    }

    private static void AssertClose(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= Tolerance, $"{what}[{i}]: expected {expected[i]:G12}, got {actual[i]:G12}");
    }

    // Each graph on its own: outside training the graphs of a batch do not affect each other.
    private static double[] Scores(GraphIsomorphismNetwork<double> network)
        => Features().Zip(Graphs(), (features, graph) => Flat(network.Forward(features, graph))).SelectMany(row => row).ToArray();

    // The trained tensors. GetParameters also holds the running statistics of batch normalization.
    private static IEnumerable<Tensor<double>> WeightTensors(GraphIsomorphismNetwork<double> network)
        => network.Layers.SelectMany(WeightTensors);

    private static IEnumerable<Tensor<double>> WeightTensors(ILayer<double> layer)
        => AiDotNet.Regularization.SelectedWeightsL2Regularization<double>.WeightsOf(layer)
            .Concat(((LayerBase<double>)layer).GetSubLayers().SelectMany(WeightTensors));

    private static StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> PlainSteps(
        GraphIsomorphismNetwork<double> network, double learningRate)
        => new(network, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = learningRate, EnableGradientClipping = false,
        });

    private static double[] Weights(GraphIsomorphismNetwork<double> network)
        => WeightTensors(network).SelectMany(tensor => tensor.ToVector().ToArray()).ToArray();

    private static GraphIsomorphismNetwork<double> CreateReference(JsonElement reference)
    {
        static GraphPooling Pooling(string? name) => name switch
        {
            "sum" => GraphPooling.Sum,
            "average" => GraphPooling.Mean,
            "max" => GraphPooling.Max,
            var other => throw new InvalidDataException(other),
        };
        var network = Create(new GraphIsomorphismNetworkOptions
        {
            NumLayers = reference.GetProperty("layers").GetInt32(),
            HiddenSize = Int("hidden"),
            NumMlpLayers = reference.GetProperty("maps").GetInt32(),
            LearnEpsilon = reference.GetProperty("learnEpsilon").GetBoolean(),
            GraphPooling = Pooling(reference.GetProperty("graphPooling").GetString()),
            NeighborPooling = Pooling(reference.GetProperty("neighborPooling").GetString()),
            LearningRateDecaySteps = reference.GetProperty("decay").GetInt32(),
            FinalDropoutRate = 0.0,
        });
        var weights = Values(reference.GetProperty("weights"));
        int used = 0;
        foreach (var tensor in WeightTensors(network))
        {
            weights.AsSpan(used, tensor.Length).CopyTo(tensor.AsWritableSpan());
            used += tensor.Length;
        }

        Assert.Equal(weights.Length, used);
        return network;
    }

    public static TheoryData<int> Cases() => [.. Enumerable.Range(0, 9)];

    [Theory]
    [MemberData(nameof(Cases))]
    public void Network_ReproducesTheOfficialScoresLossesAndUpdates(int index)
    {
        var reference = Fixture.Value.GetProperty("cases")[index];
        var network = CreateReference(reference);
        AssertClose(Values(reference.GetProperty("scores")), Scores(network), "scores");

        var losses = new List<double>();
        for (int step = 0; step < 3; step++)
        {
            network.TrainOnGraphs(Features(), Graphs(), Labels(), epochs: 1);
            losses.Add(network.GetLastLoss());
        }

        AssertClose(Values(reference.GetProperty("losses")), losses.ToArray(), "loss");
        AssertClose(Values(reference.GetProperty("after")), Weights(network), "weight after three steps");
        AssertClose(Values(reference.GetProperty("scoresAfter")), Scores(network), "scores after three steps");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Network_ReproducesTheOfficialGradients(int index)
    {
        var reference = Fixture.Value.GetProperty("cases")[index];
        var network = CreateReference(reference);
        // One plain gradient step with rate 1 moves every weight by its gradient.
        network.SetBaseTrainOptimizer(PlainSteps(network, 1.0));
        var before = Weights(network);
        network.TrainOnGraphs(Features(), Graphs(), Labels(), epochs: 1);
        AssertClose(
            Values(reference.GetProperty("gradients")), before.Zip(Weights(network), (x, y) => x - y).ToArray(), "gradient");
    }

    [Fact]
    public void Defaults_AreThoseOfTheOfficialProgram()
    {
        var options = new GraphIsomorphismNetworkOptions();
        Assert.Equal((5, 64, 2), (options.NumLayers, options.HiddenSize, options.NumMlpLayers));
        Assert.Null(options.MlpHiddenDim);
        Assert.False(options.LearnEpsilon);
        Assert.True(options.UseBatchNormalization);
        Assert.Equal(0.5, options.FinalDropoutRate);
        Assert.Equal(GraphPooling.Sum, options.GraphPooling);
        Assert.Equal(GraphPooling.Sum, options.NeighborPooling);
        Assert.Equal((0.01, 50, 0.5, 32), (options.LearningRate, options.LearningRateDecaySteps, options.LearningRateDecayFactor, options.BatchSize));
        Assert.Equal(64, new GraphIsomorphismNetwork<double>(Architecture()).MlpHiddenDim);
    }

    [Theory]
    [InlineData("NumLayers")]
    [InlineData("HiddenSize")]
    [InlineData("MlpHiddenDim")]
    [InlineData("NumMlpLayers")]
    [InlineData("LearnEpsilon")]
    [InlineData("InitialEpsilon")]
    [InlineData("FinalDropoutRate")]
    [InlineData("GraphPooling")]
    [InlineData("NeighborPooling")]
    [InlineData("UseBatchNormalization")]
    [InlineData("LearningRate")]
    [InlineData("LearningRateDecaySteps")]
    [InlineData("LearningRateDecayFactor")]
    [InlineData("BatchSize")]
    [InlineData("MaxGradNorm")]
    [InlineData("Seed")]
    public void EachOption_ChangesTheTrainedNetwork(string option)
    {
        var plain = Small();
        // A decay after every epoch, so that the factor has something to act on.
        plain.LearningRateDecaySteps = 1;
        var changed = new GraphIsomorphismNetworkOptions(plain);
        switch (option)
        {
            case "NumLayers": changed.NumLayers = 4; break;
            case "HiddenSize": changed.HiddenSize = 6; break;
            case "MlpHiddenDim": changed.MlpHiddenDim = 7; break;
            case "NumMlpLayers": changed.NumMlpLayers = 3; break;
            case "LearnEpsilon": changed.LearnEpsilon = true; break;
            case "InitialEpsilon": changed.InitialEpsilon = 0.5; break;
            case "FinalDropoutRate": changed.FinalDropoutRate = 0.5; break;
            case "GraphPooling": changed.GraphPooling = GraphPooling.Max; break;
            case "NeighborPooling": changed.NeighborPooling = GraphPooling.Mean; break;
            case "UseBatchNormalization": changed.UseBatchNormalization = false; break;
            case "LearningRate": changed.LearningRate = 0.02; break;
            case "LearningRateDecaySteps": changed.LearningRateDecaySteps = 2; break;
            case "LearningRateDecayFactor": changed.LearningRateDecayFactor = 0.9; break;
            case "BatchSize": changed.BatchSize = 2; break;
            case "MaxGradNorm": changed.MaxGradNorm = 0.01; break;
            case "Seed": changed.Seed = 6; break;
        }

        double[] Train(GraphIsomorphismNetworkOptions options)
        {
            var network = Create(options);
            network.TrainOnGraphs(Features(), Graphs(), Labels(), epochs: 3);
            return Scores(network);
        }

        var first = Train(plain);
        Assert.Equal(first, Train(new GraphIsomorphismNetworkOptions(plain)));
        Assert.True(first.Zip(Train(changed), (x, y) => Math.Abs(x - y)).Max() > 1e-9, $"{option} has no effect");
    }

    [Fact]
    public void Options_RejectInvalidValues()
    {
        foreach (var options in new[]
                 {
                     new GraphIsomorphismNetworkOptions { GraphPooling = GraphPooling.Attention },
                     new GraphIsomorphismNetworkOptions { NeighborPooling = GraphPooling.Attention },
                     new GraphIsomorphismNetworkOptions { MlpHiddenDim = 0 },
                     new GraphIsomorphismNetworkOptions { NumMlpLayers = 0 },
                     new GraphIsomorphismNetworkOptions { FinalDropoutRate = 1.0 },
                     new GraphIsomorphismNetworkOptions { BatchSize = 0 },
                 })
        {
            Assert.Throws<ArgumentException>(options.Validate);
        }
    }

    // Three graphs of five nodes, as one input of [graphs, nodes, features].
    private static (Tensor<double> Features, Tensor<double> Graphs) EqualGraphs()
    {
        var random = new Random(3);
        var features = new Tensor<double>([3, 5, Int("features")]);
        var graphs = new Tensor<double>([3, 5, 5]);
        for (int graph = 0; graph < 3; graph++)
        {
            for (int node = 0; node < 5; node++)
            {
                for (int j = 0; j < Int("features"); j++) features[graph, node, j] = random.NextDouble() - 0.5;
                int other = (node + 1 + graph) % 5;
                if (other == node) continue;
                graphs[graph, node, other] = 1.0;
                graphs[graph, other, node] = 1.0;
            }
        }

        return (features, graphs);
    }

    private static Tensor<double> Part(Tensor<double> tensor, int index)
    {
        int[] shape = [tensor.Shape[1], tensor.Shape[2]];
        return new Tensor<double>(shape, new Vector<double>(Flat(tensor).Skip(index * shape[0] * shape[1]).Take(shape[0] * shape[1]).ToArray()));
    }

    [Theory]
    [InlineData(GraphPooling.Sum)]
    [InlineData(GraphPooling.Mean)]
    [InlineData(GraphPooling.Max)]
    [InlineData(null)]
    public void EqualGraphs_PredictLikeEachGraphAlone(GraphPooling? pooling)
    {
        var options = Small();
        options.GraphPooling = pooling;
        var network = Create(options);
        var (features, graphs) = EqualGraphs();
        network.SetAdjacencyMatrix(graphs);
        var together = network.Predict(features);
        int[] expectedShape = pooling is null ? [3, 5, Int("classes")] : [3, Int("classes")];
        Assert.Equal(expectedShape, together.Shape.ToArray());
        AssertClose(
            Enumerable.Range(0, 3).SelectMany(i => Flat(network.Forward(Part(features, i), Part(graphs, i)))).ToArray(), Flat(together), "scores");
        Assert.Equal(0.0, Difference(together, network.Predict(features)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CompiledPrediction_FollowsAChangedGraph(bool batched)
    {
        var previous = TensorCodecOptions.Current;
        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
        try
        {
            var network = Create();
            var (features, graphs) = EqualGraphs();
            var graph = Part(graphs, 0);
            var input = batched ? features : Part(features, 0);
            double[] Expected()
            {
                var fresh = Create();
                fresh.SetParameters(network.GetParameters());
                return batched
                    ? Enumerable.Range(0, 3).SelectMany(i => Flat(fresh.Forward(Part(features, i), graph))).ToArray()
                    : Flat(fresh.Forward(input, graph));
            }

            network.SetAdjacencyMatrix(graph);
            Assert.True(network.CompileForward(input), "no compiled plan was produced");
            var first = Flat(network.PredictCompiled(input));
            AssertClose(Expected(), first, "first graph");

            graph[0, 3] = graph[0, 3] == 0.0 ? 1.0 : 0.0;
            var edited = Flat(network.PredictCompiled(input));
            AssertClose(Expected(), edited, "graph changed in place");
            Assert.NotEqual(first, edited);

            graph = Part(graphs, 1);
            network.SetAdjacencyMatrix(graph);
            AssertClose(Expected(), Flat(network.PredictCompiled(input)), "other graph");
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previous);
        }
    }

    [Fact]
    public void CompiledTraining_UsesTheGraphOfEachStep()
    {
        var (features, graphs) = EqualGraphs();
        var labels = new Tensor<double>([1, Int("classes")]);
        labels[0, 1] = 1.0;
        double[] Train(bool compiled)
        {
            var previous = TensorCodecOptions.Current;
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
            try
            {
                var network = Create();
                // Biases in front of batch normalization have a gradient of zero up to rounding. Adam would enlarge the rounding.
                network.SetBaseTrainOptimizer(PlainSteps(network, 0.05));
                for (int step = 0; step < 6; step++)
                    network.TrainOnGraph(Part(features, step % 3), Part(graphs, step % 3), labels, epochs: 1);
                return network.GetParameters().ToArray();
            }
            finally
            {
                TensorCodecOptions.SetCurrent(previous);
            }
        }

        AssertClose(Train(false), Train(true), "weight");
    }

    [Fact]
    public void Clone_KeepsWeightsStatisticsAndGraph_AndIsIndependent()
    {
        var network = Create();
        network.TrainOnGraphs(Features(), Graphs(), Labels(), epochs: 2);
        network.SetAdjacencyMatrix(Graphs()[0]);
        var before = network.Predict(Features()[0]);
        var clone = Assert.IsType<GraphIsomorphismNetwork<double>>(network.Clone());
        Assert.Equal(0.0, Difference(before, clone.Predict(Features()[0])));
        clone.TrainOnGraphs(Features(), Graphs(), Labels(), epochs: 1);
        Assert.Equal(0.0, Difference(before, network.Predict(Features()[0])));
    }

    [Fact]
    public void NodeLevelNetwork_TrainsOnTheMaskedNodesOnly()
    {
        var options = Small();
        options.GraphPooling = null;
        var features = Features()[1];
        var graph = Graphs()[1];
        int nodes = features.Shape[0];
        bool[] mask = Enumerable.Range(0, nodes).Select(node => node < 4).ToArray();
        double[] Train(int lastNodesClass)
        {
            var labels = new Tensor<double>([nodes, Int("classes")]);
            for (int node = 0; node < nodes; node++) labels[node, node < 4 ? node % 2 : lastNodesClass] = 1.0;
            var network = Create(options);
            network.TrainOnGraph(features, graph, labels, mask, epochs: 3);
            Assert.InRange(network.Evaluate(features, graph, labels, mask), 0.0, 1.0);
            return network.GetParameters().ToArray();
        }

        Assert.Equal(Train(0), Train(1));
        Assert.Equal([nodes, Int("classes")], Create(options).Forward(features, graph).Shape.ToArray());
    }

    [Fact]
    public void GraphRepresentation_JoinsTheInputAndEveryHiddenLayer()
    {
        var features = Features()[0];
        var representation = Create().GetGraphRepresentation(features, Graphs()[0]);
        Assert.Equal([1, Int("features") + (2 * 5)], representation.Shape.ToArray());
        for (int j = 0; j < Int("features"); j++)
        {
            double sum = Enumerable.Range(0, features.Shape[0]).Sum(node => features[node, j]);
            Assert.Equal(sum, representation[0, j], 10);
        }
    }

    [Fact]
    public void EvaluateGraphs_CountsCorrectGraphs()
    {
        var network = Create();
        var scores = Scores(network);
        int classes = Int("classes");
        var best = new Tensor<double>([3, classes]);
        for (int graph = 0; graph < 3; graph++)
            best[graph, scores[graph * classes] >= scores[(graph * classes) + 1] ? 0 : 1] = 1.0;
        Assert.Equal(1.0, network.EvaluateGraphs(Features(), Graphs(), best));
        Assert.Throws<InvalidOperationException>(() => network.Evaluate(Features()[0], Graphs()[0], best, new bool[4]));
    }

    private static List<GraphData<double>> Molecules(bool nodeLabels = false)
    {
        var random = new Random(9);
        var graphs = new List<GraphData<double>>();
        for (int index = 0; index < 10; index++)
        {
            int nodes = 4 + (index % 3);
            var features = new Tensor<double>([nodes, Int("features")]);
            var adjacency = new Tensor<double>([nodes, nodes]);
            for (int node = 0; node < nodes; node++)
            {
                for (int j = 0; j < Int("features"); j++) features[node, j] = random.NextDouble() - 0.5;
                adjacency[node, (node + 1) % nodes] = 1.0;
                adjacency[(node + 1) % nodes, node] = 1.0;
            }

            int[] labelShape = nodeLabels ? [nodes, Int("classes")] : [Int("classes")];
            var label = new Tensor<double>(labelShape);
            if (nodeLabels)
                for (int node = 0; node < nodes; node++) label[node, node % 2] = 1.0;
            else
                label[index % 2] = 1.0;
            graphs.Add(new GraphData<double>
            {
                NodeFeatures = features, AdjacencyMatrix = adjacency,
                GraphLabel = nodeLabels ? null : label, NodeLabels = nodeLabels ? label : null,
            });
        }

        return graphs;
    }

    private static Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
        GraphIsomorphismNetwork<double> network, List<GraphData<double>> graphs, GraphTrainingOptions? options = null)
        => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.02, MaxIterations = 3, BatchSize = 4 }))
            .ConfigureDataLoader(new InMemoryGraphDataLoader<double>(graphs), options)
            .BuildAsync();

    [Fact]
    public async Task Builder_TrainsOnGraphLabels_AndTheSavedResultPredictsTheSame()
    {
        var graphs = Molecules();
        var untrained = Create();
        var result = await Build(Create(), graphs, new GraphTrainingOptions { Seed = 2 });
        // One row per graph: 6 train, 2 validate and 2 test.
        Assert.Equal([6, Int("classes")], result.OptimizationResult.TrainingResult.Y.Shape.ToArray());
        Assert.Equal([2, Int("classes")], result.OptimizationResult.ValidationResult.Predictions.Shape.ToArray());
        Assert.Equal([2, Int("classes")], result.OptimizationResult.TestResult.Y.Shape.ToArray());

        var graph = graphs[1].AdjacencyMatrix ?? throw new InvalidOperationException("no graph");
        var predicted = result.PredictOnGraph(graph, graphs[1].NodeFeatures);
        Assert.Equal([1, Int("classes")], predicted.Shape.ToArray());
        Assert.True(Difference(untrained.Forward(graphs[1].NodeFeatures, graph), predicted) > 1e-6, "nothing was trained");

        string path = Path.Combine(Path.GetTempPath(), $"gin-{Guid.NewGuid():N}.bin");
        try
        {
            result.SaveModel(path);
            var loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => Create());
            Assert.Equal(0.0, Difference(predicted, loaded.PredictOnGraph(graph, graphs[1].NodeFeatures)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task Builder_TrainsNodesOfSeveralGraphs_WhenNothingIsPooled()
    {
        var options = Small();
        options.GraphPooling = null;
        var graphs = Molecules(nodeLabels: true);
        var result = await Build(Create(options), graphs, new GraphTrainingOptions { NodeBatchSize = 5, Seed = 2 });
        var graph = graphs[0].AdjacencyMatrix ?? throw new InvalidOperationException("no graph");
        Assert.Equal([4, Int("classes")], result.PredictOnGraph(graph, graphs[0].NodeFeatures).Shape.ToArray());
    }

    [Fact]
    public async Task Builder_RejectsWhatAWholeGraphModelCannotUse()
    {
        var graphs = Molecules();
        await Assert.ThrowsAsync<InvalidOperationException>(() => Build(Create(), [graphs[0]]));
        await Assert.ThrowsAsync<InvalidOperationException>(() => Build(Create(), Molecules(nodeLabels: true)));
        await Assert.ThrowsAsync<NotSupportedException>(() => Build(Create(), graphs, new GraphTrainingOptions { NodeBatchSize = 4 }));
    }
}
