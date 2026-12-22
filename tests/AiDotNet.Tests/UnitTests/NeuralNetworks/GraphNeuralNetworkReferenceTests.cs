using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Graphs.Extensions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// GraphNeuralNetwork against the authors' TensorFlow model in double precision: scores, gradients, losses and weights over
/// three training steps, and the scaled graphs against three official programs. Fixture:
/// tools/reference-data/gcn_reference.py.
/// </summary>
[Collection("NonParallelIntegration")]
public class GraphNeuralNetworkReferenceTests
{
    private const double Tolerance = 1e-10;

    // TensorFlow adds Adam's epsilon before the bias correction and PyTorch, which this library follows, after it.
    private const double AdamTolerance = 1e-5;

    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        const string name = "gcn_reference.json";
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

    private static Tensor<double> Matrix(string name, int columns) => Matrix(Fixture.Value, name, columns);

    private static Tensor<double> Matrix(JsonElement parent, string name, int columns)
        => new([Int("nodes"), columns], new Vector<double>(Values(parent.GetProperty(name))));

    private static Tensor<double> Features() => Matrix("x", Int("features"));

    private static Tensor<double> Graph() => Matrix("graph", Int("nodes"));

    private static Tensor<double> Labels() => Matrix("labels", Int("classes"));

    private static bool[] TrainMask() => Fixture.Value.GetProperty("mask").EnumerateArray().Select(v => v.GetInt32() == 1).ToArray();

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: Int("features"), outputSize: Int("classes"));

    private static GraphNeuralNetworkOptions Small() => new() { HiddenSize = 5, DropoutRate = 0.0, Seed = 5 };

    private static GraphNeuralNetwork<double> Create(GraphNeuralNetworkOptions? options = null)
        => new(Architecture(), options: options ?? Small());

    private static double[] Flat(Tensor<double> tensor) => tensor.ToVector().ToArray();

    private static void AssertClose(double[] expected, double[] actual, string what, double tolerance = Tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]:G12}, got {actual[i]:G12}");
    }

    private static GraphNeuralNetwork<double> CreateReference(JsonElement reference)
    {
        var network = Create(new GraphNeuralNetworkOptions
        {
            HiddenSize = Int("hidden"),
            DropoutRate = 0.0,
            L2Regularization = reference.GetProperty("weightDecay").GetDouble(),
            UseBias = reference.GetProperty("bias").GetBoolean(),
        });
        network.SetParameters(new Vector<double>(Values(reference.GetProperty("weights"))));
        return network;
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void Network_ReproducesTheOfficialScoresLossesAndUpdates(int index)
    {
        var reference = Fixture.Value.GetProperty("cases")[index];
        var network = CreateReference(reference);
        AssertClose(Values(reference.GetProperty("scores")), Flat(network.PredictGraph(Features(), Graph())), "scores");

        var losses = new List<double>();
        for (int step = 0; step < 3; step++)
        {
            network.TrainOnGraph(Features(), Graph(), Labels(), TrainMask(), epochs: 1);
            losses.Add(network.GetLastLoss());
        }

        var expected = Values(reference.GetProperty("losses"));
        AssertClose(expected.Take(1).ToArray(), losses.Take(1).ToArray(), "first loss");
        AssertClose(expected, losses.ToArray(), "loss", AdamTolerance);
        AssertClose(Values(reference.GetProperty("after")), network.GetParameters().ToArray(), "weight after three steps", AdamTolerance);
        AssertClose(Values(reference.GetProperty("scoresAfter")), Flat(network.Predict(Features())), "scores after three steps", AdamTolerance);
    }

    [Theory]
    [InlineData(1)]
    public void Network_ReproducesTheOfficialGradients(int index)
    {
        var reference = Fixture.Value.GetProperty("cases")[index];
        var network = CreateReference(reference);
        // One plain gradient step with rate 1 moves every weight by its gradient.
        network.SetBaseTrainOptimizer(new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(
            network, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1.0, EnableGradientClipping = false,
            }));
        var before = network.GetParameters().ToArray();
        network.TrainOnGraph(Features(), Graph(), Labels(), TrainMask(), epochs: 1);
        AssertClose(
            Values(reference.GetProperty("gradients")), before.Zip(network.GetParameters().ToArray(), (x, y) => x - y).ToArray(), "gradient");
    }

    [Theory]
    [InlineData("symmetric", true, GraphNormalization.Symmetric, 0.0, false)]
    [InlineData("symmetricWithoutLoops", false, GraphNormalization.Symmetric, 0.0, false)]
    [InlineData("rowEnhanced", true, GraphNormalization.Row, 0.5, false)]
    [InlineData("symmetricDirected", true, GraphNormalization.Symmetric, 0.0, true)]
    public void ScaledGraph_EqualsTheOfficialPrograms(
        string name, bool addSelfLoops, GraphNormalization normalization, double diagonalEnhancement, bool directed)
    {
        int nodes = Int("nodes");
        var graphs = Fixture.Value.GetProperty("graphs");
        var layer = new GraphConvolutionalLayer<double>(
            nodes, nodes, null, false, false, addSelfLoops, normalization, diagonalEnhancement, GraphAggregationDirection.EdgeTargets, null);
        var identity = new Tensor<double>([nodes, nodes]);
        for (int i = 0; i < nodes; i++) identity[i, i] = 1.0;
        layer.SetParameters(identity.ToVector());
        layer.SetAdjacencyMatrix(directed ? Matrix(graphs, "directed", nodes) : Graph());
        // With identity features and weights the output is the scaled graph.
        AssertClose(Values(graphs.GetProperty(name)), Flat(layer.Forward(identity)), name, 1e-14);
    }

    [Fact]
    public void Defaults_AreThoseOfTheOfficialProgram()
    {
        var options = new GraphNeuralNetworkOptions();
        Assert.Equal((1433, 7, 16, 2), (options.NodeFeatureSize, options.NumClasses, options.HiddenSize, options.NumLayers));
        Assert.Equal((0.5, 0.01, 5e-4, 0.0), (options.DropoutRate, options.LearningRate, options.L2Regularization, options.MaxGradNorm));
        Assert.Equal((false, true, 0.0), (options.UseBias, options.AddSelfLoops, options.DiagonalEnhancement));
        Assert.Equal(GraphNormalization.Symmetric, options.AdjacencyNormalization);
        Assert.Equal((ActivationFunction.ReLU, ActivationFunction.Identity), (options.HiddenActivation, options.OutputActivation));
        Assert.Equal(GraphAggregationDirection.Both, options.AggregationDirection);
        Assert.Null(options.LayerAggregationDirections);
    }

    private static Tensor<double> DirectedGraph() => Matrix(Fixture.Value.GetProperty("graphs"), "directed", Int("nodes"));

    [Theory]
    [InlineData("HiddenSize")]
    [InlineData("NumLayers")]
    [InlineData("DropoutRate")]
    [InlineData("LearningRate")]
    [InlineData("L2Regularization")]
    [InlineData("UseBias")]
    [InlineData("AddSelfLoops")]
    [InlineData("AdjacencyNormalization")]
    [InlineData("DiagonalEnhancement")]
    [InlineData("HiddenActivation")]
    [InlineData("OutputActivation")]
    [InlineData("AggregationDirection")]
    [InlineData("LayerAggregationDirections")]
    [InlineData("MaxGradNorm")]
    [InlineData("Seed")]
    public void EachOption_ChangesTheTrainedNetwork(string option)
    {
        var plain = Small();
        var changed = new GraphNeuralNetworkOptions(plain);
        switch (option)
        {
            case "HiddenSize": changed.HiddenSize = 6; break;
            case "NumLayers": changed.NumLayers = 3; break;
            case "DropoutRate": changed.DropoutRate = 0.5; break;
            case "LearningRate": changed.LearningRate = 0.02; break;
            case "L2Regularization": changed.L2Regularization = 0.1; break;
            case "UseBias": changed.UseBias = true; break;
            case "AddSelfLoops": changed.AddSelfLoops = false; break;
            case "AdjacencyNormalization": changed.AdjacencyNormalization = GraphNormalization.None; break;
            case "DiagonalEnhancement": changed.DiagonalEnhancement = 1.0; break;
            case "HiddenActivation": changed.HiddenActivation = ActivationFunction.Tanh; break;
            case "OutputActivation": changed.OutputActivation = ActivationFunction.Softmax; break;
            case "AggregationDirection": changed.AggregationDirection = GraphAggregationDirection.EdgeSources; break;
            case "LayerAggregationDirections":
                changed.LayerAggregationDirections = [GraphAggregationDirection.EdgeSources, GraphAggregationDirection.EdgeTargets];
                break;
            case "MaxGradNorm": changed.MaxGradNorm = 0.01; break;
            case "Seed": changed.Seed = 6; break;
        }

        static double[] Train(GraphNeuralNetworkOptions options)
        {
            var network = Create(options);
            network.TrainOnGraph(Features(), DirectedGraph(), Labels(), TrainMask(), epochs: 3);
            return Flat(network.Predict(Features()));
        }

        var first = Train(plain);
        Assert.Equal(first, Train(new GraphNeuralNetworkOptions(plain)));
        Assert.True(first.Zip(Train(changed), (x, y) => Math.Abs(x - y)).Max() > 1e-9, $"{option} has no effect");
    }

    [Fact]
    public void NodeFeatureSizeAndNumClasses_SizeTheNetwork()
    {
        using var network = new GraphNeuralNetwork<double>(new GraphNeuralNetworkOptions { NodeFeatureSize = 3, NumClasses = 2 });
        Assert.Equal((3 * 16) + (16 * 2), network.ParameterCount);
    }

    [Fact]
    public void InvalidSettings_AreRejected()
    {
        foreach (var options in new[]
                 {
                     new GraphNeuralNetworkOptions { HiddenSize = 0 },
                     new GraphNeuralNetworkOptions { NumLayers = 0 },
                     new GraphNeuralNetworkOptions { DropoutRate = 1.0 },
                     new GraphNeuralNetworkOptions { LearningRate = 0.0 },
                     new GraphNeuralNetworkOptions { L2Regularization = -1.0 },
                     new GraphNeuralNetworkOptions { MaxGradNorm = -1.0 },
                     new GraphNeuralNetworkOptions { DiagonalEnhancement = double.NaN },
                     new GraphNeuralNetworkOptions { AdjacencyNormalization = (GraphNormalization)9 },
                     new GraphNeuralNetworkOptions { LayerAggregationDirections = [GraphAggregationDirection.Both] },
                     new GraphNeuralNetworkOptions
                     {
                         AggregationDirection = GraphAggregationDirection.Both,
                         LayerAggregationDirections = [GraphAggregationDirection.Both, GraphAggregationDirection.Both],
                     },
                 })
        {
            Assert.Throws<ArgumentException>(() => Create(options));
        }

        Assert.Throws<ArgumentException>(() => new GraphNeuralNetwork<double>(Architecture(), normalization: new HalfWeights()));
        Assert.Throws<ArgumentException>(() => new GraphNeuralNetwork<double>(
            Architecture(), options: new GraphNeuralNetworkOptions { HiddenActivation = ActivationFunction.Tanh }, hiddenActivation: new Cube()));
        Assert.Throws<InvalidOperationException>(() => Create().SetCustomActivations(new Cube(), null));
        Assert.Throws<ArgumentException>(() => Create().CustomNormalization = new HalfWeights());
    }

    [Fact]
    public void NegativeDegree_IsAClearErrorForSymmetricScaling()
    {
        var graph = new Tensor<double>([Int("nodes"), Int("nodes")]);
        graph[0, 1] = -3.0;
        Assert.Throws<ArgumentException>(() => Create().PredictGraph(Features(), graph));
    }

    [Fact]
    public void NoGraph_MeansNoNeighbours_AndSetEdgesEqualsTheMatrix()
    {
        var network = Create();
        var alone = Flat(network.Predict(Features()));
        AssertClose(Flat(network.PredictGraph(Features(), new Tensor<double>([Int("nodes"), Int("nodes")]))), alone, "scores without a graph");
        // The next input may have another number of nodes.
        Assert.Equal([1, Int("classes")], network.Predict(new Tensor<double>([1, Int("features")])).Shape.ToArray());

        var graph = Graph();
        var edges = (from i in Enumerable.Range(0, Int("nodes")) from j in Enumerable.Range(0, Int("nodes")) where graph[i, j] != 0.0 select (i, j))
            .ToArray();
        // The first edge twice.
        edges = [edges[0], .. edges];
        network.SetEdges(
            new Tensor<int>(edges.Select(e => e.i).ToArray(), [edges.Length]), new Tensor<int>(edges.Select(e => e.j).ToArray(), [edges.Length]),
            Int("nodes"));
        var connected = Flat(network.Predict(Features()));
        Assert.Equal(Flat(network.PredictGraph(Features(), graph)), connected);
        Assert.NotEqual(alone, connected);
        Assert.Throws<ArgumentException>(() => network.SetEdges(new Tensor<int>([9], [1]), new Tensor<int>([0], [1]), Int("nodes")));

        network.SetAdjacencyMatrix(null);
        Assert.Equal(alone, Flat(network.Predict(Features())));
    }

    [Fact]
    public void ABatchOfGraphs_PredictsLikeEachGraphAlone()
    {
        int nodes = Int("nodes"), features = Int("features");
        var x = new Tensor<double>([2, nodes, features], new Vector<double>([.. Flat(Features()), .. Enumerable.Reverse(Flat(Features()))]));
        var graphs = new Tensor<double>([2, nodes, nodes], new Vector<double>([.. Flat(Graph()), .. Flat(DirectedGraph())]));
        var second = new Tensor<double>([nodes, features], new Vector<double>(Enumerable.Reverse(Flat(Features())).ToArray()));
        var network = Create();
        AssertClose(
            [.. Flat(network.PredictGraph(Features(), Graph())), .. Flat(network.PredictGraph(second, DirectedGraph()))],
            Flat(network.PredictGraph(x, graphs)), "scores");
    }

    private static T WithCompilation<T>(bool enabled, Func<T> run)
    {
        var previous = TensorCodecOptions.Current;
        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = enabled });
        try
        {
            return run();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previous);
        }
    }

    [Fact]
    public void CompiledPrediction_FollowsAChangedGraph() => WithCompilation(true, () =>
    {
        var network = Create();
        var graph = Graph();
        double[] Expected() => Flat(Create().PredictGraph(Features(), graph));
        network.SetAdjacencyMatrix(graph);
        Assert.True(network.CompileForward(Features()), "no compiled plan was produced");
        AssertClose(Expected(), Flat(network.PredictCompiled(Features())), "first graph");
        graph[0, 5] = 1.0;
        AssertClose(Expected(), Flat(network.PredictCompiled(Features())), "graph changed in place");
        graph = DirectedGraph();
        network.SetAdjacencyMatrix(graph);
        AssertClose(Expected(), Flat(network.PredictCompiled(Features())), "other graph");
        return true;
    });

    [Fact]
    public void CompiledTraining_UsesTheGraphOfEachStep()
    {
        static double[] Train(bool compiled) => WithCompilation(compiled, () =>
        {
            var options = Small();
            options.LayerAggregationDirections = [GraphAggregationDirection.EdgeSources, GraphAggregationDirection.Both];
            var network = Create(options);
            for (int step = 0; step < 6; step++)
                network.TrainOnGraph(Features(), step % 2 == 0 ? Graph() : DirectedGraph(), Labels(), TrainMask(), epochs: 1);
            return network.GetParameters().ToArray();
        });

        AssertClose(Train(false), Train(true), "weight");
    }

    /// <summary>x^3, written with plain numbers, which no gradient tape records.</summary>
    private sealed class Cube : ActivationFunctionBase<double>
    {
        protected override bool SupportsScalarOperations() => true;

        public override double Activate(double input) => input * input * input;

        public override double Derivative(double input) => 3.0 * input * input;
    }

    /// <summary>The same as the built-in function, but not from the library.</summary>
    private sealed class OwnRelu : ActivationFunctionBase<double>
    {
        protected override bool SupportsScalarOperations() => true;

        public override double Activate(double input) => Math.Max(0.0, input);

        public override double Derivative(double input) => input > 0.0 ? 1.0 : 0.0;
    }

    private sealed class HalfWeights : IGraphNormalization<double>
    {
        public int Calls { get; private set; }

        public Tensor<double> Normalize(Tensor<double> adjacency)
        {
            Calls++;
            return new Tensor<double>(adjacency.Shape.ToArray(), new Vector<double>(Flat(adjacency).Select(weight => weight / 2.0).ToArray()));
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnActivationOfTheUser_TrainsLikeTheSameBuiltInOne(bool compiled)
    {
        // A function of the user is a layer of its own, so the later layers would start with other random weights.
        var start = Create().GetParameters();
        double[] Train(IActivationFunction<double>? hidden) => WithCompilation(compiled, () =>
        {
            var network = new GraphNeuralNetwork<double>(Architecture(), options: Small(), hiddenActivation: hidden);
            network.SetParameters(start);
            network.TrainOnGraph(Features(), Graph(), Labels(), TrainMask(), epochs: 5);
            return network.GetParameters().ToArray();
        });

        var expected = Train(null);
        AssertClose(expected, Train(new OwnRelu()), "weight with a function of the user");
        AssertClose(expected, Train(new ReLUActivation<double>()), "weight with a function of the library");
        Assert.NotEqual(expected, Train(new Cube()));
    }

    [Fact]
    public void OutputActivationOfTheUser_FollowsTheLastLayer()
    {
        var scores = Flat(Create().PredictGraph(Features(), Graph()));
        var network = new GraphNeuralNetwork<double>(Architecture(), options: Small(), outputActivation: new Cube());
        AssertClose(scores.Select(v => v * v * v).ToArray(), Flat(network.PredictGraph(Features(), Graph())), "output");
    }

    private static GraphNeuralNetworkOptions WithCustomNormalization()
    {
        var options = Small();
        options.AdjacencyNormalization = GraphNormalization.Custom;
        return options;
    }

    [Fact]
    public void NormalizationOfTheUser_SeesTheSelfLoops_AndRunsOncePerGraph()
    {
        var half = new HalfWeights();
        var network = new GraphNeuralNetwork<double>(Architecture(), options: WithCustomNormalization(), normalization: half);
        network.SetAdjacencyMatrix(Graph());
        var actual = Flat(network.Predict(Features()));
        network.Predict(Features());
        // One for each of the two layers, and none for the repeated prediction.
        Assert.Equal(2, half.Calls);

        var plain = Small();
        plain.AdjacencyNormalization = GraphNormalization.None;
        plain.AddSelfLoops = false;
        var scaled = Graph();
        for (int i = 0; i < Int("nodes"); i++)
            for (int j = 0; j < Int("nodes"); j++)
                scaled[i, j] = (scaled[i, j] + (i == j ? 1.0 : 0.0)) / 2.0;
        AssertClose(Flat(Create(plain).PredictGraph(Features(), scaled)), actual, "scores");

        var missing = new GraphNeuralNetwork<double>(Architecture(), options: WithCustomNormalization());
        Assert.Throws<InvalidOperationException>(() => missing.Predict(Features()));
        missing.CustomNormalization = half;
        Assert.Equal(Flat(network.PredictGraph(Features(), Graph())), Flat(missing.PredictGraph(Features(), Graph())));
    }

    [Fact]
    public void ObjectsOfTheUser_AreSharedByAClone_AndNamedWhenALoadedNetworkMissesThem()
    {
        GraphNeuralNetwork<double> Custom() => new(
            Architecture(), options: WithCustomNormalization(), hiddenActivation: new Cube(), outputActivation: new OwnRelu(),
            normalization: new HalfWeights());
        var network = Custom();
        network.TrainOnGraph(Features(), Graph(), Labels(), TrainMask(), epochs: 2);
        var expected = Flat(network.Predict(Features()));
        Assert.Equal(expected, Flat(Assert.IsType<GraphNeuralNetwork<double>>(network.Clone()).Predict(Features())));

        using var loaded = Create();
        loaded.Deserialize(network.Serialize());
        var error = Assert.Throws<InvalidOperationException>(() => loaded.Predict(Features()));
        Assert.Contains(nameof(Cube), error.Message);
        Assert.Contains(nameof(Cube), Assert.Throws<InvalidOperationException>(() => loaded.Train(Features(), Labels())).Message);
        loaded.SetCustomActivations(new Cube(), null);
        Assert.Contains(nameof(OwnRelu), Assert.Throws<InvalidOperationException>(() => loaded.Predict(Features())).Message);
        loaded.SetCustomActivations(null, new OwnRelu());
        Assert.Contains(nameof(HalfWeights), Assert.Throws<InvalidOperationException>(() => loaded.Predict(Features())).Message);
        loaded.CustomNormalization = new HalfWeights();
        Assert.Equal(expected, Flat(loaded.Predict(Features())));

        // A network built with the same classes needs nothing else.
        using var prepared = Custom();
        prepared.Deserialize(network.Serialize());
        Assert.Equal(expected, Flat(prepared.Predict(Features())));
    }

    [Fact]
    public void SaveAndClone_KeepWeightsSettingsAndGraph_AndAreIndependent()
    {
        var options = Small();
        options.AdjacencyNormalization = GraphNormalization.Row;
        options.DiagonalEnhancement = 0.5;
        options.LayerAggregationDirections = [GraphAggregationDirection.EdgeSources, GraphAggregationDirection.EdgeTargets];
        options.OutputActivation = ActivationFunction.Softmax;
        var network = Create(options);
        network.TrainOnGraph(Features(), DirectedGraph(), Labels(), TrainMask(), epochs: 2);
        var expected = Flat(network.Predict(Features()));

        var clone = Assert.IsType<GraphNeuralNetwork<double>>(network.Clone());
        Assert.Equal(expected, Flat(clone.Predict(Features())));
        using var loaded = Create();
        loaded.Deserialize(network.Serialize());
        Assert.Equal(expected, Flat(loaded.Predict(Features())));

        clone.TrainOnGraph(Features(), Graph(), Labels(), epochs: 1);
        Assert.Equal(expected, Flat(network.Predict(Features())));
    }

    private static GraphData<double> Data(int trained) => new()
    {
        NodeFeatures = Features(),
        AdjacencyMatrix = Graph(),
        NodeLabels = Labels(),
        TrainMask = Mask(node => node < trained),
        ValMask = Mask(node => node == trained),
        TestMask = Mask(node => node > trained),
    };

    private static Tensor<double> Mask(Func<int, bool> selected)
        => new([Int("nodes")], new Vector<double>(Enumerable.Range(0, Int("nodes")).Select(node => selected(node) ? 1.0 : 0.0).ToArray()));

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam(GraphNeuralNetwork<double> network) => new(
        network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.02, MaxIterations = 3 });

    [Theory]
    [InlineData(null)]
    [InlineData(2)]
    public async Task Builder_TrainsSavesAndLoads(int? nodeBatchSize)
    {
        var network = Create();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(Adam(network))
            .ConfigureDataLoader(new InMemoryGraphDataLoader<double>(Data(3)), new GraphTrainingOptions { NodeBatchSize = nodeBatchSize, Seed = 2 })
            .BuildAsync();
        var predicted = Flat(result.PredictOnGraph(Graph(), Features()));
        Assert.True(Flat(Create().PredictGraph(Features(), Graph())).Zip(predicted, (x, y) => Math.Abs(x - y)).Max() > 1e-6, "nothing was trained");

        string path = Path.Combine(Path.GetTempPath(), $"gcn-{Guid.NewGuid():N}.bin");
        try
        {
            result.SaveModel(path);
            var loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => Create());
            Assert.Equal(predicted, Flat(loaded.PredictOnGraph(Graph(), Features())));
            Assert.Equal(Flat(result.Predict(Features())), Flat(loaded.Predict(Features())));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
