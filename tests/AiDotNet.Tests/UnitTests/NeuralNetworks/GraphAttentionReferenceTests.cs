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
/// GraphAttentionNetwork against the authors' TensorFlow model in double precision: scores, gradients, losses and weights over
/// three training steps, and the attention without biases against the paper's formula. Fixture:
/// tools/reference-data/gat_reference.py.
/// </summary>
[Collection("NonParallelIntegration")]
public class GraphAttentionReferenceTests
{
    private const double Tolerance = 1e-10;

    // TensorFlow adds Adam's epsilon before the bias correction and PyTorch, which this library follows, after it.
    private const double AdamTolerance = 1e-5;

    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        const string name = "gat_reference.json";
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

    private static GraphAttentionNetworkOptions Small() => new()
    {
        HiddenSize = 6, NumHeads = 2, DropoutRate = 0.0, FeatureDropoutRate = 0.0, Seed = 5,
    };

    private static GraphAttentionNetwork<double> Create(GraphAttentionNetworkOptions? options = null)
        => new(Architecture(), options: options ?? Small());

    private static double[] Flat(Tensor<double> tensor) => tensor.ToVector().ToArray();

    private static void AssertClose(double[] expected, double[] actual, string what, double tolerance = Tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]:G12}, got {actual[i]:G12}");
    }

    private static GraphAttentionNetwork<double> CreateReference(JsonElement reference)
    {
        var units = Values(reference.GetProperty("units"));
        var heads = Values(reference.GetProperty("heads"));
        var network = Create(new GraphAttentionNetworkOptions
        {
            NumLayers = heads.Length,
            NumHeads = (int)heads[0],
            NumOutputHeads = (int)heads[heads.Length - 1],
            HiddenSize = (int)(units[0] * heads[0]),
            DropoutRate = 0.0,
            FeatureDropoutRate = 0.0,
            // TensorFlow keeps the slope of its leaky ReLU in single precision, also for double inputs.
            LeakyReLUSlope = 0.2f,
            WeightDecay = reference.GetProperty("weightDecay").GetDouble(),
            UseResidual = reference.GetProperty("residual").GetBoolean(),
        });
        network.SetParameters(new Vector<double>(Values(reference.GetProperty("weights"))));
        return network;
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Network_ReproducesTheOfficialScoresLossesAndUpdates(int index)
    {
        var reference = Fixture.Value.GetProperty("cases")[index];
        var network = CreateReference(reference);
        AssertClose(Values(reference.GetProperty("scores")), Flat(network.Forward(Features(), Graph())), "scores");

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
    [InlineData(3)]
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

    [Fact]
    public void WithoutAttentionBiases_TheCoefficientsFollowThePapersFormula()
    {
        var formula = Fixture.Value.GetProperty("formula");
        var options = Small();
        options.NumLayers = 1;
        options.UseAttentionBias = false;
        var network = Create(options);
        network.SetParameters(new Vector<double>(Values(formula.GetProperty("weights"))));
        AssertClose(Values(formula.GetProperty("scores")), Flat(network.Forward(Features(), Graph())), "scores");

        network.SetAdjacencyMatrix(Graph());
        network.Predict(Features());
        var coefficients = Assert.Single(network.GetAttentionWeights());
        Assert.Equal([1, Int("nodes"), Int("nodes")], coefficients.Shape.ToArray());
        AssertClose(Values(formula.GetProperty("coefficients")), Flat(coefficients), "coefficient");
    }

    [Fact]
    public void Defaults_AreThoseOfTheOfficialProgram()
    {
        var options = new GraphAttentionNetworkOptions();
        Assert.Equal((2, 8, 1, 64), (options.NumLayers, options.NumHeads, options.NumOutputHeads, options.HiddenSize));
        Assert.Equal((0.6, 0.6, 0.2), (options.DropoutRate, options.FeatureDropoutRate, options.LeakyReLUSlope));
        Assert.Equal((0.005, 5e-4, 0.0), (options.LearningRate, options.WeightDecay, options.MaxGradNorm));
        Assert.Equal((true, true, false), (options.AddSelfLoops, options.UseAttentionBias, options.UseResidual));
        Assert.Equal(GraphAggregationDirection.Both, options.AggregationDirection);
        Assert.Null(options.LayerAggregationDirections);
    }

    private static Tensor<double> DirectedGraph()
    {
        var graph = Graph();
        graph[1, 0] = 0.0;
        graph[2, 1] = 0.0;
        graph[5, 3] = 1.0;
        return graph;
    }

    [Theory]
    [InlineData("NumLayers")]
    [InlineData("NumHeads")]
    [InlineData("NumOutputHeads")]
    [InlineData("HiddenSize")]
    [InlineData("DropoutRate")]
    [InlineData("FeatureDropoutRate")]
    [InlineData("AddSelfLoops")]
    [InlineData("LeakyReLUSlope")]
    [InlineData("UseAttentionBias")]
    [InlineData("UseResidual")]
    [InlineData("LearningRate")]
    [InlineData("WeightDecay")]
    [InlineData("AggregationDirection")]
    [InlineData("LayerAggregationDirections")]
    [InlineData("MaxGradNorm")]
    [InlineData("Seed")]
    public void EachOption_ChangesTheTrainedNetwork(string option)
    {
        var plain = Small();
        plain.NumLayers = 3;
        var changed = new GraphAttentionNetworkOptions(plain);
        switch (option)
        {
            case "NumLayers": changed.NumLayers = 2; break;
            case "NumHeads": changed.NumHeads = 3; break;
            case "NumOutputHeads": changed.NumOutputHeads = 2; break;
            case "HiddenSize": changed.HiddenSize = 8; break;
            case "DropoutRate": changed.DropoutRate = 0.5; break;
            case "FeatureDropoutRate": changed.FeatureDropoutRate = 0.5; break;
            case "AddSelfLoops": changed.AddSelfLoops = false; break;
            case "LeakyReLUSlope": changed.LeakyReLUSlope = 0.4; break;
            case "UseAttentionBias": changed.UseAttentionBias = false; break;
            case "UseResidual": changed.UseResidual = true; break;
            case "LearningRate": changed.LearningRate = 0.02; break;
            case "WeightDecay": changed.WeightDecay = 0.1; break;
            case "AggregationDirection": changed.AggregationDirection = GraphAggregationDirection.EdgeSources; break;
            case "LayerAggregationDirections":
                changed.LayerAggregationDirections =
                    [GraphAggregationDirection.EdgeSources, GraphAggregationDirection.EdgeTargets, GraphAggregationDirection.Both];
                break;
            case "MaxGradNorm": changed.MaxGradNorm = 0.01; break;
            case "Seed": changed.Seed = 6; break;
        }

        static double[] Train(GraphAttentionNetworkOptions options)
        {
            var network = Create(options);
            network.TrainOnGraph(Features(), DirectedGraph(), Labels(), TrainMask(), epochs: 3);
            return Flat(network.Predict(Features()));
        }

        var first = Train(plain);
        Assert.Equal(first, Train(new GraphAttentionNetworkOptions(plain)));
        Assert.True(first.Zip(Train(changed), (x, y) => Math.Abs(x - y)).Max() > 1e-9, $"{option} has no effect");
    }

    [Fact]
    public void InvalidSettings_AreRejected()
    {
        foreach (var options in new[]
                 {
                     new GraphAttentionNetworkOptions { HiddenSize = 0 },
                     new GraphAttentionNetworkOptions { HiddenSize = 63 },
                     new GraphAttentionNetworkOptions { NumLayers = 0 },
                     new GraphAttentionNetworkOptions { NumHeads = 0 },
                     new GraphAttentionNetworkOptions { NumOutputHeads = 0 },
                     new GraphAttentionNetworkOptions { DropoutRate = 1.0 },
                     new GraphAttentionNetworkOptions { FeatureDropoutRate = -0.1 },
                     new GraphAttentionNetworkOptions { LearningRate = 0.0 },
                     new GraphAttentionNetworkOptions { WeightDecay = -1.0 },
                     new GraphAttentionNetworkOptions { MaxGradNorm = -1.0 },
                     new GraphAttentionNetworkOptions { LeakyReLUSlope = double.NaN },
                     // The first and the last layer have no residual connection.
                     new GraphAttentionNetworkOptions { UseResidual = true },
                     new GraphAttentionNetworkOptions { LayerAggregationDirections = [GraphAggregationDirection.Both] },
                     new GraphAttentionNetworkOptions
                     {
                         AggregationDirection = GraphAggregationDirection.Both,
                         LayerAggregationDirections = [GraphAggregationDirection.Both, GraphAggregationDirection.Both],
                     },
                 })
        {
            Assert.ThrowsAny<ArgumentException>(() => Create(options));
        }
    }

    [Fact]
    public void NoGraph_MeansNoNeighbours()
    {
        var network = Create();
        var alone = Flat(network.Predict(Features()));
        AssertClose(Flat(network.Forward(Features(), new Tensor<double>([Int("nodes"), Int("nodes")]))), alone, "scores without a graph");
        // The next input may have another number of nodes.
        Assert.Equal([1, Int("classes")], network.Predict(new Tensor<double>([1, Int("features")])).Shape.ToArray());

        // Forward leaves the network without a graph; SetAdjacencyMatrix does not.
        var connected = Flat(network.Forward(Features(), Graph()));
        Assert.Equal(alone, Flat(network.Predict(Features())));
        network.SetAdjacencyMatrix(Graph());
        Assert.Equal(connected, Flat(network.Predict(Features())));
        Assert.Throws<ArgumentException>(() => network.Predict(new Tensor<double>([2, Int("features")])));
    }

    [Fact]
    public void ABatchOfGraphs_PredictsLikeEachGraphAlone()
    {
        int nodes = Int("nodes"), features = Int("features");
        var reversed = Enumerable.Reverse(Flat(Features())).ToArray();
        var x = new Tensor<double>([2, nodes, features], new Vector<double>([.. Flat(Features()), .. reversed]));
        var graphs = new Tensor<double>([2, nodes, nodes], new Vector<double>([.. Flat(Graph()), .. Flat(DirectedGraph())]));
        var second = new Tensor<double>([nodes, features], new Vector<double>(reversed));
        var network = Create();
        AssertClose(
            [.. Flat(network.Forward(Features(), Graph())), .. Flat(network.Forward(second, DirectedGraph()))],
            Flat(network.Forward(x, graphs)), "scores");
    }

    [Fact]
    public void AttentionWeights_BelongToTheLastPrediction_AlsoWithLoRA()
    {
        var network = Create();
        Assert.Throws<InvalidOperationException>(() => network.GetAttentionWeights());
        network.SetAdjacencyMatrix(Graph());
        var scores = Flat(network.Predict(Features()));
        var plain = network.GetAttentionWeights();
        int nodes = Int("nodes");
        Assert.Equal([2, nodes, nodes], plain[0].Shape.ToArray());
        Assert.Equal([1, nodes, nodes], plain[1].Shape.ToArray());
        foreach (var layer in plain)
        {
            foreach (var row in Flat(layer).Select((value, i) => (value, i)).GroupBy(entry => entry.i / nodes))
                Assert.Equal(1.0, row.Sum(entry => entry.value), 12);
        }

        Assert.Equal(0.0, plain[0][0, 0, 4]);
        Assert.Equal(scores, Flat(network.Predict(Features())));

        // An untrained adapter changes nothing; a trained one changes the weights and merging keeps them.
        network.EnableLoRAFineTuning(rank: 2);
        network.Predict(Features());
        AssertClose(Flat(plain[0]), Flat(network.GetAttentionWeights()[0]), "weight with an untrained adapter");
        network.TrainOnGraph(Features(), Graph(), Labels(), epochs: 5);
        network.Predict(Features());
        var adapted = network.GetAttentionWeights();
        Assert.NotEqual(Flat(plain[0]), Flat(adapted[0]));
        network.MergeLoRAWeights();
        network.Predict(Features());
        AssertClose(Flat(adapted[0]), Flat(network.GetAttentionWeights()[0]), "weight after merging");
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
        Assert.True(network.CompileForward(Features()), "no compiled plan was produced");
        AssertClose(Flat(Create().Predict(Features())), Flat(network.PredictCompiled(Features())), "no graph");
        var graph = Graph();
        double[] Expected() => Flat(Create().Forward(Features(), graph));
        network.SetAdjacencyMatrix(graph);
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

    [Fact]
    public void AScheduleBesidesYourOwnOptimizer_IsAnError()
    {
        var network = Create();
        Assert.Throws<ArgumentException>(() => new GraphAttentionNetwork<double>(
            Architecture(), Adam(network), learningRateScheduler: new AiDotNet.LearningRateSchedulers.StepLRScheduler(0.01, 1)));
    }

    [Fact]
    public void SaveAndClone_KeepWeightsSettingsAndGraph_AndAreIndependent()
    {
        var options = Small();
        options.NumLayers = 3;
        options.UseResidual = true;
        options.LeakyReLUSlope = 0.3;
        options.UseAttentionBias = false;
        options.NumOutputHeads = 2;
        options.LayerAggregationDirections =
            [GraphAggregationDirection.EdgeSources, GraphAggregationDirection.EdgeTargets, GraphAggregationDirection.Both];
        var network = Create(options);
        network.TrainOnGraph(Features(), DirectedGraph(), Labels(), TrainMask(), epochs: 2);
        var expected = Flat(network.Predict(Features()));

        var clone = Assert.IsType<GraphAttentionNetwork<double>>(network.Clone());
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

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam(GraphAttentionNetwork<double> network) => new(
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
        Assert.True(Flat(Create().Forward(Features(), Graph())).Zip(predicted, (x, y) => Math.Abs(x - y)).Max() > 1e-6, "nothing was trained");

        string path = Path.Combine(Path.GetTempPath(), $"gat-{Guid.NewGuid():N}.bin");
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
