using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// GraphSAGE against the authors' TensorFlow model (forward pass, losses and weights over three training steps) and
/// GraphSAGELayer against torch_geometric.nn.SAGEConv (output and gradients). Fixture:
/// tools/reference-data/graphsage_reference.py.
/// </summary>
public class GraphSAGEReferenceTests
{
    // The official program runs in float32: an independent double-precision replay of the fixture differs from it by up
    // to 6e-7 in the outputs and losses and 1.7e-5 in the weights after three Adam steps.
    private const double OutputTolerance = 5e-6;
    private const double WeightTolerance = 5e-5;

    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        const string name = "graphsage_reference.json";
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

    private static Tensor<double> Features() => new([Int("nodes"), Int("features")], new Vector<double>(Values(Fixture.Value.GetProperty("x"))));

    private static Tensor<double> Labels() => new([Int("nodes"), Int("classes")], new Vector<double>(Values(Fixture.Value.GetProperty("labels"))));

    // Every node aggregates the four nodes at the fixture's offsets.
    private static Tensor<double> Graph()
    {
        int nodes = Int("nodes");
        var graph = new Tensor<double>([nodes, nodes]);
        foreach (var offset in Fixture.Value.GetProperty("offsets").EnumerateArray())
            for (int i = 0; i < nodes; i++)
                graph[i, (i + offset.GetInt32()) % nodes] = 1.0;
        return graph;
    }

    // Another graph over the same nodes: a directed ring.
    private static Tensor<double> Ring(int nodes)
    {
        var graph = new Tensor<double>([nodes, nodes]);
        for (int i = 0; i < nodes; i++) graph[i, (i + 1) % nodes] = 1.0;
        return graph;
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: Int("features"), outputSize: Int("classes"));

    private static GraphSAGEOptions SmallOptions() => new()
    {
        HiddenSize = Int("hidden"), PoolingHiddenSize = Int("pool"), LstmHiddenSize = 4, Seed = 5,
    };

    private static GraphSAGENetwork<double> Create(GraphSAGEOptions? options = null)
        => new(Architecture(), options: options ?? SmallOptions());

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]:G9}, got {actual[i]:G9}");
    }

    private static bool Differs(Tensor<double> a, Tensor<double> b)
    {
        var left = a.ToArray();
        var right = b.ToArray();
        Assert.All(left, x => Assert.False(double.IsNaN(x) || double.IsInfinity(x)));
        Assert.All(right, x => Assert.False(double.IsNaN(x) || double.IsInfinity(x)));
        return !a.Shape.ToArray().SequenceEqual(b.Shape.ToArray()) || left.Zip(right, (x, y) => Math.Abs(x - y)).Any(d => d > 1e-9);
    }

    public static TheoryData<int> NetworkCases() => [.. Enumerable.Range(0, 7)];

    [Theory]
    [MemberData(nameof(NetworkCases))]
    public void Network_ReproducesTheOfficialForwardLossesAndUpdates(int index)
    {
        var reference = Fixture.Value.GetProperty("networks")[index];
        var options = SmallOptions();
        options.AggregatorType = reference.GetProperty("aggregator").GetString() switch
        {
            "mean" => SAGEAggregatorType.Mean,
            "maxpool" => SAGEAggregatorType.MaxPool,
            "meanpool" => SAGEAggregatorType.MeanPool,
            "gcn" => SAGEAggregatorType.Gcn,
            var other => throw new InvalidDataException(other),
        };
        options.ConcatenateNeighbors = reference.GetProperty("concat").GetBoolean();
        options.WeightDecay = reference.GetProperty("weightDecay").GetDouble();
        var network = Create(options);
        network.SetAdjacencyMatrix(Graph());
        network.Predict(Features());
        network.SetParameters(new Vector<double>(Values(reference.GetProperty("weights"))));

        AssertClose(Values(reference.GetProperty("logits")), network.Predict(Features()).ToVector().ToArray(), OutputTolerance, "logits");

        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            network.TrainOnGraph(Features(), Graph(), Labels(), epochs: 1);
            // The official loss also contains the weight decay term, which this library applies in the optimizer.
            if (options.WeightDecay == 0.0)
                Assert.InRange(network.GetLastLoss(), loss - OutputTolerance, loss + OutputTolerance);
        }

        AssertClose(Values(reference.GetProperty("after")), network.GetParameters().ToArray(), WeightTolerance, "weights after three steps");
    }

    public static TheoryData<int> LayerCases() => [.. Enumerable.Range(0, 7)];

    [Theory]
    [MemberData(nameof(LayerCases))]
    public void Layer_ReproducesPyTorchGeometricOutputAndGradients(int index)
    {
        var reference = Fixture.Value.GetProperty("layers")[index];
        bool project = reference.GetProperty("project").GetBoolean();
        var aggregator = reference.GetProperty("aggregator").GetString() switch
        {
            "mean" => project ? SAGEAggregatorType.MeanPool : SAGEAggregatorType.Mean,
            "sum" => SAGEAggregatorType.Sum,
            "max" => SAGEAggregatorType.MaxPool,
            "lstm" => SAGEAggregatorType.Lstm,
            var other => throw new InvalidDataException(other),
        };
        int features = Int("features"), nodes = Int("nodes");
        var layer = new GraphSAGELayer<double>(features, Int("hidden"), aggregator, reference.GetProperty("normalize").GetBoolean(),
            concatenate: false, useBias: true, poolingHiddenSize: project ? features : 0, lstmHiddenSize: features,
            activationFunction: null, initializationStrategy: null);
        layer.SetParameters(new Vector<double>(Values(reference.GetProperty("weights"))));
        var graph = new Tensor<double>([nodes, nodes]);
        foreach (var edge in reference.GetProperty("edges").EnumerateArray())
            graph[edge[1].GetInt32(), edge[0].GetInt32()] = 1.0;
        layer.SetAdjacencyMatrix(graph);

        var parameters = layer.GetTrainableParameters();
        double[] output;
        var gradients = new List<double>();
        using (var tape = new GradientTape<double>())
        {
            var result = layer.Forward(Features());
            output = result.ToVector().ToArray();
            var engine = AiDotNetEngine.Current;
            var upstream = new Tensor<double>(Values(reference.GetProperty("upstream")), result.Shape.ToArray());
            var recorded = tape.ComputeGradients(engine.ReduceSum(engine.TensorMultiply(result, upstream), [0, 1], keepDims: false), parameters);
            foreach (var parameter in parameters)
            {
                Assert.True(recorded.TryGetValue(parameter, out var gradient), "a parameter received no gradient");
                gradients.AddRange((gradient ?? throw new InvalidOperationException()).ToVector().ToArray());
            }
        }

        AssertClose(Values(reference.GetProperty("output")), output, 1e-10, "output");
        AssertClose(Values(reference.GetProperty("gradients")), gradients.ToArray(), 1e-9, "gradients");
    }

    [Fact]
    public void Defaults_AreThoseOfTheOfficialProgram()
    {
        var options = new GraphSAGEOptions();
        Assert.Equal(SAGEAggregatorType.Mean, options.AggregatorType);
        Assert.Equal((2, 128, 512, 128), (options.NumLayers, options.HiddenSize, options.PoolingHiddenSize, options.LstmHiddenSize));
        Assert.True(options.ConcatenateNeighbors && options.Normalize);
        Assert.False(options.UseBias || options.NormalizeLayers);
        Assert.Equal((0.01, 0.0, 0.0, 5.0, 0.0),
            (options.LearningRate, options.WeightDecay, options.DropoutRate, options.GradientClipValue, options.MaxGradNorm));
        Assert.Equal([25, 10], options.NeighborSampleSizes);
        Assert.IsType<CrossEntropyWithLogitsLoss<double>>(Create().DefaultLossFunction);
    }

    public static TheoryData<string, int, int, int> OutputOptions() => new()
    {
        { "Aggregator:Sum", 87, 7, 3 },
        { "Aggregator:Lstm", 414, 7, 3 },
        { "Concatenate", 60, 7, 3 },
        { "HiddenSize", 243, 7, 3 },
        { "NumLayers", 123, 7, 3 },
        { "Normalize", 87, 7, 3 },
        { "NormalizeLayers", 87, 7, 3 },
        { "UseBias", 99, 7, 3 },
        { "Pooling", 225, 7, 3 },
        { "LstmSize", 852, 7, 3 },
    };

    [Theory]
    [MemberData(nameof(OutputOptions))]
    public void StructuralOption_ChangesTheNetwork(string option, int parameterCount, int nodes, int classes)
    {
        GraphSAGEOptions Base()
        {
            var o = SmallOptions();
            if (option == "Pooling") o.AggregatorType = SAGEAggregatorType.MaxPool;
            if (option == "LstmSize") o.AggregatorType = SAGEAggregatorType.Lstm;
            return o;
        }

        var changed = Base();
        switch (option)
        {
            case "Aggregator:Sum": changed.AggregatorType = SAGEAggregatorType.Sum; break;
            case "Aggregator:Lstm": changed.AggregatorType = SAGEAggregatorType.Lstm; break;
            case "Concatenate": changed.ConcatenateNeighbors = false; break;
            case "HiddenSize": changed.HiddenSize = 6; break;
            case "NumLayers": changed.NumLayers = 3; break;
            case "Normalize": changed.Normalize = false; break;
            case "NormalizeLayers": changed.NormalizeLayers = true; break;
            case "UseBias": changed.UseBias = true; break;
            case "Pooling": changed.PoolingHiddenSize = 9; break;
            case "LstmSize": changed.LstmHiddenSize = 7; break;
        }

        using var before = Create(Base());
        using var after = Create(changed);
        foreach (var network in new[] { before, after })
        {
            network.SetAdjacencyMatrix(Graph());
            network.Predict(Features());
        }

        Assert.Equal(parameterCount, after.GetParameters().Length);
        Assert.Equal(new[] { nodes, classes }, after.Predict(Features()).Shape.ToArray());
        if (before.GetParameters().Length == parameterCount)
        {
            after.SetParameters(before.GetParameters());
            Assert.True(Differs(before.Predict(Features()), after.Predict(Features())), $"{option} has no effect");
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Gcn_UsesOneHiddenWidth(bool concatenate)
    {
        var options = SmallOptions();
        options.AggregatorType = SAGEAggregatorType.Gcn;
        options.ConcatenateNeighbors = concatenate;
        using var network = Create(options);
        network.SetAdjacencyMatrix(Graph());
        network.Predict(Features());
        Assert.Equal(36, network.GetParameters().Length);
        Assert.Equal(Int("hidden"), network.Layers[0].GetOutputShape()[^1]);
    }

    public static TheoryData<string> TrainingOptions() => ["LearningRate", "WeightDecay", "GradientClipValue", "MaxGradNorm", "DropoutRate"];

    [Theory]
    [MemberData(nameof(TrainingOptions))]
    public void TrainingOption_ChangesTheUpdate(string option)
    {
        var changed = SmallOptions();
        switch (option)
        {
            case "LearningRate": changed.LearningRate = 0.05; break;
            case "WeightDecay": changed.WeightDecay = 0.1; break;
            case "GradientClipValue": changed.GradientClipValue = 1e-3; break;
            case "MaxGradNorm": changed.MaxGradNorm = 1e-3; break;
            case "DropoutRate": changed.DropoutRate = 0.5; break;
        }

        var plain = Create();
        var other = Create(changed);
        foreach (var network in new[] { plain, other })
        {
            network.SetAdjacencyMatrix(Graph());
            network.Predict(Features());
        }
        other.SetParameters(plain.GetParameters());

        // Dropout is a training option: a prediction does not use it.
        Assert.False(Differs(plain.Predict(Features()), other.Predict(Features())));
        plain.TrainOnGraph(Features(), Graph(), Labels(), epochs: 3);
        other.TrainOnGraph(Features(), Graph(), Labels(), epochs: 3);
        Assert.True(Differs(plain.Predict(Features()), other.Predict(Features())), $"{option} has no effect on training");
    }

    [Theory]
    [InlineData(SAGEAggregatorType.MaxPool)]
    [InlineData(SAGEAggregatorType.Lstm)]
    public void DecayInnerAggregatorWeights_ExtendsWeightDecayToTheInnerLayers(SAGEAggregatorType aggregator)
    {
        GraphSAGENetwork<double> Trained(bool inner, GraphSAGENetwork<double>? start)
        {
            var options = SmallOptions();
            options.AggregatorType = aggregator;
            options.WeightDecay = 0.1;
            options.DecayInnerAggregatorWeights = inner;
            var network = Create(new GraphSAGEOptions(options));
            network.SetAdjacencyMatrix(Graph());
            network.Predict(Features());
            if (start is not null) network.SetParameters(start.GetParameters());
            return network;
        }

        var plain = Trained(false, null);
        var extended = Trained(true, plain);
        Assert.False(Differs(plain.Predict(Features()), extended.Predict(Features())));
        plain.TrainOnGraph(Features(), Graph(), Labels(), epochs: 3);
        extended.TrainOnGraph(Features(), Graph(), Labels(), epochs: 3);
        Assert.True(Differs(plain.Predict(Features()), extended.Predict(Features())));
    }

    [Fact]
    public void Options_RejectInvalidValues()
    {
        foreach (var invalid in new Action<GraphSAGEOptions>[]
                 {
                     o => o.HiddenSize = 0, o => o.NumLayers = 0, o => o.LearningRate = 0, o => o.WeightDecay = -1, o => o.DropoutRate = 1,
                     o => o.GradientClipValue = -1, o => o.NeighborSampleSizes = [], o => o.NeighborSampleSizes = [3, 0],
                     o => o.AggregatorType = (SAGEAggregatorType)99,
                 })
        {
            var options = SmallOptions();
            invalid(options);
            Assert.Throws<ArgumentException>(() => Create(options));
        }
    }

    [Fact]
    public void Predict_RejectsAGraphOfAnotherSize()
    {
        var network = Create();
        network.SetAdjacencyMatrix(Ring(4));
        Assert.Throws<ArgumentException>(() => network.Predict(Features()));
        Assert.Throws<ArgumentException>(() => network.SetAdjacencyMatrix(new Tensor<double>([3, 4])));
    }

    [Fact]
    public void Copies_DistinguishAnExplicitAllOnesGraphFromTheAutomaticGraph()
    {
        using var source = Create();
        var adjacency = new Tensor<double>([Int("nodes"), Int("nodes")]);
        adjacency.Fill(1.0);
        source.SetAdjacencyMatrix(adjacency);
        source.Predict(Features());
        using var clone = Assert.IsType<GraphSAGENetwork<double>>(source.Clone());
        using var loaded = Create();
        loaded.Deserialize(source.Serialize());
        var smaller = new Tensor<double>([3, Int("features")]);
        Assert.Throws<ArgumentException>(() => clone.Predict(smaller));
        Assert.Throws<ArgumentException>(() => loaded.Predict(smaller));

        using var automatic = Create();
        automatic.Predict(Features());
        loaded.Deserialize(automatic.Serialize());
        Assert.Equal(3, loaded.Predict(smaller).Shape[0]);
    }

    [Fact]
    public void Predict_WithoutAGraph_FollowsTheSizeOfEachInput()
    {
        var network = Create();
        Assert.Equal(Int("nodes"), network.Predict(Features()).Shape[0]);
        Assert.Equal(3, network.Predict(new Tensor<double>([3, Int("features")])).Shape[0]);
    }

    [Fact]
    public void ForwardEvaluateAndEmbeddings_LeaveTheConfiguredGraphAlone()
    {
        var network = Create();
        network.SetAdjacencyMatrix(Graph());
        var expected = network.Predict(Features());
        var mask = Enumerable.Repeat(true, Int("nodes")).ToArray();

        Assert.True(Differs(expected, network.Forward(Features(), Ring(Int("nodes")))));
        network.Evaluate(Features(), Ring(Int("nodes")), Labels(), mask);
        var embeddings = network.GetNodeEmbeddings(Features(), Ring(Int("nodes")));

        Assert.Equal([Int("nodes"), 2 * Int("hidden")], embeddings.Shape.ToArray());
        Assert.False(Differs(expected, network.Predict(Features())));
    }

    [Fact]
    public void TrainOnGraph_UsesTheMaskOfEachCall()
    {
        // The second call trains on other rows; a step compiled for the first call must not replay the first mask.
        int nodes = Int("nodes");
        bool[] First() => Enumerable.Range(0, nodes).Select(i => i < 3).ToArray();
        bool[] Second() => Enumerable.Range(0, nodes).Select(i => i >= nodes - 3).ToArray();
        var both = Create();
        both.SetAdjacencyMatrix(Graph());
        both.Predict(Features());
        var wrong = Create();
        wrong.SetAdjacencyMatrix(Graph());
        wrong.Predict(Features());
        wrong.SetParameters(both.GetParameters());

        both.TrainOnGraph(Features(), Graph(), Labels(), First(), epochs: 3);
        wrong.TrainOnGraph(Features(), Graph(), Labels(), First(), epochs: 3);
        var expectedLoss = MaskedLoss(both, Second());
        both.TrainOnGraph(Features(), Graph(), Labels(), Second(), epochs: 1);
        wrong.TrainOnGraph(Features(), Graph(), Labels(), First(), epochs: 1);

        Assert.InRange(both.GetLastLoss(), expectedLoss - 1e-9, expectedLoss + 1e-9);
        Assert.True(Differs(both.Predict(Features()), wrong.Predict(Features())));
        Assert.Throws<ArgumentException>(() => both.TrainOnGraph(Features(), Graph(), Labels(), new bool[nodes]));
    }

    private static double MaskedLoss(GraphSAGENetwork<double> network, bool[] mask)
    {
        var logits = network.Predict(Features());
        var labels = Labels();
        double total = 0;
        int count = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (!mask[i]) continue;
            var row = Enumerable.Range(0, Int("classes")).Select(c => logits[i, c]).ToArray();
            double log = Math.Log(row.Sum(Math.Exp));
            for (int c = 0; c < row.Length; c++) total -= labels[i, c] * (row[c] - log);
            count++;
        }
        return total / count;
    }

    [Fact]
    public void Sampler_KeepsTheLimitPerNodeAndHop()
    {
        const int nodes = 30;
        var complete = new Tensor<double>([nodes, nodes]);
        complete.Fill(2.0);
        var (sampled, graph) = new GraphNeighborSampler<double>(complete).Sample([4, 9], [3, 2], new Random(1));

        Assert.Equal([4, 9], sampled.Take(2));
        Assert.Equal(sampled.Length, sampled.Distinct().Count());
        int firstHop = 0;
        for (int row = 0; row < sampled.Length; row++)
        {
            int degree = Enumerable.Range(0, sampled.Length).Count(column => graph[row, column] == 2.0);
            if (row < 2) Assert.Equal(3, degree);
            else if (degree > 0) { Assert.Equal(2, degree); firstHop++; }
        }
        Assert.InRange(firstHop, 1, 6);
    }

    [Fact]
    public void TrainMiniBatch_IsTheFullGraphStep_WhenEveryNeighbourIsSampled()
    {
        // One batch with every node and no sampling limit covers the whole graph.
        var sampled = Create();
        sampled.SetAdjacencyMatrix(Graph());
        sampled.Predict(Features());
        var full = Create();
        full.SetAdjacencyMatrix(Graph());
        full.Predict(Features());
        full.SetParameters(sampled.GetParameters());

        sampled.TrainMiniBatch(Features(), Graph(), Labels(), [.. Enumerable.Range(0, Int("nodes"))], epochs: 2);
        full.TrainOnGraph(Features(), Graph(), Labels(), epochs: 2);

        AssertClose(full.GetParameters().ToArray(), sampled.GetParameters().ToArray(), 1e-9, "weights");
        Assert.False(Differs(sampled.Predict(Features()), sampled.Forward(Features(), Graph())), "the whole graph must stay installed");
    }

    [Fact]
    public void TrainMiniBatch_UsesTheConfiguredSampleSizesAndSeed()
    {
        double[] Trained(int[] sizes, int seed)
        {
            var options = SmallOptions();
            options.NeighborSampleSizes = sizes;
            options.Seed = seed;
            var network = Create(options);
            network.SetAdjacencyMatrix(Graph());
            network.Predict(Features());
            network.SetParameters(new Vector<double>(Values(Fixture.Value.GetProperty("networks")[0].GetProperty("weights"))));
            network.TrainMiniBatch(Features(), Graph(), Labels(), [0, 1, 2, 3], batchSize: 2, epochs: 2);
            return network.GetParameters().ToArray();
        }

        Assert.Equal(Trained([1, 1], 3), Trained([1, 1], 3));
        Assert.NotEqual(Trained([1, 1], 3), Trained([4, 4], 3));
        Assert.NotEqual(Trained([1, 1], 3), Trained([1, 1], 4));
    }

    public static TheoryData<SAGEAggregatorType> Aggregators() => [.. (SAGEAggregatorType[])Enum.GetValues(typeof(SAGEAggregatorType))];

    [Theory]
    [MemberData(nameof(Aggregators))]
    public void CloneAndSerialize_KeepTheGraphAndThePredictions(SAGEAggregatorType aggregator)
    {
        var options = SmallOptions();
        options.AggregatorType = aggregator;
        options.UseBias = true;
        options.DropoutRate = 0.2;
        var network = Create(options);
        network.TrainOnGraph(Features(), Graph(), Labels(), epochs: 2);
        var expected = network.Predict(Features());
        Assert.False(Differs(expected, network.Predict(Features())), "repeated predictions must agree");

        var clone = Assert.IsType<GraphSAGENetwork<double>>(network.Clone());
        Assert.False(Differs(expected, clone.Predict(Features())), "clone");
        var loaded = Create(options);
        loaded.Deserialize(network.Serialize());
        Assert.False(Differs(expected, loaded.Predict(Features())), "loaded");

        clone.TrainOnGraph(Features(), Graph(), Labels(), epochs: 1);
        Assert.False(Differs(expected, network.Predict(Features())), "training the clone must not change the original");
    }

    [Fact]
    public async Task Facade_TrainsPredictsSavesAndLoads()
    {
        // Every sample holds the features of all nodes, [samples, nodes, features]: the builder splits and batches along
        // the first axis, which must not cut the graph apart.
        const int samples = 10;
        int nodes = Int("nodes");
        var x = Repeated(Features(), samples, scalePerSample: 0.1);
        var y = Repeated(Labels(), samples, scalePerSample: 0.0);
        var network = Create();
        network.SetAdjacencyMatrix(Graph());

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();
        var expected = result.Predict(x);
        Assert.Equal([samples, nodes, Int("classes")], expected.Shape.ToArray());

        string path = Path.Combine(Path.GetTempPath(), $"graphsage-{Guid.NewGuid():N}.bin");
        try
        {
            result.SaveModel(path);
            var loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(
                path, _ => new GraphSAGENetwork<double>(Architecture(), options: SmallOptions()));
            Assert.False(Differs(expected, loaded.Predict(x)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    // Copies of a matrix as samples, each a little larger than the one before.
    private static Tensor<double> Repeated(Tensor<double> matrix, int samples, double scalePerSample)
    {
        var values = matrix.ToArray();
        var all = Enumerable.Range(0, samples).SelectMany(sample => values.Select(v => v * (1.0 + sample * scalePerSample)));
        return new([samples, .. matrix.Shape.ToArray()], new Vector<double>(all.ToArray()));
    }

    [Fact]
    public void WeightDecay_IsAddedBeforeTheGradientIsClipped()
    {
        // The penalty is far below the loss gradient and far above the clip. Clipped together, the loss decides the
        // direction of nearly every step; added afterwards, the penalty would.
        double[] Step(double decay)
        {
            var options = SmallOptions();
            options.WeightDecay = decay;
            options.GradientClipValue = 1e-6;
            var network = Create(options);
            network.SetAdjacencyMatrix(Graph());
            network.Predict(Features());
            network.SetParameters(new Vector<double>(Values(Fixture.Value.GetProperty("networks")[0].GetProperty("weights"))));
            var before = network.GetParameters().ToArray();
            network.TrainOnGraph(Features(), Graph(), Labels(), epochs: 1);
            return [.. network.GetParameters().ToArray().Zip(before, (after, start) => after - start)];
        }

        var plain = Step(0);
        var decayed = Step(1e-4);
        int same = plain.Zip(decayed, (a, b) => Math.Sign(a) == Math.Sign(b)).Count(equal => equal);
        Assert.True(same > 0.95 * plain.Length, $"{same} of {plain.Length} steps kept their direction");
    }

    [Fact]
    public void AMaskOfEveryNode_TrainsLikeNoMask()
    {
        int nodes = Int("nodes");
        var masked = Create();
        var plain = Create();
        foreach (var network in new[] { masked, plain })
        {
            network.SetAdjacencyMatrix(Graph());
            network.Predict(Features());
        }
        plain.SetParameters(masked.GetParameters());

        bool[] some = [.. Enumerable.Range(0, nodes).Select(i => i < 3)];
        foreach (bool everyNode in new[] { true, false, true })
        {
            masked.TrainOnGraph(Features(), Graph(), Labels(), everyNode ? [.. Enumerable.Repeat(true, nodes)] : some, epochs: 2);
            if (everyNode) plain.TrainOnGraph(Features(), Graph(), Labels(), epochs: 2);
            else plain.TrainOnGraph(Features(), Graph(), Labels(), some, epochs: 2);
            AssertClose(plain.GetParameters().ToArray(), masked.GetParameters().ToArray(), 1e-12, "weights");
        }
    }

    [Fact]
    public void MaxPooling_OfAGraphInSeveralParts_IsTheMaximumOverTheNeighbours()
    {
        // 2 x 128 nodes with 512 features are compared 32 nodes at a time. Node 5 has no neighbour.
        const int graphs = 2, nodes = 128, features = 512;
        var random = new Random(4);
        double[] Draw(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextDouble() - 0.5)];
        var layer = new GraphSAGELayer<double>(features, 1, SAGEAggregatorType.MaxPool, normalize: false,
            concatenate: false, useBias: false, poolingHiddenSize: 0, lstmHiddenSize: 0,
            activationFunction: null, initializationStrategy: null);
        var weights = Draw(features);
        layer.SetParameters(new Vector<double>([.. new double[features], .. weights]));
        var graph = new Tensor<double>([nodes, nodes]);
        for (int i = 0; i < nodes; i++)
            for (int j = 0; j < nodes; j++)
                if (i != 5 && random.NextDouble() < 0.1) graph[i, j] = 0.5;
        layer.SetAdjacencyMatrix(graph);
        var values = Draw(graphs * nodes * features);

        var expected = new double[graphs * nodes];
        var expectedGradient = new double[values.Length];
        for (int g = 0; g < graphs; g++)
            for (int i = 0; i < nodes; i++)
                for (int f = 0; f < features; f++)
                {
                    int winner = -1;
                    for (int j = 0; j < nodes; j++)
                    {
                        int at = (((g * nodes) + j) * features) + f;
                        if (graph[i, j] > 0 && (winner < 0 || values[at] > values[winner])) winner = at;
                    }
                    if (winner < 0) continue;
                    expected[(g * nodes) + i] += values[winner] * weights[f];
                    expectedGradient[winner] += weights[f] * ((g * nodes) + i + 1);
                }

        var engine = AiDotNetEngine.Current;
        var input = new Tensor<double>(values, [graphs, nodes, features]);
        using var tape = new GradientTape<double>();
        var output = layer.Forward(input);
        var upstream = new Tensor<double>([.. Enumerable.Range(1, graphs * nodes).Select(i => (double)i)], [graphs, nodes, 1]);
        var gradient = tape.ComputeGradients(
            engine.ReduceSum(engine.TensorMultiply(output, upstream), [0, 1, 2], keepDims: false), [input])[input];
        AssertClose(expected, output.ToArray(), 1e-10, "maximum");
        AssertClose(expectedGradient, gradient.ToArray(), 1e-10, "gradient");
    }
}
