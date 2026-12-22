using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Training on parts of a graph against the programs of the GraphSAINT, Cluster-GCN and GraphSAGE authors. Fixture:
/// tools/reference-data/graph_sampling_reference.py.
/// </summary>
public class GraphSamplingReferenceTests
{
    // GraphSAINT keeps its weights, and GraphSAGE everything, in single precision.
    private const double SingleTolerance = 2e-6;
    private const double AdamTolerance = 5e-5;

    private static readonly Lazy<JsonElement> Sampling = new(() => Load("graph_sampling_reference.json"));
    private static readonly Lazy<JsonElement> Sage = new(() => Load("graphsage_reference.json"));

    private static JsonElement Load(string name)
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static int Int(JsonElement parent, string name) => parent.GetProperty(name).GetInt32();

    private static double[] Values(JsonElement parent, string name)
        => parent.GetProperty(name).EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static int[] Integers(JsonElement array) => array.EnumerateArray().Select(value => value.GetInt32()).ToArray();

    private static Tensor<double> Matrix(JsonElement parent, string name, int columns)
    {
        var values = Values(parent, name);
        return new Tensor<double>([values.Length / columns, columns], new Vector<double>(values));
    }

    private static double[] Flat(Tensor<double> tensor) => tensor.ToVector().ToArray();

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]:G12}, got {actual[i]:G12}");
    }

    private static JsonElement Data => Sampling.Value;

    private static GraphNeuralNetwork<double> Convolution(bool addSelfLoops, double enhancement)
        => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: Int(Data, "features"),
                outputSize: Int(Data, "classes")),
            options: new GraphNeuralNetworkOptions
            {
                HiddenSize = Int(Data, "hidden"), DropoutRate = 0.0, L2Regularization = 0.0, AddSelfLoops = addSelfLoops,
                AdjacencyNormalization = GraphNormalization.Row, DiagonalEnhancement = enhancement, Seed = 5,
            });

    // The graph that a step hands to the network's first graph layer.
    private static double[] GraphOf(GraphNeuralNetwork<double> network, GraphStep<double> step)
    {
        var data = new List<Tensor<double>>();
        _ = new GraphStepGraphs<double>(network.Layers, step.Graph, step, data);
        return Flat(data[0]);
    }

    private static GraphTrainingSet<double> TrainingSet(GraphNeuralNetwork<double> network, GraphTrainingOptions options)
    {
        int nodes = Int(Data, "nodes");
        var training = new HashSet<int>(Integers(Data.GetProperty("graphsaint").GetProperty("training")));
        Tensor<double> Mask(Func<int, bool> selected)
            => new([nodes], new Vector<double>(Enumerable.Range(0, nodes).Select(node => selected(node) ? 1.0 : 0.0).ToArray()));
        var graph = new GraphData<double>
        {
            NodeFeatures = Matrix(Data, "x", Int(Data, "features")), AdjacencyMatrix = Matrix(Data, "graph", nodes),
            NodeLabels = Matrix(Data, "labels", Int(Data, "classes")), TrainMask = Mask(training.Contains),
            ValMask = Mask(_ => false), TestMask = Mask(node => !training.Contains(node)),
        };
        return new GraphTrainingSet<double>(
            [graph], options, modelSeed: 1, hideHeldOutNodes: options.HideHeldOutNodes == true, wholeGraphs: false, graphLabels: null,
            layers: network.Layers);
    }

    [Theory]
    [InlineData(0, false)]
    [InlineData(1, false)]
    [InlineData(2, true)]
    public void Clusters_GiveTheBatchesOfTheClusterGcnProgram(int index, bool addSelfLoops)
    {
        var reference = Data.GetProperty("clusterGcn");
        var batches = reference.GetProperty("batches")[index];
        double enhancement = batches.GetProperty("enhancement").GetDouble();
        var network = Convolution(addSelfLoops, Math.Max(0.0, enhancement));
        var set = TrainingSet(network, new GraphTrainingOptions
        {
            Sampler = GraphSamplerType.Clusters, ClusterAssignments = Integers(reference.GetProperty("clusters")),
            ClustersPerBatch = Int(batches, "clustersPerBatch"), Shuffle = false,
        });

        var expected = batches.GetProperty("steps").EnumerateArray().ToList();
        var steps = set.Batches(epoch: 0, graphBatchSize: 1, neighborsPerHop: []).ToList();
        Assert.Equal(expected.Count, steps.Count);
        Assert.Equal(expected.Count, set.StepsPerEpoch(1));
        for (int i = 0; i < steps.Count; i++)
        {
            AssertClose(Values(expected[i], "features"), Flat(steps[i].Features), 0.0, "features");
            AssertClose(Values(expected[i], "labels"), Flat(steps[i].Labels), 0.0, "labels");
            Assert.Equal(Integers(expected[i].GetProperty("labelled")), steps[i].LabelledRows);
            AssertClose(Values(expected[i], "graph"), GraphOf(network, steps[i]), 1e-14, "graph");
        }
    }

    [Fact]
    public void RandomSubgraphs_GiveTheWeightsGraphsLossesAndUpdatesOfTheGraphSaintProgram()
    {
        var reference = Data.GetProperty("graphsaint");
        int nodes = Int(Data, "nodes");
        var training = Integers(reference.GetProperty("training"));
        var visible = Matrix(Data, "graph", nodes);
        for (int i = 0; i < nodes; i++)
            for (int j = 0; j < nodes; j++)
                if (!training.Contains(i) || !training.Contains(j)) visible[i, j] = 0.0;
        var edges = new GraphEdges<double>(visible);
        var subgraphs = reference.GetProperty("subgraphs").EnumerateArray().Select(Integers).ToArray();

        var (nodeWeights, corrections) = GraphSubgraphSampler<double>.Corrections(edges, subgraphs, training.Length);
        AssertClose(
            Values(reference, "nodeWeights").Where((_, node) => training.Contains(node)).ToArray(),
            nodeWeights.Where((_, node) => training.Contains(node)).ToArray(), SingleTolerance, "node weight");
        var edgeWeights = Values(reference, "edgeWeights");
        var targets = edges.Targets();
        for (int edge = 0; edge < corrections.Length; edge++)
        {
            double expected = edgeWeights[(targets[edge] * nodes) + edges.Neighbors[edge]];
            Assert.InRange(corrections[edge], expected - (SingleTolerance * expected), expected + (SingleTolerance * expected));
        }

        var network = Convolution(addSelfLoops: false, enhancement: 0.0);
        network.SetParameters(new Vector<double>(Values(reference, "weights")));
        network.SetBaseTrainOptimizer(new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(
            network, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = Data.GetProperty("rate").GetDouble(), EnableGradientClipping = false,
            }));
        var features = Matrix(Data, "x", Int(Data, "features"));
        var labels = Matrix(Data, "labels", Int(Data, "classes"));
        foreach (var expected in reference.GetProperty("steps").EnumerateArray())
        {
            var drawn = Integers(expected.GetProperty("nodes"));
            var step = new GraphStep<double>(
                BatchRows(features, drawn), edges.Part(drawn), BatchRows(labels, drawn), [.. Enumerable.Range(0, drawn.Length)], [drawn.Length])
            {
                IsDirected = true,
                RowWeights = GraphStepSource<double>.Column(drawn.Select(node => nodeWeights[node])),
                Source = GraphStepSource<double>.Create(visible, edges, drawn, corrections, edges.WeightSums()),
            };
            AssertClose(Values(expected, "graph"), GraphOf(network, step), SingleTolerance, "graph");
            ((IGraphTrainable<double>)network).TrainOnGraphStep(step);
            double loss = expected.GetProperty("loss").GetDouble();
            Assert.InRange(network.GetLastLoss(), loss - (10 * SingleTolerance), loss + (10 * SingleTolerance));
            AssertClose(Values(expected, "after"), network.GetParameters().ToArray(), 10 * SingleTolerance, "weight");
        }
    }

    [Theory]
    [InlineData(SAGEAggregatorType.Mean)]
    [InlineData(SAGEAggregatorType.Gcn)]
    public void AMeanOverACorrectedSample_DividesByTheConnectionsOfTheWholeGraph(SAGEAggregatorType aggregator)
    {
        int nodes = Int(Data, "nodes"), features = Int(Data, "features");
        var graph = Matrix(Data, "graph", nodes);
        int[] sample = [0, 1, 4, 5];
        var x = BatchRows(Matrix(Data, "x", features), sample);
        var layer = new GraphSAGELayer<double>(
            features, 2, aggregator, normalize: false, concatenate: false, useBias: false, poolingHiddenSize: 0, lstmHiddenSize: features,
            aggregationDirection: GraphAggregationDirection.EdgeTargets, activationFunction: null, initializationStrategy: null);
        bool withSelf = aggregator == SAGEAggregatorType.Gcn;
        // The same weights for the node itself and its neighbours, or none for the node.
        var weights = Enumerable.Range(1, features * 2).Select(i => i * 0.1).ToArray();
        layer.SetParameters(new Vector<double>(withSelf ? weights : [.. new double[features * 2], .. weights]));

        var corrections = Enumerable.Repeat(2.5, sample.Length * sample.Length).ToArray();
        var edges = new GraphEdges<double>(graph);
        var step = new GraphStep<double>(x, edges.Part(sample), x, null, [sample.Length])
        {
            IsDirected = true,
            Source = new GraphStepSource<double>(
                graph, sample, new Tensor<double>([sample.Length, sample.Length], new Vector<double>(corrections)),
                new Tensor<double>([sample.Length, 1], new Vector<double>(sample.Select(node => edges.WeightSums()[node]).ToArray()))),
        };
        var data = new List<Tensor<double>>();
        var graphs = new GraphStepGraphs<double>([layer], step.Graph, step, data);
        double[] actual;
        using (graphs.Install(data)) actual = Flat(layer.Forward(x));

        for (int row = 0; row < sample.Length; row++)
        {
            double degree = Enumerable.Range(0, nodes).Sum(other => graph[sample[row], other]) + (withSelf ? 1.0 : 0.0);
            for (int output = 0; output < 2; output++)
            {
                double expected = 0.0;
                for (int j = 0; j < features; j++)
                {
                    double sum = withSelf ? x[row, j] : 0.0;
                    for (int column = 0; column < sample.Length; column++) sum += 2.5 * graph[sample[row], sample[column]] * x[column, j];
                    expected += sum / degree * weights[(j * 2) + output];
                }

                Assert.InRange(actual[(row * 2) + output], expected - 1e-12, expected + 1e-12);
            }
        }
    }

    private static Tensor<double> BatchRows(Tensor<double> source, int[] rows)
        => AiDotNetEngine.Current.TensorIndexSelect(source, new Tensor<int>(rows, [rows.Length]), 0);

    [Theory]
    [InlineData(0, true)]
    [InlineData(0, false)]
    [InlineData(1, true)]
    [InlineData(1, false)]
    [InlineData(2, true)]
    [InlineData(3, true)]
    [InlineData(3, false)]
    public void NeighborsWithRepeats_GiveTheLossesAndUpdatesOfTheGraphSageProgram(int index, bool joinRepeats)
    {
        var reference = Data.GetProperty("repeats");
        var expected = reference.GetProperty("networks")[index];
        int nodes = Int(Sage.Value, "nodes");
        var network = new GraphSAGENetwork<double>(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: Int(Sage.Value, "features"),
                outputSize: Int(Sage.Value, "classes")),
            options: new GraphSAGEOptions
            {
                HiddenSize = Int(Sage.Value, "hidden"), PoolingHiddenSize = Int(Sage.Value, "pool"), Seed = 5,
                ConcatenateNeighbors = expected.GetProperty("concat").GetBoolean(),
                AggregatorType = expected.GetProperty("aggregator").GetString() switch
                {
                    "mean" => SAGEAggregatorType.Mean,
                    "maxpool" => SAGEAggregatorType.MaxPool,
                    "meanpool" => SAGEAggregatorType.MeanPool,
                    "gcn" => SAGEAggregatorType.Gcn,
                    var other => throw new InvalidDataException(other),
                },
            });
        var features = Matrix(Sage.Value, "x", Int(Sage.Value, "features"));
        var labels = Matrix(Sage.Value, "labels", Int(Sage.Value, "classes"));
        network.Predict(features);
        network.SetParameters(new Vector<double>(Values(expected, "weights")));

        var graph = new Tensor<double>([nodes, nodes]);
        var neighbors = reference.GetProperty("neighbors").EnumerateArray().Select(Integers).ToArray();
        for (int node = 0; node < nodes; node++)
            foreach (int neighbor in neighbors[node]) graph[node, neighbor] = 1.0;
        var edges = new GraphEdges<double>(graph);
        var sampler = new GraphNeighborSampler<double>(edges);
        sampler.KeepNeighbors(reference.GetProperty("kept").EnumerateArray()
            .Select((kept, node) => Integers(kept)
                .Select(neighbor => edges.Start(node) + neighbors[node].OrderBy(other => other).ToList().IndexOf(neighbor)).ToArray())
            .ToArray());
        var batch = Integers(reference.GetProperty("batch"));
        var positions = reference.GetProperty("positions").EnumerateArray().Select(Integers).ToArray();
        var (rows, sampled) = sampler.SampleWithRepeats(batch, positions, joinRepeats);
        if (!joinRepeats) Assert.Equal(3 + 6 + 18, rows.Length);

        foreach (double loss in Values(expected, "losses"))
        {
            ((IGraphTrainable<double>)network).TrainOnGraphStep(new GraphStep<double>(
                BatchRows(features, rows), sampled, BatchRows(labels, rows), Enumerable.Range(0, batch.Length).ToArray(), [rows.Length])
            {
                IsDirected = true,
            });
            Assert.InRange(network.GetLastLoss(), loss - 5e-6, loss + 5e-6);
        }

        AssertClose(Values(expected, "after"), network.GetParameters().ToArray(), AdamTolerance, "weight");
    }

    [Fact]
    public void RowLosses_AddUpToTheLossFunctionsOwnMean()
    {
        var random = new Random(3);
        Tensor<double> Random(Func<double> value)
            => new([4, 3], new Vector<double>(Enumerable.Range(0, 12).Select(_ => value()).ToArray()));
        var scores = Random(() => random.NextDouble() - 0.5);
        var shares = Random(() => random.NextDouble());
        var oneHot = new Tensor<double>([4, 3]);
        for (int row = 0; row < 4; row++) oneHot[row, row % 3] = 1.0;
        double[] weights = [0.1, 2.0, 0.0, 0.7];
        var column = new Tensor<double>([4, 1], new Vector<double>(weights));
        foreach (var (loss, labels) in new (LossFunctionBase<double>, Tensor<double>)[]
                 {
                     (new CrossEntropyWithLogitsLoss<double>(), oneHot), (new BinaryCrossEntropyWithLogitsLoss<double>(), shares),
                     (new MeanSquaredErrorLoss<double>(), shares), (new MeanAbsoluteErrorLoss<double>(), shares),
                 })
        {
            double expected = Enumerable.Range(0, 4)
                .Sum(row => weights[row] * Flat(loss.ComputeTapeLoss(BatchRows(scores, [row]), BatchRows(labels, [row])))[0]);
            double actual = Flat(GraphRowLosses<double>.WeightedSum(loss, scores, labels, column))[0];
            Assert.InRange(actual, expected - 1e-12, expected + 1e-12);
        }
    }
}
