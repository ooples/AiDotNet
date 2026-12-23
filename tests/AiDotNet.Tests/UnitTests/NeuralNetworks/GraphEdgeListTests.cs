using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// A graph with few connections runs over its edges instead of a [nodes, nodes] matrix. Both must give the same outputs,
/// gradients and training, and the edges must be saved, loaded and cloned with the network.
/// </summary>
[Collection("NonParallelIntegration")]
public class GraphEdgeListTests
{
    private const int Nodes = 40;
    private const int FeatureCount = 4;

    // A graph with more connections is kept as a dense matrix.
    private const int LargestSparseCount = Nodes * Nodes / 8;

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: FeatureCount, outputSize: 3);

    private static NeuralNetworkBase<double> Create(string model) => model switch
    {
        "gcn" => new GraphNeuralNetwork<double>(new GraphNeuralNetworkOptions
        {
            InputSize = FeatureCount, OutputSize = 3, HiddenSize = 5, NumLayers = 2, DropoutRate = 0.0, Seed = 3,
        }),
        "gat" => new GraphAttentionNetwork<double>(Architecture(), options: new GraphAttentionNetworkOptions
        {
            HiddenSize = 6, NumLayers = 2, NumHeads = 2, DropoutRate = 0.0, FeatureDropoutRate = 0.0, Seed = 3,
        }),
        "gin" => new GraphIsomorphismNetwork<double>(Architecture(), options: new GraphIsomorphismNetworkOptions
        {
            HiddenSize = 5, NumLayers = 3, FinalDropoutRate = 0.0, GraphPooling = null, Seed = 3,
        }),
        _ => new GraphSAGENetwork<double>(Architecture(), options: new GraphSAGEOptions
        {
            HiddenSize = 5, NumLayers = 2, PoolingHiddenSize = 4, LstmHiddenSize = 4, Seed = 3,
            AggregatorType = (SAGEAggregatorType)Enum.Parse(typeof(SAGEAggregatorType), model),
        }),
    };

    public static TheoryData<string> Models()
    {
        var models = new TheoryData<string> { "gcn", "gat", "gin" };
        foreach (var aggregator in Enum.GetNames(typeof(SAGEAggregatorType))) models.Add(aggregator);
        return models;
    }

    // Directed and weighted, with self-loops; the last two nodes have no neighbours.
    private static List<(int Row, int Column, double Weight)> Entries(int seed, int count = 80)
    {
        var random = new Random(seed);
        var entries = new Dictionary<(int, int), double>();
        entries[(3, 3)] = 0.75;
        while (entries.Count < count) entries[(random.Next(Nodes - 2), random.Next(Nodes - 2))] = 0.5 + random.NextDouble();
        return entries.Select(entry => (entry.Key.Item1, entry.Key.Item2, entry.Value)).ToList();
    }

    private static Tensor<double> Dense(IEnumerable<(int Row, int Column, double Weight)> entries)
    {
        var graph = new Tensor<double>([Nodes, Nodes]);
        foreach (var (row, column, weight) in entries) graph[row, column] += weight;
        return graph;
    }

    private static SparseTensor<double> Sparse(IReadOnlyCollection<(int Row, int Column, double Weight)> entries) => new(
        Nodes, Nodes, entries.Select(entry => entry.Row).ToArray(), entries.Select(entry => entry.Column).ToArray(),
        entries.Select(entry => entry.Weight).ToArray());

    private static Tensor<double> Random(int seed, params int[] shape)
    {
        var random = new Random(seed);
        return new(shape, new Vector<double>(
            Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => random.NextDouble() - 0.5).ToArray()));
    }

    private static Tensor<double> Labels()
    {
        var labels = new Tensor<double>([Nodes, 3]);
        for (int i = 0; i < Nodes; i++) labels[i, (i * i) % 3] = 1.0;
        return labels;
    }

    private static double[] Values(Tensor<double> tensor) => tensor.ToVector().ToArray();

    private static void AssertClose(double[] expected, double[] actual, double tolerance = 1e-10)
    {
        Assert.Equal(expected.Length, actual.Length);
        Assert.InRange(expected.Zip(actual, (x, y) => Math.Abs(x - y)).Max(), 0.0, tolerance);
    }

    private static T WithCompilation<T>(bool compiled, Func<T> run)
    {
        var previous = TensorCodecOptions.Current;
        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
        try
        {
            return run();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previous);
        }
    }

    private static NeuralNetworkBase<double> WithPlainSteps(NeuralNetworkBase<double> network)
    {
        // Adam would enlarge the rounding in gradients that are zero.
        network.SetBaseTrainOptimizer(new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(
            network, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.05, EnableGradientClipping = false,
            }));
        return network;
    }

    private static double[] TrainOn(NeuralNetworkBase<double> network, IEnumerable<Tensor<double>> graphs)
    {
        foreach (var graph in graphs)
        {
            ((IGraphInferenceModel<double>)network).SetAdjacencyMatrix(graph);
            network.Train(Random(4, Nodes, FeatureCount), Labels());
        }

        return network.GetParameters().ToArray();
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Layer_OverEdges_EqualsTheDenseLayer_InOutputAndGradients(string model)
    {
        var network = Create(model);
        network.Predict(Random(4, Nodes, FeatureCount));
        var layer = network.Layers.OfType<IGraphConvolutionLayer<double>>().First();
        var trainable = (ITrainableLayer<double>)layer;
        var engine = AiDotNetEngine.Current;

        List<double[]> Run(Tensor<double> graph, Tensor<double> input)
        {
            layer.SetAdjacencyMatrix(graph);
            var parameters = trainable.GetTrainableParameters();
            using var tape = new GradientTape<double>();
            var output = ((ILayer<double>)layer).Forward(input);
            var loss = engine.ReduceSum(engine.TensorMultiply(output, Random(9, output.Shape.ToArray())), null);
            var gradients = tape.ComputeGradients(loss, [.. parameters, input]);
            var results = new List<double[]> { Values(output) };
            foreach (var tensor in parameters.Append(input))
                results.Add(gradients.TryGetValue(tensor, out var gradient) && gradient is not null ? Values(gradient) : []);
            return results;
        }

        foreach (int count in new[] { 80, LargestSparseCount, LargestSparseCount + 1 }) Compare(Entries(1, count));

        void Compare(List<(int Row, int Column, double Weight)> entries)
        {
            // An entry given twice counts as their sum.
            var repeated = entries.Select(entry => (entry.Row, entry.Column, entry.Weight * 0.25))
                .Concat(entries.Select(entry => (entry.Row, entry.Column, entry.Weight * 0.75))).ToList();
            foreach (int batch in new[] { 1, 2 })
            {
                var input = Random(5, batch, Nodes, FeatureCount);
                // A graph for each item of the batch is always dense.
                var dense = new Tensor<double>(
                    [batch, Nodes, Nodes], new Vector<double>(Enumerable.Repeat(Values(Dense(entries)), batch).SelectMany(x => x).ToArray()));
                var expected = Run(dense, input);
                foreach (var sparse in new[] { Sparse(entries), Sparse(repeated) })
                {
                    var actual = Run(sparse, input);
                    Assert.Equal(expected.Count, actual.Count);
                    for (int i = 0; i < expected.Count; i++)
                    {
                        if (expected[i].Length == 0 || actual[i].Length == 0)
                            Assert.All(expected[i].Concat(actual[i]), value => Assert.Equal(0.0, value));
                        else AssertClose(expected[i], actual[i]);
                    }
                }
            }
        }
    }

    [Fact]
    public void Graph_BecomesEdges_UpToOneConnectionInEightEntries()
    {
        Assert.IsType<SparseTensor<double>>(GraphEdges<double>.Compact(Dense(Entries(1, LargestSparseCount))));
        var dense = Dense(Entries(1, LargestSparseCount + 1));
        Assert.Same(dense, GraphEdges<double>.Compact(dense));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Training_FollowsAGraphThatChangesBetweenSteps(string model)
    {
        Tensor<double> first = Dense(Entries(1)), second = Dense(Entries(2)), changed = Dense(Entries(1));
        Tensor<double>[] graphs = [first, first, second, second, first, second, changed, changed];

        double[] Trained(bool compiled) => WithCompilation(compiled, () =>
        {
            var network = WithPlainSteps(Create(model));
            TrainOn(network, graphs);
            // The same tensor with another connection.
            changed[0, 7] = 3.0;
            var weights = TrainOn(network, [changed]);
            changed[0, 7] = 0.0;
            return weights;
        });

        var eager = Trained(compiled: false);
        AssertClose(eager, Trained(compiled: true));
        // The graph matters, so a step that kept an old one would show.
        Assert.NotEqual(eager, WithCompilation(false, () => TrainOn(WithPlainSteps(Create(model)), Enumerable.Repeat(first, 9))));
    }

    [Fact]
    public void Steps_AreCompiledForARepeatedGraph_AndNotForOneThatIsUsedOnce()
        => WithCompilation(true, () =>
        {
            var network = Create("gcn");
            TrainOn(network, Enumerable.Repeat(Dense(Entries(1)), 3));
            Assert.Equal((3, 0), (network.CustomFusedStepCount, network.CustomEagerStepCount));
            Assert.Equal(1, network.CompiledObjectiveLayoutCount);
            TrainOn(network, Enumerable.Range(2, 4).Select(seed => Dense(Entries(seed))));
            Assert.Equal(1, network.CompiledObjectiveLayoutCount);
            return true;
        });

    [Fact]
    public void SampledSteps_AfterCompiledOnes_ContinueTheSameOptimizer()
    {
        double[] Trained(bool compiled) => WithCompilation(compiled, () =>
        {
            var network = (GraphSAGENetwork<double>)Create("Mean");
            var graph = Dense(Entries(1));
            var features = Random(4, Nodes, FeatureCount);
            network.TrainOnGraph(features, graph, Labels(), epochs: 3);
            network.TrainMiniBatch(features, graph, Labels(), Enumerable.Range(0, 30).ToArray(), batchSize: 10, epochs: 2);
            network.TrainOnGraph(features, graph, Labels(), epochs: 2);
            return network.GetParameters().ToArray();
        });

        AssertClose(Trained(compiled: false), Trained(compiled: true), 1e-8);
    }

    [Fact]
    public void Layer_StillGivesTheGradientOfADenseGraph()
    {
        var layer = Create("Sum").Layers.OfType<IGraphConvolutionLayer<double>>().First();
        var graph = Dense(Entries(1));
        layer.SetAdjacencyMatrix(graph);
        var engine = AiDotNetEngine.Current;
        using var tape = new GradientTape<double>();
        var output = ((ILayer<double>)layer).Forward(Random(4, Nodes, FeatureCount));
        var gradients = tape.ComputeGradients(engine.ReduceSum(output, null), [graph]);
        Assert.True(gradients.TryGetValue(graph, out var gradient));
        // Also where there is no connection.
        Assert.Contains(Enumerable.Range(0, Nodes * Nodes), i => Values(graph)[i] == 0.0 && Values(gradient)[i] != 0.0);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void SparseGraph_IsKeptByClonesAndSavedNetworks(string model)
    {
        var network = Create(model);
        var features = Random(4, Nodes, FeatureCount);
        ((IGraphInferenceModel<double>)network).SetAdjacencyMatrix(Dense(Entries(1)));
        var expected = Values(network.Predict(features));
        ((IGraphInferenceModel<double>)network).SetAdjacencyMatrix(Sparse(Entries(1)));
        AssertClose(expected, Values(network.Predict(features)));

        var clone = (NeuralNetworkBase<double>)network.Clone();
        AssertClose(expected, Values(clone.Predict(features)));
        var loaded = Create(model);
        loaded.Deserialize(network.Serialize());
        AssertClose(expected, Values(loaded.Predict(features)));
        AssertClose(expected, Values(((NeuralNetworkBase<double>)loaded.Clone()).Predict(features)));

        // The copies have a graph of their own.
        ((IGraphInferenceModel<double>)clone).SetAdjacencyMatrix(Sparse(Entries(2)));
        Assert.NotEqual(expected, Values(clone.Predict(features)));
        AssertClose(expected, Values(network.Predict(features)));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void SavedSparseGraph_ReplacesTheGraphOfTheLoadingNetwork_AndNotItsValues(string model)
    {
        var features = Random(4, Nodes, FeatureCount);
        var saved = Create(model);
        ((IGraphInferenceModel<double>)saved).SetAdjacencyMatrix(Sparse(Entries(1)));
        var expected = Values(saved.Predict(features));

        // A graph with as many edges, so both are saved as tables of the same size.
        var own = Sparse(Entries(1).Select(entry => ((entry.Row + 1) % Nodes, entry.Column, 2.0)).ToList());
        var before = Values(own.ToDense());
        var target = Create(model);
        ((IGraphInferenceModel<double>)target).SetAdjacencyMatrix(own);
        var other = Create(model);
        ((IGraphInferenceModel<double>)other).SetAdjacencyMatrix(own);
        var untouched = Values(other.Predict(features));

        target.Deserialize(saved.Serialize());
        AssertClose(expected, Values(target.Predict(features)));
        Assert.Equal(before, Values(own.ToDense()));
        AssertClose(untouched, Values(other.Predict(features)));
    }

    [Fact]
    public void SavedNetwork_HasAnotherFormatVersion_OnlyWithASparseGraph()
    {
        // Versions before 11 cannot read a table of edges; they refuse the file because of its number.
        static int Version(NeuralNetworkBase<double> network) => BitConverter.ToInt32(network.Serialize(), sizeof(int));
        var network = Create("gcn");
        ((IGraphInferenceModel<double>)network).SetAdjacencyMatrix(Dense(Entries(1)));
        Assert.Equal(10, Version(network));
        ((IGraphInferenceModel<double>)network).SetAdjacencyMatrix(Sparse(Entries(1)));
        Assert.Equal(11, Version(network));

        // Loaded and saved again without a prediction in between.
        var loaded = Create("gcn");
        loaded.Deserialize(network.Serialize());
        Assert.Equal(11, Version(loaded));
    }

    [Fact]
    public void Edges_AddRepeatedEntries_DropZeros_AndSortTheRows()
    {
        var edges = GraphEdges<double>.FromEntries(4, [(2, 3, 1.0), (0, 1, 2.0), (2, 0, 4.0), (0, 1, 0.5), (3, 3, 1.0), (3, 3, -1.0)]);
        Assert.Equal([0, 2, 2], edges.Targets());
        Assert.Equal([1, 0, 3], edges.Neighbors);
        Assert.Equal([2.5, 4.0, 1.0], edges.Weights);
        Assert.Throws<ArgumentException>(() => GraphEdges<double>.FromEntries(4, [(0, 4, 1.0)]));
    }

    [Fact]
    public void Graph_OfManyNodes_NeedsNoMatrix()
    {
        // A dense matrix of this many nodes does not fit in an array.
        const int nodes = 60000;
        var network = new GraphNeuralNetwork<double>(new GraphNeuralNetworkOptions
        {
            InputSize = 2, OutputSize = 2, HiddenSize = 2, NumLayers = 1, Seed = 3,
        });
        network.SetEdges(
            new Tensor<int>(Enumerable.Range(0, nodes - 1).ToArray(), [nodes - 1]),
            new Tensor<int>(Enumerable.Range(1, nodes - 1).ToArray(), [nodes - 1]), nodes);
        Assert.Equal([nodes, 2], network.Predict(Random(1, nodes, 2)).Shape.ToArray());
    }
}
