using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Which end of a directed edge collects, for the networks whose options have an aggregation direction.
/// </summary>
[Collection("NonParallelIntegration")]
public class GraphAggregationDirectionTests
{
    private const int Nodes = 6;
    private const int FeatureCount = 4;

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: FeatureCount, outputSize: 3);

    private static GraphEncoderOptions Options(string model) => model switch
    {
        "sage" => new GraphSAGEOptions { HiddenSize = 5, NumLayers = 2, Seed = 3 },
        "sage-max" => new GraphSAGEOptions
        {
            HiddenSize = 5, NumLayers = 2, Seed = 3, AggregatorType = SAGEAggregatorType.MaxPool, PoolingHiddenSize = 4,
        },
        "sage-lstm" => new GraphSAGEOptions
        {
            HiddenSize = 5, NumLayers = 2, Seed = 3, AggregatorType = SAGEAggregatorType.Lstm, LstmHiddenSize = 4,
        },
        // Three layers with the input, so two graph layers as in the others.
        "gin" => new GraphIsomorphismNetworkOptions { HiddenSize = 5, NumLayers = 3, Seed = 3, FinalDropoutRate = 0.0, GraphPooling = null },
        _ => throw new ArgumentException(model),
    };

    private static NeuralNetworkBase<double> Create(GraphEncoderOptions options) => options switch
    {
        GraphSAGEOptions sage => new GraphSAGENetwork<double>(Architecture(), options: sage),
        GraphIsomorphismNetworkOptions gin => new GraphIsomorphismNetwork<double>(Architecture(), options: gin),
        _ => throw new ArgumentException(options.GetType().Name),
    };

    private static NeuralNetworkBase<double> Create(string model, GraphAggregationDirection direction)
    {
        var options = Options(model);
        options.AggregationDirection = direction;
        return Create(options);
    }

    public static TheoryData<string> Models() => ["sage", "sage-max", "sage-lstm", "gin"];

    private static Tensor<double> Features()
    {
        var random = new Random(4);
        return new([Nodes, FeatureCount], new Vector<double>(Enumerable.Range(0, Nodes * FeatureCount).Select(_ => random.NextDouble() - 0.5).ToArray()));
    }

    private static Tensor<double> Labels()
    {
        var labels = new Tensor<double>([Nodes, 3]);
        for (int i = 0; i < Nodes; i++) labels[i, i % 3] = 1.0;
        return labels;
    }

    private static readonly (int From, int To)[] Edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (5, 0), (4, 5), (2, 5)];

    // bothWays adds the reversed edges, reversed uses only them.
    private static Tensor<double> Graph(bool bothWays = false, bool reversed = false)
    {
        var graph = new Tensor<double>([Nodes, Nodes]);
        foreach (var (from, to) in Edges)
        {
            if (!reversed) graph[from, to] = 1.0;
            if (reversed || bothWays) graph[to, from] = 1.0;
        }

        return graph;
    }

    private static double[] Predict(NeuralNetworkBase<double> network, Tensor<double> graph)
    {
        ((IGraphInferenceModel<double>)network).SetAdjacencyMatrix(graph);
        return network.Predict(Features()).ToVector().ToArray();
    }

    private static void Train(NeuralNetworkBase<double> network, Tensor<double> graph, int epochs = 3)
    {
        if (network is GraphSAGENetwork<double> sage) sage.TrainOnGraph(Features(), graph, Labels(), epochs: epochs);
        else ((GraphIsomorphismNetwork<double>)network).TrainOnGraph(Features(), graph, Labels(), epochs: epochs);
    }

    private static void AssertClose(double[] expected, double[] actual)
        => Assert.InRange(expected.Zip(actual, (x, y) => Math.Abs(x - y)).Max(), 0.0, 1e-10);

    [Theory]
    [MemberData(nameof(Models))]
    public void Prediction_CollectsFromTheChosenEnd(string model)
    {
        var targets = Predict(Create(model, GraphAggregationDirection.EdgeTargets), Graph());
        var sources = Predict(Create(model, GraphAggregationDirection.EdgeSources), Graph());
        var both = Predict(Create(model, GraphAggregationDirection.Both), Graph());
        AssertClose(Predict(Create(model, GraphAggregationDirection.EdgeTargets), Graph(reversed: true)), sources);
        AssertClose(Predict(Create(model, GraphAggregationDirection.EdgeTargets), Graph(bothWays: true)), both);
        AssertClose(both, Predict(Create(Options(model)), Graph()));
        Assert.NotEqual(targets, sources);
        Assert.NotEqual(targets, both);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Training_CollectsFromTheChosenEnd(string model)
    {
        double[] Trained(GraphAggregationDirection direction, Tensor<double> graph)
        {
            var network = Create(model, direction);
            Train(network, graph);
            return network.GetParameters().ToArray();
        }

        AssertClose(Trained(GraphAggregationDirection.EdgeTargets, Graph(reversed: true)), Trained(GraphAggregationDirection.EdgeSources, Graph()));
        AssertClose(Trained(GraphAggregationDirection.EdgeTargets, Graph(bothWays: true)), Trained(GraphAggregationDirection.Both, Graph()));
    }

    [Fact]
    public void SampledTraining_CollectsFromTheChosenEnd()
    {
        double[] Trained(GraphAggregationDirection direction, Tensor<double> graph)
        {
            var network = (GraphSAGENetwork<double>)Create("sage", direction);
            network.TrainMiniBatch(Features(), graph, Labels(), [0, 1, 2, 3], batchSize: 2, epochs: 3);
            return network.GetParameters().ToArray();
        }

        AssertClose(Trained(GraphAggregationDirection.EdgeTargets, Graph(reversed: true)), Trained(GraphAggregationDirection.EdgeSources, Graph()));
        AssertClose(Trained(GraphAggregationDirection.EdgeTargets, Graph(bothWays: true)), Trained(GraphAggregationDirection.Both, Graph()));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void EachLayer_CanHaveItsOwnDirection_InPredictionTrainingAndCopies(string model)
    {
        NeuralNetworkBase<double> Mixed(params GraphAggregationDirection[] directions)
        {
            var options = Options(model);
            options.LayerAggregationDirections = directions;
            return Create(options);
        }

        AssertClose(
            Predict(Create(model, GraphAggregationDirection.EdgeSources), Graph()),
            Predict(Mixed(GraphAggregationDirection.EdgeSources, GraphAggregationDirection.EdgeSources), Graph()));

        var first = Mixed(GraphAggregationDirection.EdgeTargets, GraphAggregationDirection.EdgeSources);
        var second = Mixed(GraphAggregationDirection.EdgeSources, GraphAggregationDirection.EdgeTargets);
        Assert.NotEqual(Predict(first, Graph()), Predict(second, Graph()));

        Train(first, Graph());
        var swapped = Mixed(GraphAggregationDirection.EdgeSources, GraphAggregationDirection.EdgeTargets);
        Train(swapped, Graph(reversed: true));
        AssertClose(swapped.GetParameters().ToArray(), first.GetParameters().ToArray());

        var expected = Predict(first, Graph());
        AssertClose(expected, Predict((NeuralNetworkBase<double>)first.Clone(), Graph()));
        // The target is built with other directions; the saved ones have to win.
        var loaded = Create(Options(model));
        loaded.Deserialize(first.Serialize());
        AssertClose(expected, Predict(loaded, Graph()));
        AssertClose(expected, Predict((NeuralNetworkBase<double>)loaded.Clone(), Graph()));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void CompiledTraining_EqualsEagerTraining_WithMixedDirections(string model)
    {
        double[] Trained(bool compiled)
        {
            var previous = TensorCodecOptions.Current;
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
            try
            {
                var options = Options(model);
                options.LayerAggregationDirections = [GraphAggregationDirection.EdgeTargets, GraphAggregationDirection.Both];
                var network = Create(options);
                if (model == "gin")
                {
                    // Biases in front of batch normalization have a gradient of zero up to rounding. Adam would enlarge the
                    // rounding.
                    network.SetBaseTrainOptimizer(new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(
                        network, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                        {
                            InitialLearningRate = 0.05, EnableGradientClipping = false,
                        }));
                }

                // Two graphs in turn, so that a step frozen on the first one would show.
                for (int step = 0; step < 6; step++) Train(network, Graph(reversed: step % 2 == 1), epochs: 1);
                return network.GetParameters().ToArray();
            }
            finally
            {
                TensorCodecOptions.SetCurrent(previous);
            }
        }

        AssertClose(Trained(false), Trained(true));
    }

    [Fact]
    public void Both_UsesTheLargerWeight_AndKeepsAnEdgeThatExistsOneWay()
    {
        // [0, 1] and [1, 0] differ; [0, 2] exists one way and is negative.
        var graph = new Tensor<double>([3, 3], new Vector<double>([0, 2, -1, 5, 0, 0, 0, 0, 0]));
        var both = AiDotNet.NeuralNetworks.Layers.GraphNeighborhood<double>.Directed(graph, GraphAggregationDirection.Both);
        Assert.Equal([0.0, 5.0, -1.0, 5.0, 0.0, 0.0, -1.0, 0.0, 0.0], both.ToVector().ToArray());
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void ConflictingOrIncompleteDirections_Throw(string model)
    {
        var both = Options(model);
        both.LayerAggregationDirections = [GraphAggregationDirection.Both, GraphAggregationDirection.EdgeSources];
        Create(both);
        both.AggregationDirection = GraphAggregationDirection.Both;
        Assert.Throws<ArgumentException>(() => Create(both));

        var incomplete = Options(model);
        incomplete.LayerAggregationDirections = [GraphAggregationDirection.EdgeSources];
        Assert.Throws<ArgumentException>(() => Create(incomplete));
    }

    [Fact]
    public void SampledTraining_WithDifferentDirections_Throws()
    {
        var options = Options("sage");
        options.LayerAggregationDirections = [GraphAggregationDirection.EdgeTargets, GraphAggregationDirection.EdgeSources];
        var network = (GraphSAGENetwork<double>)Create(options);
        Assert.Throws<NotSupportedException>(() => network.TrainMiniBatch(Features(), Graph(), Labels(), [0, 1], batchSize: 2, epochs: 1));
    }
}
