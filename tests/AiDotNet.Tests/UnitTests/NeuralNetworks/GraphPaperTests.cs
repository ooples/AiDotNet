using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tasks.Graph;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>A small graph of two communities in which only the links tell an unlabelled node's class.</summary>
internal static class TwoCommunityGraph
{
    internal const int Nodes = 60;
    internal const int Classes = 2;

    internal static NeuralNetworkArchitecture<double> Architecture(int seed = 7) => new(InputType.OneDimensional,
        NeuralNetworkTaskType.MultiClassClassification, inputSize: Nodes, outputSize: Classes) { RandomSeed = seed };

    /// <summary>One-hot node ids: they say nothing about a node that has no label.</summary>
    internal static Tensor<double> Features() => Identity();

    internal static Tensor<double> Identity()
    {
        var identity = new Tensor<double>([Nodes, Nodes]);
        for (int i = 0; i < Nodes; i++) identity[i, i] = 1.0;
        return identity;
    }

    internal static Tensor<double> Links()
    {
        var random = new Random(11);
        var links = new Tensor<double>([Nodes, Nodes]);
        for (int i = 0; i < Nodes; i++)
            for (int j = i + 1; j < Nodes; j++)
                if (random.NextDouble() < (i % Classes == j % Classes ? 0.3 : 0.02)) links[i, j] = links[j, i] = 1.0;
        return links;
    }

    internal static Tensor<double> WithSelfLoops(Tensor<double> links)
    {
        var looped = links.Clone();
        for (int i = 0; i < Nodes; i++) looped[i, i] = 1.0;
        return looped;
    }

    /// <summary>D^-1/2 (A + I) D^-1/2, Kipf and Welling 2017, Eq. 9.</summary>
    internal static Tensor<double> Normalized(Tensor<double> links)
    {
        var a = WithSelfLoops(links);
        var degree = Enumerable.Range(0, Nodes).Select(i => Enumerable.Range(0, Nodes).Sum(j => a[i, j])).ToArray();
        for (int i = 0; i < Nodes; i++)
            for (int j = 0; j < Nodes; j++) a[i, j] /= Math.Sqrt(degree[i] * degree[j]);
        return a;
    }

    /// <summary>One-hot classes; <paramref name="wrongHeldOut"/> gives every node without a training label the other class.</summary>
    internal static Tensor<double> Labels(bool wrongHeldOut = false)
    {
        var labels = new Tensor<double>([Nodes, Classes]);
        for (int i = 0; i < Nodes; i++) labels[i, wrongHeldOut && !Train[i] ? 1 - (i % Classes) : i % Classes] = 1.0;
        return labels;
    }

    internal static readonly bool[] Train = Enumerable.Range(0, Nodes).Select(i => i < 10).ToArray();
    internal static readonly bool[] HeldOut = Train.Select(train => !train).ToArray();

    internal static NodeClassificationTask<double> Task(Tensor<double> graph, Tensor<double> labels)
    {
        var task = new NodeClassificationTask<double>
        {
            Labels = labels,
            NumClasses = Classes,
            TrainIndices = Enumerable.Range(0, Nodes).Where(i => Train[i]).ToArray(),
            TestIndices = Enumerable.Range(0, Nodes).Where(i => HeldOut[i]).ToArray(),
        };
        task.Graph.NodeFeatures = Features();
        task.Graph.AdjacencyMatrix = graph;
        return task;
    }

    internal static AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> OptimizerOf(NeuralNetworkBase<double> network)
        => Assert.IsType<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(network.ResolveTrainingOptimizer().GetOptions());
}

/// <summary>
/// Every graph model must classify nodes it has no label for from the links alone. A graph model whose loss, masking or
/// aggregation is wrong still runs and still lowers its training loss, so the other family checks cannot see it.
/// </summary>
public class GraphModelsLearnFromLinksTests
{
    public static IEnumerable<object[]> Models => new[] { "GAT", "GIN", "GCN", "SAGE" }.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Models))]
    public void UnlabelledNodes_AreClassifiedFromTheLinks(string model)
    {
        double linked = HeldOutAccuracy(model, TwoCommunityGraph.Links());
        double unlinked = HeldOutAccuracy(model, new Tensor<double>([TwoCommunityGraph.Nodes, TwoCommunityGraph.Nodes]));

        Assert.True(linked >= 0.85, $"{model} classified {linked:P0} of the unlabelled nodes with the links");
        Assert.True(linked >= unlinked + 0.2, $"{model}: {linked:P0} with the links, {unlinked:P0} without");
    }

    private static double HeldOutAccuracy(string model, Tensor<double> links)
    {
        var x = TwoCommunityGraph.Features();
        var y = TwoCommunityGraph.Labels();
        var looped = TwoCommunityGraph.WithSelfLoops(links);
        switch (model)
        {
            case "GAT":
                var gat = new GraphAttentionNetwork<double>(TwoCommunityGraph.Architecture());
                gat.TrainOnGraph(x, looped, y, TwoCommunityGraph.Train, epochs: 200);
                return gat.Evaluate(x, looped, y, TwoCommunityGraph.HeldOut);
            case "GIN":
                var gin = new GraphIsomorphismNetwork<double>(TwoCommunityGraph.Architecture());
                gin.TrainOnGraph(x, links, y, TwoCommunityGraph.Train, epochs: 100);
                return gin.Evaluate(x, links, y, TwoCommunityGraph.HeldOut);
            case "GCN":
                var gcn = new NodeClassificationModel<double>(TwoCommunityGraph.Architecture());
                var task = TwoCommunityGraph.Task(TwoCommunityGraph.Normalized(links), y);
                gcn.TrainOnTask(task, epochs: 200);
                return gcn.EvaluateOnTask(task);
            default:
                var sage = new GraphSAGENetwork<double>(TwoCommunityGraph.Architecture());
                sage.TrainOnGraph(x, links, y, TwoCommunityGraph.Train, epochs: 100);
                return sage.Evaluate(x, links, y, TwoCommunityGraph.HeldOut);
        }
    }
}

/// <summary>Velickovic et al. 2018, "Graph Attention Networks", Sec. 2.1 and 3.3.</summary>
public class GraphAttentionNetworkPaperTests
{
    [Fact]
    public void Layer_ComputesTheAttentionOfEquations3And4()
    {
        // Two inputs, one output, one head: e_ij = LeakyReLU(a1 w x_i + a2 w x_j), alpha = softmax over the neighbours.
        var layer = new GraphAttentionLayer<double>(2, 1);
        var parameters = layer.GetTrainableParameters();
        parameters[0][0, 0, 0] = 0.7; parameters[0][0, 1, 0] = -0.4;
        parameters[1][0, 0] = 0.9; parameters[1][0, 1] = -1.3;
        var x = new Tensor<double>([3, 2], new Vector<double>(new[] { 1.0, 0.5, -0.8, 1.2, 0.3, -2.0 }));
        var graph = new Tensor<double>([3, 3], new Vector<double>(new[] { 1.0, 1, 0, 1, 1, 1, 0, 1, 1 }));
        layer.SetAdjacencyMatrix(graph);
        layer.SetTrainingMode(false);

        var output = layer.Forward(x);

        var h = Enumerable.Range(0, 3).Select(i => (0.7 * x[i, 0]) - (0.4 * x[i, 1])).ToArray();
        for (int i = 0; i < 3; i++)
        {
            var scores = Enumerable.Range(0, 3).Where(j => graph[i, j] != 0)
                .Select(j => (Node: j, Score: (0.9 * h[i]) - (1.3 * h[j])))
                .Select(e => (e.Node, Weight: Math.Exp(e.Score > 0 ? e.Score : 0.2 * e.Score))).ToArray();
            double expected = scores.Sum(e => e.Weight * h[e.Node]) / scores.Sum(e => e.Weight);
            Assert.Equal(expected, output[i, 0], 9);
        }
    }

    [Fact]
    public void Dropout_IsOnBothLayersInputs()
    {
        var layers = new GraphAttentionNetwork<double>(TwoCommunityGraph.Architecture()).Layers;

        Assert.Equal(new[] { typeof(DropoutLayer<double>), typeof(GraphAttentionLayer<double>), typeof(DropoutLayer<double>), typeof(GraphAttentionLayer<double>) },
            layers.Select(layer => layer.GetType()));
    }

    [Theory]
    [InlineData(0.005)]
    [InlineData(0.01)]
    public void L2Of00005_ReachesEveryTrainingRate(double learningRate)
    {
        // The declared decay reached neither the default optimizer nor the one a caller's own rate builds.
        var network = new GraphAttentionNetwork<double>(TwoCommunityGraph.Architecture());
        var options = TwoCommunityGraph.OptimizerOf(network);
        Assert.Equal(0.005, options.InitialLearningRate);
        Assert.Equal(0.0005, options.Regularization.GetOptions().Strength);
        Assert.Equal(AiDotNet.Models.RecipeFidelity.Exact, PaperOptimizerFactory.ReportsFor(network)[0].Fidelity);

        // A weight that no training node reaches gets no gradient, so only the L2 term can move it.
        var graph = TwoCommunityGraph.Identity();
        var weights = network.Layers.OfType<GraphAttentionLayer<double>>().First().GetTrainableParameters()[0];
        int unreached = TwoCommunityGraph.Nodes - 1;
        double before = Math.Abs(weights[0, unreached, 0]);
        network.TrainOnGraph(TwoCommunityGraph.Features(), graph, TwoCommunityGraph.Labels(), TwoCommunityGraph.Train, epochs: 3, learningRate: learningRate);
        weights = network.Layers.OfType<GraphAttentionLayer<double>>().First().GetTrainableParameters()[0];
        Assert.True(Math.Abs(weights[0, unreached, 0]) < before, $"|w| {before} -> {Math.Abs(weights[0, unreached, 0])}");
    }

    [Fact]
    public void AttentionVectors_StartFromGlorot()
    {
        const int features = 8;
        var attention = new GraphAttentionLayer<double>(4, features, numHeads: 512).GetTrainableParameters()[1].ToArray();

        double variance = attention.Average(value => value * value);
        double glorot = 2.0 / ((2 * features) + 1);
        // The library cuts its normal draw off at two standard deviations, which leaves 77% of the variance.
        Assert.InRange(variance, 0.7 * glorot, 1.1 * glorot);
    }
}

/// <summary>Xu et al. 2019, "How Powerful are Graph Neural Networks?", Eq. 4.1 and Sec. 7.</summary>
public class GraphIsomorphismNetworkPaperTests
{
    [Fact]
    public void Layer_ComputesEquation41()
    {
        const double epsilon = 0.25;
        var layer = new GraphIsomorphismLayer<double>(2, 2, mlpHiddenDim: 3, learnEpsilon: true, epsilon: epsilon);
        var p = layer.GetTrainableParameters();
        var x = new Tensor<double>([3, 2], new Vector<double>(new[] { 1.0, 0.5, -0.8, 1.2, 0.3, -2.0 }));
        var links = new Tensor<double>([3, 3], new Vector<double>(new[] { 0.0, 1, 0, 1, 0, 1, 0, 1, 0 }));
        layer.SetAdjacencyMatrix(links);

        var output = layer.Forward(x);

        for (int v = 0; v < 3; v++)
        {
            var sum = Enumerable.Range(0, 2).Select(f => ((1 + epsilon) * x[v, f]) + Enumerable.Range(0, 3).Sum(u => links[v, u] * x[u, f])).ToArray();
            var hidden = Enumerable.Range(0, 3).Select(k => Math.Max(0, p[2][k] + Enumerable.Range(0, 2).Sum(f => sum[f] * p[0][f, k]))).ToArray();
            for (int o = 0; o < 2; o++)
                Assert.Equal(p[3][o] + Enumerable.Range(0, 3).Sum(k => hidden[k] * p[1][k, o]), output[v, o], 9);
        }
    }

    [Fact]
    public void EveryHiddenLayer_IsBatchNormalizedBeforeItsActivation()
    {
        var types = new GraphIsomorphismNetwork<double>(TwoCommunityGraph.Architecture()).Layers.Select(layer => layer.GetType()).ToList();

        var hidden = new[] { typeof(GraphIsomorphismLayer<double>), typeof(BatchNormalizationLayer<double>), typeof(ActivationLayer<double>) };
        Assert.Equal(Enumerable.Repeat(hidden, 4).SelectMany(block => block).Append(typeof(GraphIsomorphismLayer<double>)), types);
    }

    [Theory]
    [InlineData(NeuralNetworkTaskType.MultiClassClassification, typeof(CrossEntropyWithLogitsLoss<double>))]
    [InlineData(NeuralNetworkTaskType.BinaryClassification, typeof(BinaryCrossEntropyWithLogitsLoss<double>))]
    [InlineData(NeuralNetworkTaskType.Regression, typeof(MeanSquaredErrorLoss<double>))]
    public void DefaultLoss_FitsTheTask(NeuralNetworkTaskType task, Type loss)
        => Assert.IsType(loss, new GraphIsomorphismNetwork<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, task, inputSize: 4, outputSize: 2)).DefaultLossFunction);

    [Fact]
    public void Mask_KeepsHeldOutLabelsOutOfTraining()
    {
        double[] Train(bool wrongHeldOut)
        {
            var network = new GraphIsomorphismNetwork<double>(TwoCommunityGraph.Architecture());
            network.TrainOnGraph(TwoCommunityGraph.Features(), TwoCommunityGraph.Links(), TwoCommunityGraph.Labels(wrongHeldOut), TwoCommunityGraph.Train, epochs: 3);
            return network.GetParameters().ToArray();
        }

        Assert.Equal(Train(false), Train(true));
    }
}

/// <summary>Kipf and Welling 2017, "Semi-Supervised Classification with Graph Convolutional Networks", Eq. 9 and Sec. 5.2.</summary>
public class NodeClassificationModelPaperTests
{
    [Fact]
    public void Network_IsTheTwoLayerModelOfEquation9()
    {
        var model = new NodeClassificationModel<double>(TwoCommunityGraph.Architecture());
        var graph = TwoCommunityGraph.Normalized(TwoCommunityGraph.Links());
        model.SetAdjacencyMatrix(graph);
        var layers = model.Layers.OfType<GraphConvolutionalLayer<double>>().ToList();

        Assert.Equal(new[] { typeof(DropoutLayer<double>), typeof(GraphConvolutionalLayer<double>), typeof(ActivationLayer<double>), typeof(DropoutLayer<double>), typeof(GraphConvolutionalLayer<double>) },
            model.Layers.Select(layer => layer.GetType()));
        Assert.Equal((TwoCommunityGraph.Nodes * 16) + (16 * TwoCommunityGraph.Classes), model.ParameterCount);

        // Z = A ReLU(A X W0) W1, with X the identity here.
        var output = model.Predict(TwoCommunityGraph.Features());
        var w0 = layers[0].GetTrainableParameters()[0];
        var w1 = layers[1].GetTrainableParameters()[0];
        int n = TwoCommunityGraph.Nodes;
        var hidden = Enumerable.Range(0, n).Select(v => Enumerable.Range(0, 16)
            .Select(k => Math.Max(0, Enumerable.Range(0, n).Sum(u => graph[v, u] * w0[u, k]))).ToArray()).ToArray();
        for (int v = 0; v < n; v += 13)
            for (int c = 0; c < TwoCommunityGraph.Classes; c++)
                Assert.Equal(Enumerable.Range(0, n).Sum(u => graph[v, u] * Enumerable.Range(0, 16).Sum(k => hidden[u][k] * w1[k, c])), output[v, c], 9);
    }

    [Fact]
    public void L2Of00005_AppliesToTheFirstLayerOnly()
    {
        var model = new NodeClassificationModel<double>(TwoCommunityGraph.Architecture());
        var options = TwoCommunityGraph.OptimizerOf(model);
        var weights = model.Layers.OfType<GraphConvolutionalLayer<double>>().Select(layer => layer.GetTrainableParameters()[0]).ToList();

        var first = options.Regularization.Regularize(new Tensor<double>(weights[0].Shape.ToArray()), weights[0]);
        var second = options.Regularization.Regularize(new Tensor<double>(weights[1].Shape.ToArray()), weights[1]);

        Assert.Equal(0.01, options.InitialLearningRate);
        Assert.Equal(5e-4 * weights[0][0, 0], first[0, 0], 12);
        Assert.All(second.ToArray(), value => Assert.Equal(0.0, value));
        Assert.Equal(AiDotNet.Models.RecipeFidelity.Exact, PaperOptimizerFactory.ReportsFor(model)[0].Fidelity);
    }

    [Fact]
    public void HeldOutLabels_StayOutOfTraining()
    {
        double[] Train(bool wrongHeldOut)
        {
            var model = new NodeClassificationModel<double>(TwoCommunityGraph.Architecture());
            model.TrainOnTask(TwoCommunityGraph.Task(TwoCommunityGraph.Normalized(TwoCommunityGraph.Links()), TwoCommunityGraph.Labels(wrongHeldOut)), epochs: 3);
            return model.GetParameters().ToArray();
        }

        Assert.Equal(Train(false), Train(true));
    }
}
