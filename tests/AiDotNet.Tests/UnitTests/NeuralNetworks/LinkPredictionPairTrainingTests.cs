using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Tasks.Graph;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Link prediction training compared the node embeddings with the target and never scored a pair, and TrainOnTask computed
/// a gradient that it never used.
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class LinkPredictionPairTrainingTests
{
    private const int Nodes = 8, Width = 8;

    private static LinkPredictionModel<double> Model(LinkPredictionDecoder decoder = LinkPredictionDecoder.DotProduct)
    {
        var model = new LinkPredictionModel<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification,
                NetworkComplexity.Simple, inputSize: Width, outputSize: 1) { RandomSeed = 5 },
            options: new LinkPredictionOptions { HiddenDim = 16, EmbeddingDim = 4, NumLayers = 2, DropoutRate = 0, DecoderType = decoder });
        model.SetAdjacencyMatrix(Labels());
        return model;
    }

    private static bool Linked(int i, int j) => i / 4 == j / 4;

    // Two groups of four nodes; every node is linked with its own group.
    private static Tensor<double> Labels()
    {
        var labels = new Tensor<double>(new[] { Nodes, Nodes });
        for (int i = 0; i < Nodes; i++)
            for (int j = 0; j < Nodes; j++)
                labels[i, j] = Linked(i, j) ? 1 : 0;
        return labels;
    }

    private static Tensor<double> Features()
    {
        var features = new Tensor<double>(new[] { Nodes, Width });
        for (int i = 0; i < Nodes; i++) features[i, i] = 1;
        return features;
    }

    private static Tensor<double> Pairs(Func<int, int, bool> include)
    {
        var chosen = (from i in Enumerable.Range(0, Nodes) from j in Enumerable.Range(0, Nodes) where include(i, j) select (i, j)).ToArray();
        var edges = new Tensor<double>(new[] { chosen.Length, 2 });
        for (int e = 0; e < chosen.Length; e++)
        {
            edges[e, 0] = chosen[e].i;
            edges[e, 1] = chosen[e].j;
        }

        return edges;
    }

    // The mean score of the linked pairs minus that of the others.
    private static double Margin(LinkPredictionModel<double> model)
    {
        model.Predict(Features());
        return model.PredictEdges(Pairs((i, j) => i != j && Linked(i, j))).ToArray().Average()
            - model.PredictEdges(Pairs((i, j) => !Linked(i, j))).ToArray().Average();
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(LinkPredictionDecoder.DotProduct)]
    [InlineData(LinkPredictionDecoder.CosineSimilarity)]
    [InlineData(LinkPredictionDecoder.Hadamard)]
    [InlineData(LinkPredictionDecoder.Distance)]
    public void Training_on_pair_labels_scores_links_above_other_pairs(LinkPredictionDecoder decoder)
    {
        var model = Model(decoder);
        double before = Margin(model);
        var parameters = model.GetParameters().ToArray();
        for (int step = 0; step < 100; step++) model.Train(Features(), Labels());

        Assert.NotEqual(parameters, model.GetParameters().ToArray());
        double after = Margin(model);
        Assert.True(after > before && after > 0, $"{decoder}: margin {before:G4} before and {after:G4} after training.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void The_training_loss_is_the_loss_of_the_scores_of_all_pairs()
    {
        var model = Model();
        model.Predict(Features());
        double[] scores = model.PredictEdges(Pairs((_, _) => true)).ToArray();
        double[] labels = Labels().ToArray();
        double expected = scores.Zip(labels, (s, y) => Math.Log(1 + Math.Exp(s)) - (s * y)).Average();

        model.Train(Features(), Labels());

        Assert.Equal(expected, model.GetLastLoss(), 8);
    }

    [Fact]
    [Trait("category", "unit")]
    public void TrainOnTask_moves_the_encoder_and_lowers_the_loss()
    {
        var model = Model();
        model.Predict(Features());
        var before = model.GetParameters().ToArray();
        var history = model.TrainOnTask(new LinkPredictionTask<double>
        {
            Graph = new GraphData<double> { NodeFeatures = Features(), AdjacencyMatrix = Labels() },
            TrainPosEdges = Pairs((i, j) => i < j && Linked(i, j)),
            TrainNegEdges = Pairs((i, j) => i < j && !Linked(i, j)),
        }, epochs: 100);

        Assert.NotEqual(before, model.GetParameters().ToArray());
        Assert.Equal(100, history["train_loss"].Count);
        Assert.True(history["train_loss"][^1] < 0.8 * history["train_loss"][0],
            $"loss {history["train_loss"][0]:G4} to {history["train_loss"][^1]:G4}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void A_label_per_node_is_refused()
    {
        using var model = Model();
        var error = Assert.Throws<ArgumentException>(() => model.Train(Features(), new Tensor<double>(new[] { Nodes, 1 })));
        Assert.Contains("one label per pair of nodes", error.Message);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Explicit_task_rate_controls_the_step_and_rejects_invalid_values()
    {
        var task = new LinkPredictionTask<double>
        {
            Graph = new GraphData<double> { NodeFeatures = Features(), AdjacencyMatrix = Labels() },
            TrainPosEdges = Pairs((i, j) => i < j && Linked(i, j)),
            TrainNegEdges = Pairs((i, j) => i < j && !Linked(i, j)),
        };
        using var first = Model();
        using var second = Model();
        first.Predict(Features());
        second.Predict(Features());
        var initial = first.GetParameters().ToArray();
        Assert.Equal(initial, second.GetParameters().ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => first.TrainOnTask(task, 1, double.NaN));
        first.TrainOnTask(task, 1, 0.001);
        second.TrainOnTask(task, 1, 0.01);
        double Distance(double[] values) => values.Zip(initial, (v, start) => Math.Abs(v - start)).Sum();
        var small = Distance(first.GetParameters().ToArray());
        Assert.True(small > 0);
        Assert.True(Distance(second.GetParameters().ToArray()) > small);
    }

    [Fact]
    [Trait("category", "unit")]
    public Task The_builder_trains_on_pair_labels() => CheckBuilder(LinkPredictionDecoder.DotProduct);

    [Fact]
    public Task The_builder_trains_on_cosine_pair_labels() => CheckBuilder(LinkPredictionDecoder.CosineSimilarity);

    private static async Task CheckBuilder(LinkPredictionDecoder decoder)
    {
        // Every sample is one whole graph, because the builder splits and batches along the first axis.
        const int samples = 10;
        var x = new Tensor<double>(new[] { samples, Nodes, Width },
            new Vector<double>(Enumerable.Range(0, samples).SelectMany(s => Features().ToArray().Select(v => v * (1 + (0.1 * s)))).ToArray()));
        var y = new Tensor<double>(new[] { samples, Nodes, Nodes },
            new Vector<double>(Enumerable.Range(0, samples).SelectMany(_ => Labels().ToArray()).ToArray()));
        var model = Model(decoder);
        model.Predict(Features());
        var before = model.GetParameters().ToArray();

        using var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();

        using var embeddings = result.Predict(x);
        Assert.Equal(new[] { samples, Nodes, 4 }, embeddings.Shape.ToArray());
        Assert.All(embeddings.ToArray(), v => Assert.False(double.IsNaN(v)));
        Assert.NotEqual(before, model.GetParameters().ToArray());
    }

    [Fact]
    public void Cosine_sparse_and_complete_scores_honor_the_inference_threshold_and_gradient()
    {
        using var model = Model(LinkPredictionDecoder.CosineSimilarity);
        // The small vectors have a negligible norm product with each other, but score +/-1 against a unit vector.
        using var embeddings = new Tensor<double>(new double[]
        {
            0, 0, 0, 0,  1e-6, 0, 0, 0,  -1e-6, 0, 0, 0,  1, 0, 0, 0,
            -1, 0, 0, 0,  0, 1, 0, 0,  0, -1, 0, 0,  1, 1, 0, 0,
        }, new[] { Nodes, 4 });
        const BindingFlags instance = BindingFlags.Instance | BindingFlags.NonPublic;
        var type = typeof(LinkPredictionModel<double>);
        var table = type.GetField("_nodeEmbeddings", instance);
        var dense = type.GetMethod("ScoreEveryPair", instance);
        var sparse = type.GetMethod("ScorePairs", instance);
        Assert.NotNull(table);
        Assert.NotNull(dense);
        Assert.NotNull(sparse);
        table.SetValue(model, embeddings);
        using var edges = Pairs((_, _) => true);
        using var predicted = model.PredictEdges(edges);
        var expected = predicted.ToArray();
        Assert.Equal(0d, expected[Nodes + 1]);
        Assert.Equal(0d, expected[Nodes + 2]);
        Assert.Equal(1d, expected[Nodes + 3]);
        Assert.Equal(-1d, expected[Nodes + 4]);
        Assert.Equal(0d, expected[0]);

        int count = Nodes * Nodes;
        using var sources = new Tensor<int>(Enumerable.Range(0, count).Select(i => i / Nodes).ToArray(), new[] { count });
        using var targets = new Tensor<int>(Enumerable.Range(0, count).Select(i => i % Nodes).ToArray(), new[] { count });
        var pairs = Activator.CreateInstance(sparse.GetParameters()[1].ParameterType, sources, targets);
        Assert.NotNull(pairs);
        Check(dense, new object[] { embeddings });
        Check(sparse, new object[] { embeddings, pairs });

        void Check(MethodInfo method, object[] args)
        {
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
            using var scores = Assert.IsType<Tensor<double>>(method.Invoke(model, args));
            Assert.Equal(expected, scores.ToArray());
            using var loss = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.ReduceSum(scores);
            var gradient = tape.ComputeGradients(loss, new[] { embeddings })[embeddings].ToArray();
            Assert.All(gradient, value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
            Assert.All(gradient.Take(4), value => Assert.Equal(0d, value));
            Assert.Contains(gradient, value => value != 0);
        }
    }

    [Fact]
    public void DistancePreservesSmallDifferencesBetweenFloatEmbeddings()
    {
        var model = new LinkPredictionModel<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification,
                NetworkComplexity.Simple, inputSize: 2, outputSize: 1) { RandomSeed = 5 },
            options: new LinkPredictionOptions { HiddenDim = 4, EmbeddingDim = 2, NumLayers = 2, DropoutRate = 0, DecoderType = LinkPredictionDecoder.Distance });
        const float delta = 1f / 8192f;
        var embeddings = new Tensor<float>(new[] { 2, 2 }, new Vector<float>(new[] { 1f, 1f, 1f + delta, 1f }));
        var method = typeof(LinkPredictionModel<float>).GetMethod("ScoreEveryPair", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(method);
        var scores = Assert.IsType<Tensor<float>>(method.Invoke(model, new object[] { embeddings }));
        Assert.InRange(Math.Abs(scores[0, 1] + Math.Sqrt(delta * delta + 1e-12)), 0, 1e-9);
        Assert.Equal(scores[0, 1], scores[1, 0]);
        Assert.Equal(-1e-6f, scores[0, 0]);
    }
}
