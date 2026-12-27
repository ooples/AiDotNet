using AiDotNet.Data.Loaders;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.PointCloud.Layers;
using AiDotNet.PointCloud.Models;
using Xunit;
using static AiDotNet.Tests.UnitTests.PointCloud.TurnedShapes;

namespace AiDotNet.Tests.UnitTests.PointCloud;

/// <summary>PointNet on batches of clouds, <c>[clouds, points, 3]</c>, and with the batch normalization of its paper.</summary>
public class PointNetBatchTests
{
    private static PointNet<double> Small(int seed = 5, double dropout = 0) => new(new PointNetOptions
    {
        NumClasses = 2, InputMlpChannels = new[] { 16, 16 }, FeatureMlpChannels = new[] { 16, 64 }, ClassifierChannels = new[] { 32 },
        InputTransformMlpChannels = new[] { 16, 32 }, InputTransformFcChannels = new[] { 16 },
        FeatureTransformMlpChannels = new[] { 16, 32 }, FeatureTransformFcChannels = new[] { 16 },
        UseDropout = dropout > 0, DropoutRate = dropout, Seed = seed
    });

    [Fact]
    public void EveryLayerButTheLastIsNormalized()
    {
        using var network = new PointNet<double>(new PointNetOptions { NumClasses = 4 });
        Assert.Equal(new[] { 64, 64, 64, 128, 1024, 512, 256 },
            network.Layers.OfType<BatchNormalizationLayer<double>>().Select(n => n.GetInputShape()[0]));
        foreach (var transform in network.Layers.OfType<TNetLayer<double>>())
            Assert.Equal(new[] { 64, 128, 1024, 512, 256 },
                transform.GetSubLayers().OfType<BatchNormalizationLayer<double>>().Select(n => n.GetInputShape()[0]));
        Assert.IsType<DenseLayer<double>>(network.Layers[^1]);
    }

    [Fact(Timeout = 120000)]
    public async Task ACloudGetsTheSameAnswerAloneAndInABatch()
    {
        await Task.Yield();
        using var network = Small();
        var clouds = Shapes(0, 4);
        for (int step = 0; step < 5; step++) network.Train(clouds, Classes(4));

        var together = network.Predict(clouds);
        Assert.Equal(new[] { 4, 2 }, together.Shape.ToArray());
        for (int c = 0; c < 4; c++)
        {
            var alone = network.Predict(One(clouds, c));
            Assert.Equal(new[] { 1, 2 }, alone.Shape.ToArray());
            for (int k = 0; k < 2; k++) Assert.Equal(alone[0, k], together[c, k], 9);
        }

        Assert.NotEqual(together[0, 0], together[1, 0], 6);
        Assert.Throws<ArgumentException>(() => network.ClassifyPointCloud(clouds));
        Assert.Throws<ArgumentException>(() => network.ExtractGlobalFeatures(clouds));
        Assert.Throws<ArgumentException>(() => network.Predict(new Tensor<double>(new[] { 4, 3, Points })));
    }

    [Fact(Timeout = 120000)]
    public async Task EveryCloudOfABatchIsLearnedFrom()
    {
        await Task.Yield();
        var clouds = Shapes(0, 4);
        double[] After(int? changed)
        {
            using var network = Small();
            network.Train(clouds, Classes(4, changed));
            return network.Predict(clouds).ToArray();
        }

        var before = After(null);
        Assert.Equal(before, After(null));
        for (int c = 0; c < 4; c++)
            Assert.True(After(c).Zip(before, (a, b) => Math.Abs(a - b)).Max() > 1e-6, $"Another class for cloud {c} changed nothing.");
    }

    [Fact]
    public void TheOrthogonalityTermOfABatchIsTheAverageOfItsClouds()
    {
        var transform = new TNetLayer<double>(3, 3, new[] { 8 }, new[] { 8 });
        var clouds = Shapes(0, 3);
        transform.SetTrainingMode(false);
        transform.Forward(clouds);
        var values = transform.GetParameters();
        var random = RandomHelper.CreateSeededRandom(4);
        for (int i = 0; i < values.Length; i++) values[i] = random.NextDouble() - 0.5;
        transform.SetParameters(values);

        transform.SetTrainingMode(true);
        transform.Forward(clouds);
        var matrices = transform.LastTransform ?? throw new InvalidOperationException("no transform");
        Assert.Equal(new[] { 3, 3, 3 }, matrices.Shape.ToArray());
        double expected = 0;
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                {
                    double product = 0;
                    for (int k = 0; k < 3; k++) product += matrices[c, i, k] * matrices[c, j, k];
                    expected += Math.Pow((i == j ? 1 : 0) - product, 2) / 3;
                }

        var term = transform.TakeOrthogonalityRegularizer() ?? throw new InvalidOperationException("no regularizer");
        Assert.True(expected > 1e-6);
        Assert.Equal(expected, term.GetFlat(0), 10);
    }

    [Fact(Timeout = 600000)]
    public async Task ItLearnsShapesFromBatchesThroughTheBuilder()
    {
        const int clouds = 192, unseen = 50;
        using var network = Small();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(DataLoaders.FromTensors(Shapes(0, clouds), Classes(clouds)))
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3, MaxIterations = 24, BatchSize = 8 }))
            .BuildAsync();

        var scores = result.Predict(Shapes(10_000, unseen));
        Assert.Equal(new[] { unseen, 2 }, scores.Shape.ToArray());
        int right = Enumerable.Range(0, unseen).Count(c => scores[c, c % 2] > scores[c, 1 - c % 2]);
        Assert.True(right >= unseen * .8, $"{right} of {unseen} new shapes were recognised; guessing gives half.");
    }

    [Fact(Timeout = 120000)]
    public async Task SavedAndCopiedNetworksAnswerTheSame()
    {
        await Task.Yield();
        using var network = Small(dropout: .3);
        var clouds = Shapes(0, 4);
        for (int step = 0; step < 3; step++) network.Train(clouds, Classes(4));
        var expected = network.Predict(clouds).ToArray();

        using var opened = Small(seed: 9, dropout: .3);
        opened.Deserialize(network.Serialize());
        Assert.Equal(expected, opened.Predict(clouds).ToArray());
        using var copy = (NeuralNetworkBase<double>)network.DeepCopy();
        Assert.Equal(expected, copy.Predict(clouds).ToArray());
    }

    [Fact]
    public void ATNetSavedBeforeItsLayersWereNormalizedIsRefused()
    {
        var transform = new TNetLayer<double>(3, 3, new[] { 8 }, new[] { 8 });
        var metadata = transform.GetMetadata().ToDictionary(p => p.Key, p => (object)p.Value);
        string type = DeserializationHelper.GetLayerTypeIdentity(typeof(TNetLayer<>));
        Assert.IsType<TNetLayer<double>>(DeserializationHelper.CreateLayerFromType<double>(type, new[] { 0, 3 }, new[] { 0, 3 }, metadata));

        metadata.Remove(TNetLayer<double>.NormalizedKey);
        var refused = Assert.Throws<NotSupportedException>(() =>
            DeserializationHelper.CreateLayerFromType<double>(type, new[] { 0, 3 }, new[] { 0, 3 }, metadata));
        Assert.Contains("batch normalization", refused.Message);
    }
}
