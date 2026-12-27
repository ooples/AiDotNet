using AiDotNet.Data.Loaders;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.PointCloud.Models;
using Xunit;
using static AiDotNet.Tests.UnitTests.PointCloud.TurnedShapes;

namespace AiDotNet.Tests.UnitTests.PointCloud;

/// <summary>PointNet++ on batches of clouds, <c>[clouds, points, 3]</c>, and with the batch normalization of its paper.</summary>
public class PointNetPlusPlusBatchTests
{
    private static PointNetPlusPlus<double> Small(int seed = 5, double dropout = 0, bool severalScales = false) => new(new PointNetPlusPlusOptions
    {
        NumClasses = 2, SamplingRates = new[] { 16, 1 }, SearchRadii = new[] { .8, 4.0 }, NeighborSamples = new[] { 48, 16 },
        MlpDimensions = new[] { new[] { 32, 64 }, new[] { 64, 64 } }, ClassifierChannels = new[] { 32 },
        UseMultiScaleGrouping = severalScales, UseDropout = dropout > 0, DropoutRate = dropout, Seed = seed
    });

    [Fact]
    public void EveryLayerButTheLastIsNormalized_AndTheLossTakesTheChancesOfTheHead()
    {
        using var network = Small();
        foreach (var level in network.Layers.OfType<SetAbstractionLayer<double>>())
            Assert.Equal(2, level.GetSubLayers().OfType<BatchNormalizationLayer<double>>().Count());
        Assert.Single(network.Layers.OfType<BatchNormalizationLayer<double>>());
        Assert.IsType<CategoricalCrossEntropyLoss<double>>(network.DefaultLossFunction);
        var chances = network.Predict(Shapes(0, 3));
        for (int c = 0; c < 3; c++) Assert.Equal(1, chances[c, 0] + chances[c, 1], 9);
    }

    /// <summary>Several scales find their neighbors only in their own cloud too.</summary>
    [Fact]
    public void WithSeveralScalesACloudGetsTheSameAnswerAloneAndInABatch()
    {
        using var network = Small(severalScales: true);
        var clouds = Shapes(0, 3);
        var together = network.Predict(clouds);
        for (int c = 0; c < 3; c++)
        {
            var alone = network.Predict(One(clouds, c));
            for (int k = 0; k < 2; k++) Assert.Equal(alone[0, k], together[c, k], 9);
        }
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
        Assert.Equal(new[] { Points, 2 }, network.SegmentPointCloud(One(clouds, 0)).Shape.ToArray());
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

    [Fact(Timeout = 600000)]
    public async Task ItLearnsShapesFromBatchesThroughTheBuilder()
    {
        const int clouds = 96, unseen = 50;
        using var network = Small();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(DataLoaders.FromTensors(Shapes(0, clouds), Classes(clouds)))
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3, MaxIterations = 12, BatchSize = 8 }))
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

    /// <summary>What a point gets its class from is read from the opened layers, not from those the constructor made.</summary>
    [Fact]
    public void AnOpenedNetworkAlsoAnswersTheSameForEveryPoint()
    {
        using var network = Small();
        var cloud = One(Shapes(0, 1), 0);
        network.Predict(cloud);
        using var opened = Small(seed: 9);
        opened.Deserialize(network.Serialize());
        Assert.Equal(network.SegmentPointCloud(cloud).ToArray(), opened.SegmentPointCloud(cloud).ToArray());
        Assert.Equal(network.ExtractPointFeatures(cloud).ToArray(), opened.ExtractPointFeatures(cloud).ToArray());
    }

    /// <summary>A level saved before it was normalized is refused; its values would land in the wrong layers.</summary>
    [Fact]
    public void ALevelSavedWithoutNormalizationIsRefused()
    {
        var level = new SetAbstractionLayer<double>(8, .5, 3, new[] { 4 }, 4);
        var saved = level.GetMetadata().ToDictionary(m => m.Key, m => (object)m.Value);
        Assert.True(saved.Remove("SA_BatchNormalization"));
        var error = Assert.ThrowsAny<Exception>(() => DeserializationHelper.CreateLayerFromType<double>(
            DeserializationHelper.GetLayerTypeIdentity(typeof(SetAbstractionLayer<>)), level.GetInputShape(), level.GetOutputShape(), saved));
        Assert.Contains("Train and save the model again", error.ToString());
    }
}
