using AiDotNet.Data.Loaders;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.PointCloud.Layers;
using AiDotNet.PointCloud.Models;
using Xunit;
using static AiDotNet.Tests.UnitTests.PointCloud.TurnedShapes;

namespace AiDotNet.Tests.UnitTests.PointCloud;

/// <summary>DGCNN on batches of clouds, <c>[clouds, points, 3]</c>, and with the layers its paper has behind the edge convolutions.</summary>
public class DGCNNBatchTests
{
    private static DGCNN<double> Small(int seed = 5, double dropout = 0) => new(new DGCNNOptions
    {
        NumClasses = 2, KnnK = 8, EdgeConvChannels = new[] { 16, 16 }, ClassifierChannels = new[] { 16 },
        UseDropout = dropout > 0, DropoutRate = dropout, Seed = seed
    });

    [Fact]
    public void TheLayersAreThePapers()
    {
        using var network = new DGCNN<double>(new DGCNNOptions { NumClasses = 4 });
        Assert.Equal(4, network.Layers.TakeWhile(l => l is EdgeConvLayer<double>).Count());
        // The shared layer behind them, and the two hidden layers of the head.
        Assert.Equal(new[] { 1024, 512, 256 }, network.Layers.OfType<BatchNormalizationLayer<double>>().Select(n => n.GetInputShape()[0]));
        Assert.IsType<PointConvolutionLayer<double>>(network.Layers[4]);
        Assert.IsType<DenseLayer<double>>(network.Layers[^1]);
        // Maximum and average of every channel.
        Assert.Equal(2048, network.ExtractGlobalFeatures(One(Shapes(0, 1), 0)).Length);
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

    /// <summary>A network saved before the shared layer pools the maximum alone, right behind the edge convolutions.</summary>
    [Fact]
    public void ANetworkSavedWithoutTheSharedLayerStillAnswersAsItDid()
    {
        using var network = Small();
        var edges = network.Layers.TakeWhile(l => l is EdgeConvLayer<double>).ToArray();
        ILayer<double>[] older =
        [
            .. edges, new AiDotNet.PointCloud.Layers.MaxPoolingLayer<double>(32), new DenseLayer<double>(2)
        ];
        network.Layers.Clear();
        network.Layers.AddRange(older);
        var cloud = One(Shapes(0, 1), 0);
        var expected = network.Predict(cloud).ToArray();
        Assert.Equal(32, network.ExtractGlobalFeatures(cloud).Length);

        using var opened = Small(seed: 9);
        opened.Deserialize(network.Serialize());
        Assert.Equal(older.Length, opened.Layers.Count);
        Assert.Equal(expected, opened.Predict(cloud).ToArray());
    }
}
