using AiDotNet.Data.Loaders;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.PointCloud.Layers;
using AiDotNet.PointCloud.Models;
using Xunit;

namespace AiDotNet.Tests.UnitTests.PointCloud;

/// <summary>PointNet on batches of clouds, <c>[clouds, points, 3]</c>, and with the batch normalization of its paper.</summary>
public class PointNetBatchTests
{
    private const int Points = 96;

    private static PointNet<double> Small(int seed = 5, double dropout = 0) => new(new PointNetOptions
    {
        NumClasses = 2, InputMlpChannels = new[] { 16, 16 }, FeatureMlpChannels = new[] { 16, 64 }, ClassifierChannels = new[] { 32 },
        InputTransformMlpChannels = new[] { 16, 32 }, InputTransformFcChannels = new[] { 16 },
        FeatureTransformMlpChannels = new[] { 16, 32 }, FeatureTransformFcChannels = new[] { 16 },
        UseDropout = dropout > 0, DropoutRate = dropout, Seed = seed
    });

    /// <summary>Points on a ball (even rows) or a cube (odd rows), each turned another way and scaled to the unit ball.</summary>
    private static Tensor<double> Shapes(int first, int count)
    {
        var clouds = new Tensor<double>(new[] { count, Points, 3 });
        for (int c = 0; c < count; c++)
        {
            var random = RandomHelper.CreateSeededRandom(first + c);
            double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            // A random unit quaternion is a random rotation.
            var q = new[] { Normal(), Normal(), Normal(), Normal() };
            double size = Math.Sqrt(q.Sum(v => v * v));
            double w = q[0] / size, x = q[1] / size, y = q[2] / size, z = q[3] / size;
            var turn = new[,]
            {
                { 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w) },
                { 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w) },
                { 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y) },
            };
            double reach = (first + c) % 2 == 0 ? 1 : Math.Sqrt(3);
            for (int p = 0; p < Points; p++)
            {
                double[] at;
                if ((first + c) % 2 == 0)
                {
                    at = new[] { Normal(), Normal(), Normal() };
                    double length = Math.Sqrt(at.Sum(v => v * v));
                    at = at.Select(v => v / length).ToArray();
                }
                else
                {
                    at = new[] { 2 * random.NextDouble() - 1, 2 * random.NextDouble() - 1, 2 * random.NextDouble() - 1 };
                    at[random.Next(3)] = random.Next(2) * 2 - 1;
                }

                for (int d = 0; d < 3; d++) clouds[c, p, d] = (at[0] * turn[d, 0] + at[1] * turn[d, 1] + at[2] * turn[d, 2]) / reach;
            }
        }

        return clouds;
    }

    private static Tensor<double> Classes(int count, int? changed = null)
    {
        var target = new Tensor<double>(new[] { count, 2 });
        for (int c = 0; c < count; c++) target[c, c == changed ? 1 - c % 2 : c % 2] = 1;
        return target;
    }

    private static Tensor<double> One(Tensor<double> clouds, int index)
    {
        var one = new Tensor<double>(new[] { Points, 3 });
        for (int p = 0; p < Points; p++)
            for (int d = 0; d < 3; d++) one[p, d] = clouds[index, p, d];
        return one;
    }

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
