using System.Runtime.CompilerServices;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.PointCloud.Layers;
using AiDotNet.PointCloud.Models;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.PointCloud;

/// <summary>
/// Verifies 3D batched [B, N, C] forward, training, and AiModelBuilder streaming support
/// for PointNet, PointNetPlusPlus, TNetLayer, PointConvolutionLayer, MaxPoolingLayer,
/// and SetAbstractionLayer while preserving 2D [N, C] parity.
/// </summary>
public class PointNet3DBatchingTests
{
    [Fact]
    public void PointConvolutionLayer_3DBatch_MatchesPerSample2D()
    {
        var layer = new PointConvolutionLayer<double>(3, 8, new ReLUActivation<double>());
        var batch = CreateBatchedPointCloud(batchSize: 3, numPoints: 16, channels: 3, seed: 101);

        var batchedOut = layer.Forward(batch);

        Assert.Equal(new[] { 3, 16, 8 }, batchedOut.Shape.ToArray());
        for (int b = 0; b < 3; b++)
        {
            var single = SliceCloud(batch, b);
            var singleOut = layer.Forward(single);
            AssertSliceMatches2D(batchedOut, b, singleOut, 1e-10);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void MaxPoolingLayer_3DBatch_MatchesPerSample2D(int leadingChannelsDropped)
    {
        int pooledFeatures = 6;
        int totalFeatures = leadingChannelsDropped + pooledFeatures;
        var layer = new MaxPoolingLayer<double>(pooledFeatures, leadingChannelsDropped);
        var batch = CreateBatchedPointCloud(batchSize: 3, numPoints: 12, channels: totalFeatures, seed: 202);

        var batchedOut = layer.Forward(batch);

        Assert.Equal(new[] { 3, pooledFeatures }, batchedOut.Shape.ToArray());
        for (int b = 0; b < 3; b++)
        {
            var single = SliceCloud(batch, b);
            var singleOut = layer.Forward(single);
            Assert.Equal(new[] { 1, pooledFeatures }, singleOut.Shape.ToArray());
            for (int f = 0; f < pooledFeatures; f++)
            {
                Assert.Equal(singleOut[0, f], batchedOut[b, f], precision: 10);
            }
        }
    }

    [Theory]
    [InlineData(3, 3)]
    [InlineData(3, 6)]
    public void TNetLayer_3DBatch_MatchesPerSample2D_AndProducesRegularizer(int transformDim, int numFeatures)
    {
        var tnet = new TNetLayer<double>(
            transformDim: transformDim,
            numFeatures: numFeatures,
            mlpChannels: new[] { 8, 16 },
            fcChannels: new[] { 16 });
        tnet.SetTrainingMode(true);

        var batch = CreateBatchedPointCloud(batchSize: 3, numPoints: 12, channels: numFeatures, seed: 303);

        var batchedOut = tnet.Forward(batch);
        var reg = tnet.TakeOrthogonalityRegularizer();

        Assert.Equal(new[] { 3, 12, numFeatures }, batchedOut.Shape.ToArray());
        Assert.NotNull(reg);
        Assert.Equal(new[] { 1 }, reg.Shape.ToArray());
        Assert.True(!double.IsNaN(reg[0]) && !double.IsInfinity(reg[0]) && reg[0] >= 0.0);

        for (int b = 0; b < 3; b++)
        {
            var single = SliceCloud(batch, b);
            var singleOut = tnet.Forward(single);
            _ = tnet.TakeOrthogonalityRegularizer();
            AssertSliceMatches2D(batchedOut, b, singleOut, 1e-10);
        }
    }

    [Fact]
    public void SetAbstractionLayer_3DBatch_MatchesPerSample2D()
    {
        var sa = new SetAbstractionLayer<double>(
            numPoints: 6,
            searchRadius: 0.8,
            inputChannels: 3,
            mlpDimensions: new[] { 8, 12 },
            neighborSamples: 4);
        var batch = CreateBatchedPointCloud(batchSize: 3, numPoints: 16, channels: 3, seed: 404);

        var batchedOut = sa.Forward(batch);

        Assert.Equal(new[] { 3, 6, 3 + 12 }, batchedOut.Shape.ToArray());
        for (int b = 0; b < 3; b++)
        {
            var single = SliceCloud(batch, b);
            var singleOut = sa.Forward(single);
            AssertSliceMatches2D(batchedOut, b, singleOut, 1e-10);
        }
    }

    [Fact]
    public void PointNet_3DBatch_PredictAndExtractPointFeatures_Match2D()
    {
        var model = new PointNet<double>(new PointNetOptions
        {
            NumClasses = 4,
            InputFeatureDim = 3,
            UseInputTransform = true,
            UseFeatureTransform = true,
            InputMlpChannels = new[] { 8, 8 },
            FeatureMlpChannels = new[] { 8, 16 },
            ClassifierChannels = new[] { 16 },
            InputTransformMlpChannels = new[] { 8, 16 },
            InputTransformFcChannels = new[] { 16 },
            FeatureTransformMlpChannels = new[] { 8, 16 },
            FeatureTransformFcChannels = new[] { 16 },
            UseDropout = false
        });

        var batch = CreateBatchedPointCloud(batchSize: 2, numPoints: 16, channels: 3, seed: 505);
        var batchedPred = model.Predict(batch);
        var batchedPointFeats = model.ExtractPointFeatures(batch);

        Assert.Equal(new[] { 2, 4 }, batchedPred.Shape.ToArray());
        Assert.Equal(new[] { 2, 16, 16 }, batchedPointFeats.Shape.ToArray());

        for (int b = 0; b < 2; b++)
        {
            var single = SliceCloud(batch, b);
            var singlePred = model.Predict(single);
            Assert.Equal(new[] { 1, 4 }, singlePred.Shape.ToArray());
            for (int c = 0; c < 4; c++)
            {
                Assert.Equal(singlePred[0, c], batchedPred[b, c], precision: 9);
            }
        }
    }

    [Fact]
    public void PointNetPlusPlus_3DBatch_PredictAndExtractPointFeatures_Match2D()
    {
        var model = new PointNetPlusPlus<double>(new PointNetPlusPlusOptions
        {
            NumClasses = 4,
            InputFeatureDim = 3,
            SamplingRates = new[] { 8, 4 },
            SearchRadii = new[] { 0.8, 1.2 },
            NeighborSamples = new[] { 4, 4 },
            MlpDimensions = new[] { new[] { 8, 12 }, new[] { 12, 16 } },
            ClassifierChannels = new[] { 16 },
            UseMultiScaleGrouping = false,
            UseDropout = false
        });

        var batch = CreateBatchedPointCloud(batchSize: 2, numPoints: 16, channels: 3, seed: 606);
        var batchedPred = model.Predict(batch);
        var batchedPointFeats = model.ExtractPointFeatures(batch);

        Assert.Equal(new[] { 2, 4 }, batchedPred.Shape.ToArray());
        Assert.Equal(new[] { 2, 4, 16 }, batchedPointFeats.Shape.ToArray());

        for (int b = 0; b < 2; b++)
        {
            var single = SliceCloud(batch, b);
            var singlePred = model.Predict(single);
            Assert.Equal(new[] { 1, 4 }, singlePred.Shape.ToArray());
            for (int c = 0; c < 4; c++)
            {
                Assert.Equal(singlePred[0, c], batchedPred[b, c], precision: 9);
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task PointNet_AiModelBuilder_BuildStreamingSupervisedAsync_TrainsAndPredicts()
    {
        var model = new PointNet<double>(new PointNetOptions
        {
            NumClasses = 3,
            InputFeatureDim = 3,
            UseInputTransform = true,
            UseFeatureTransform = true,
            InputMlpChannels = new[] { 8, 8 },
            FeatureMlpChannels = new[] { 8, 16 },
            ClassifierChannels = new[] { 16 },
            InputTransformMlpChannels = new[] { 8, 16 },
            InputTransformFcChannels = new[] { 16 },
            FeatureTransformMlpChannels = new[] { 8, 16 },
            FeatureTransformFcChannels = new[] { 16 },
            UseDropout = false
        });

        var loader = new PointCloudStreamingLoader(numSamples: 6, numPoints: 12, numClasses: 3, batchSize: 2, seed: 707);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader);

        var result = await builder.BuildAsync();

        Assert.True(loader.BatchesServed > 0);
        var evalBatch = CreateBatchedPointCloud(batchSize: 2, numPoints: 12, channels: 3, seed: 708);
        var preds = result.Predict(evalBatch);
        Assert.Equal(new[] { 2, 3 }, preds.Shape.ToArray());
        foreach (double v in preds.ToArray())
        {
            Assert.True(!double.IsNaN(v) && !double.IsInfinity(v));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task PointNetPlusPlus_AiModelBuilder_BuildStreamingSupervisedAsync_TrainsAndPredicts()
    {
        var model = new PointNetPlusPlus<double>(new PointNetPlusPlusOptions
        {
            NumClasses = 3,
            InputFeatureDim = 3,
            SamplingRates = new[] { 6, 3 },
            SearchRadii = new[] { 0.9, 1.5 },
            NeighborSamples = new[] { 4, 3 },
            MlpDimensions = new[] { new[] { 8, 12 }, new[] { 12, 16 } },
            ClassifierChannels = new[] { 16 },
            UseMultiScaleGrouping = false,
            UseDropout = false
        });

        var loader = new PointCloudStreamingLoader(numSamples: 6, numPoints: 12, numClasses: 3, batchSize: 2, seed: 808);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader);

        var result = await builder.BuildAsync();

        Assert.True(loader.BatchesServed > 0);
        var evalBatch = CreateBatchedPointCloud(batchSize: 2, numPoints: 12, channels: 3, seed: 809);
        var preds = result.Predict(evalBatch);
        Assert.Equal(new[] { 2, 3 }, preds.Shape.ToArray());
        foreach (double v in preds.ToArray())
        {
            Assert.True(!double.IsNaN(v) && !double.IsInfinity(v));
        }
    }

    private static Tensor<double> CreateBatchedPointCloud(int batchSize, int numPoints, int channels, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var data = new double[batchSize * numPoints * channels];
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = rng.NextDouble() * 2.0 - 1.0;
        }

        return new Tensor<double>(data, new[] { batchSize, numPoints, channels });
    }

    private static Tensor<double> SliceCloud(Tensor<double> batch, int batchIndex)
    {
        int numPoints = batch.Shape[1];
        int channels = batch.Shape[2];
        var data = new double[numPoints * channels];
        for (int p = 0; p < numPoints; p++)
        {
            for (int c = 0; c < channels; c++)
            {
                data[p * channels + c] = batch[batchIndex, p, c];
            }
        }

        return new Tensor<double>(data, new[] { numPoints, channels });
    }

    private static void AssertSliceMatches2D(Tensor<double> batched, int batchIndex, Tensor<double> single, double tolerance)
    {
        Assert.Equal(3, batched.Shape.Length);
        Assert.Equal(2, single.Shape.Length);
        Assert.Equal(batched.Shape[1], single.Shape[0]);
        Assert.Equal(batched.Shape[2], single.Shape[1]);
        int rows = single.Shape[0];
        int cols = single.Shape[1];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                Assert.True(
                    Math.Abs(batched[batchIndex, r, c] - single[r, c]) <= tolerance,
                    $"Mismatch at [{batchIndex},{r},{c}]: batched={batched[batchIndex, r, c]}, single={single[r, c]}");
            }
        }
    }

    private sealed class PointCloudStreamingLoader : IStreamingDataLoader<double, Tensor<double>, Tensor<double>>
    {
        private readonly Tensor<double>[] _inputs;
        private readonly Tensor<double>[] _targets;

        public PointCloudStreamingLoader(int numSamples, int numPoints, int numClasses, int batchSize, int seed)
        {
            var rng = RandomHelper.CreateSeededRandom(seed);
            _inputs = new Tensor<double>[numSamples];
            _targets = new Tensor<double>[numSamples];
            for (int i = 0; i < numSamples; i++)
            {
                var pts = new double[numPoints * 3];
                for (int j = 0; j < pts.Length; j++)
                {
                    pts[j] = rng.NextDouble() * 2.0 - 1.0;
                }

                _inputs[i] = new Tensor<double>(pts, new[] { numPoints, 3 });

                var label = new double[numClasses];
                label[i % numClasses] = 1.0;
                _targets[i] = new Tensor<double>(label, new[] { numClasses });
            }

            BatchSize = batchSize;
        }

        public int BatchesServed { get; private set; }
        public string Name => nameof(PointCloudStreamingLoader);
        public string Description => "Streams [N, 3] point clouds in fixed batches for BuildStreamingSupervisedAsync.";
        public bool IsLoaded { get; private set; }
        public int SampleCount => _inputs.Length;
        public int TotalCount => _inputs.Length;
        public int CurrentIndex => 0;
        public int BatchCount => (_inputs.Length + BatchSize - 1) / BatchSize;
        public int CurrentBatchIndex => 0;
        public double Progress => 0.0;
        public int BatchSize { get; set; }
        public int PrefetchCount => 1;
        public int NumWorkers => 1;

        public Task LoadAsync(CancellationToken cancellationToken = default)
        {
            IsLoaded = true;
            return Task.CompletedTask;
        }

        public void Unload() => IsLoaded = false;

        public void Reset()
        {
        }

        public IEnumerable<(Tensor<double>[] Inputs, Tensor<double>[] Outputs)> GetBatches(
            bool shuffle = true,
            bool dropLast = false,
            int? seed = null)
        {
            for (int offset = 0; offset < _inputs.Length; offset += BatchSize)
            {
                int take = Math.Min(BatchSize, _inputs.Length - offset);
                if (dropLast && take < BatchSize)
                {
                    yield break;
                }

                BatchesServed++;
                yield return (_inputs.Skip(offset).Take(take).ToArray(), _targets.Skip(offset).Take(take).ToArray());
            }
        }

        public async IAsyncEnumerable<(Tensor<double>[] Inputs, Tensor<double>[] Outputs)> GetBatchesAsync(
            bool shuffle = true,
            bool dropLast = false,
            int? seed = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            foreach (var batch in GetBatches(shuffle, dropLast, seed))
            {
                cancellationToken.ThrowIfCancellationRequested();
                await Task.Yield();
                yield return batch;
            }
        }
    }
}
