using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

[Collection("InferenceArena")]
public sealed class MedSegDiffV2FacadeTests
{
    private const int Side = 32;
    private const int Area = Side * Side;

    internal static Tensor<double> Images(params int[] offsets) => new(
        offsets.SelectMany(offset => Enumerable.Range(0, 3 * Area)
            .Select(i => 0.5 + 0.45 * Math.Sin(i * 0.17 + offset))).ToArray(),
        new[] { offsets.Length, 3, Side, Side });

    internal static AiModelBuilder<double, Tensor<double>, Tensor<double>> Builder(bool medical,
        DiffusionPredictionType predictionType = DiffusionPredictionType.Epsilon, int steps = 21,
        double highwayDropoutRate = 0.5)
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.ImageSegmentation, inputHeight: Side, inputWidth: Side,
            inputDepth: 3, outputSize: 2) { RandomSeed = 23 };
        NeuralNetworkBase<double> network = medical
            ? new MedSegDiffV2<double>(arch, options: new MedSegDiffV2Options
            {
                PredictionType = predictionType, HighwayDropoutRate = highwayDropoutRate,
                Seed = 23, NumClasses = 2, ModelChannels = 32, ChannelMultipliers = [1, 2],
                AttentionResolutions = [], ResBlocksPerLevel = 1, DiffusionSteps = steps, EnsembleSize = 2
            })
            : new MedSegDiffV2Segmentation<double>(arch, options: new MedSegDiffV2SegmentationOptions
            {
                PredictionType = predictionType, HighwayDropoutRate = highwayDropoutRate,
                Seed = 23, NumClasses = 2, ModelChannels = 32, ChannelMultipliers = [1, 2],
                AttentionResolutions = [], ResBlocksPerLevel = 1, DiffusionSteps = steps, EnsembleSize = 2
            });
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(network);
        return builder;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SeededPredictionIsIndependentOfBatchSizeAndPosition(bool medical)
    {
        using var model = Builder(medical).BuildForInference();
        var expected = model.Predict(Images(3)).ToArray();
        Assert.Equal(2 * Area, expected.Length);
        var other = model.Predict(Images(9)).ToArray();
        var batch = model.Predict(Images(3, 9, 3)).ToArray();
        Assert.Equal(expected.Concat(other).Concat(expected).ToArray(), batch);
        Assert.Equal(expected, model.Predict(Images(3)).ToArray());
    }

    [Theory]
    [InlineData(true, DiffusionPredictionType.Epsilon)]
    [InlineData(false, DiffusionPredictionType.Epsilon)]
    [InlineData(true, DiffusionPredictionType.Sample)]
    [InlineData(false, DiffusionPredictionType.Sample)]
    public async Task TrainingCloneAndRestorePreserveTheSeededMask(bool medical, DiffusionPredictionType predictionType)
    {
        var caller = AiDotNetEngine.Current;
        var image = Images(3);
        double[] initial;
        using (var fresh = Builder(medical, predictionType).BuildForInference())
            initial = fresh.Predict(image).ToArray();

        // The reference output convolution starts at zero. At t=0 a direct clean-mask
        // prediction is therefore zero, while predicting zero noise retains the sampled mask.
        if (predictionType == DiffusionPredictionType.Sample)
            Assert.All(initial, value => Assert.Equal(0.0, value));
        else
            Assert.Contains(initial, value => value > 0);

        using var trained = await Train(Builder(medical, predictionType));
        var expected = trained.Predict(image).ToArray();
        Assert.NotEqual(initial, expected);
        Assert.All(expected, value => Assert.InRange(value, 0.0, 1.0));
        using var copy = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(trained.Clone());
        var saved = trained.Serialize();
        using var restored = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().DeserializeModel(saved);
        // CrowdTrainer also opens an existing result built with the current catalog settings.
        // Saved fits must recover their own target even if that catalog has since changed.
        using var same = Builder(medical, predictionType).BuildForInference();
        same.Deserialize(saved);
        var other = predictionType == DiffusionPredictionType.Sample
            ? DiffusionPredictionType.Epsilon : DiffusionPredictionType.Sample;
        using var changed = Builder(medical, other, steps: 22).BuildForInference();
        changed.Deserialize(saved);
        foreach (var result in new[] { trained, copy, restored, same, changed })
        {
            Assert.Equal(expected, result.Predict(image).ToArray());
            Assert.Equal(expected, result.Predict(Images(9, 3)).ToArray().Skip(2 * Area).ToArray());
            Assert.Same(caller, AiDotNetEngine.Current);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void UnsupportedPredictionTypeIsRejectedBeforeTraining(bool medical)
    {
        var error = Assert.Throws<ArgumentException>(() => Builder(medical, DiffusionPredictionType.VPrediction));
        Assert.Contains("PredictionType", error.Message);
    }

    [Fact]
    public void HighwayDropoutIsIndependentOfResidualDropoutAndValidated()
    {
        var medical = new MedSegDiffV2Options();
        var diffusion = new MedSegDiffV2SegmentationOptions();
        Assert.Equal(0.5, medical.HighwayDropoutRate);
        Assert.Equal(0.5, diffusion.HighwayDropoutRate);
        medical.HighwayDropoutRate = diffusion.HighwayDropoutRate = 0.25;
        Assert.Equal(0.25, new MedSegDiffV2Options(medical).HighwayDropoutRate);
        Assert.Equal(0.25, new MedSegDiffV2SegmentationOptions(diffusion).HighwayDropoutRate);
        Assert.Equal(0, medical.DropRate);
        Assert.Equal(0, diffusion.DropRate);
        foreach (var invalid in new[] { -0.01, 1.0, double.NaN, double.PositiveInfinity })
        foreach (var variant in new[] { true, false })
        {
            var error = Assert.Throws<ArgumentException>(() => Builder(variant, highwayDropoutRate: invalid));
            Assert.Contains("HighwayDropoutRate", error.Message);
        }
    }

    [Fact]
    public void HistoricalOptionsKeepTheOriginalTargetAndChannelDropout()
    {
        var medical = new MedSegDiffV2Options { PredictionType = DiffusionPredictionType.Sample, HighwayDropoutRate = 0 };
        var diffusion = new MedSegDiffV2SegmentationOptions { PredictionType = DiffusionPredictionType.Sample, HighwayDropoutRate = 0 };
        foreach (var options in new IMedSegDiffV2Settings[] { medical, diffusion })
        {
            var upgrade = (AiDotNet.Models.ISavedOptionsUpgrade)options;
            upgrade.UpgradeSaved([nameof(options.PredictionType), nameof(options.HighwayDropoutRate)]);
            Assert.Equal(DiffusionPredictionType.Sample, options.PredictionType);
            Assert.Equal(0, options.HighwayDropoutRate);
            upgrade.UpgradeSaved([nameof(options.PredictionType)]);
            Assert.Equal(DiffusionPredictionType.Sample, options.PredictionType);
            Assert.Equal(0.5, options.HighwayDropoutRate);
            upgrade.UpgradeSaved([nameof(options.ModelChannels)]);
            Assert.Equal(DiffusionPredictionType.Epsilon, options.PredictionType);
        }
    }

    [Theory]
    [InlineData(true, 0.0, 0.5)]
    [InlineData(false, 0.25, 0.0)]
    [InlineData(true, 0.5, 0.25)]
    public async Task HighwayDropoutSurvivesAReceiverWithDifferentSettings(bool medical, double savedRate, double receiverRate)
    {
        const DiffusionPredictionType target = DiffusionPredictionType.Sample;
        var caller = AiDotNetEngine.Current;
        using var input = Images(3, 9);
        using var source = await Train(Builder(medical, target, highwayDropoutRate: savedRate));
        var expected = source.Predict(input).ToArray();
        using (var alternative = await Train(Builder(medical, target, highwayDropoutRate: receiverRate)))
            Assert.NotEqual(expected, alternative.Predict(input).ToArray());
        var saved = source.Serialize();
        using var clone = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(source.Clone());
        using var reopened = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().DeserializeModel(saved);
        using var same = Builder(medical, target, highwayDropoutRate: savedRate).BuildForInference();
        using var changed = Builder(medical, target, highwayDropoutRate: receiverRate).BuildForInference();
        same.Deserialize(saved);
        changed.Deserialize(saved);
        (int? Seed, int? Fallback, int Stream, long? Draws)[] Streams(AiModelResult<double, Tensor<double>, Tensor<double>> result)
        {
            var network = medical
                ? Assert.IsType<MedSegDiffV2<double>>(result.Model).Network
                : Assert.IsType<MedSegDiffV2Segmentation<double>>(result.Model).Network;
            var actual = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(result.Model).LayersReadOnly;
            Assert.Equal(savedRate, network.Configuration.HighwayDropoutRate);
            return network.HighwayContext.SelectMany(level => level).Select(block =>
            {
                var channel = block.ChannelDrop;
                Assert.NotNull(channel);
                Assert.Contains(actual, layer => ReferenceEquals(layer, channel));
                Assert.Equal(savedRate.ToString("R", System.Globalization.CultureInfo.InvariantCulture), channel.GetMetadata()["DropoutRate"]);
                return (channel.RandomSeed, channel.StochasticFallbackSeed, channel.StochasticStream, channel.StochasticDrawCounter);
            }).ToArray();
        }
        Assert.Equal(Streams(same), Streams(changed));
        foreach (var model in new[] { clone, reopened, same, changed })
            Assert.Equal(expected, model.Predict(input).ToArray());

        // Dropout is disabled for prediction. Resume a step to detect a stale dropout layer.
        var labels = new double[4 * Area];
        for (int row = 0; row < 2; row++)
        for (int i = 0; i < Area; i++)
            labels[row * 2 * Area + i + (i % Side > 10 + row ? Area : 0)] = 1;
        using var masks = new Tensor<double>(labels, new[] { 2, 2, Side, Side });
        same.FineTune(input, masks, epochs: 1);
        changed.FineTune(input, masks, epochs: 1);
        Assert.Equal(Streams(same), Streams(changed));
        var next = same.Predict(input).ToArray();
        Assert.NotEqual(expected, next);
        Assert.Equal(next, changed.Predict(input).ToArray());
        Assert.Same(caller, AiDotNetEngine.Current);
    }

    internal static async Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Train(
        AiModelBuilder<double, Tensor<double>, Tensor<double>> builder)
    {
        var batches = DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(2, (row, token) =>
        {
            var pixels = new Tensor<double>(Images(row).ToArray(), new[] { 3, Side, Side });
            var mask = new double[2 * Area];
            for (int i = 0; i < Area; i++)
                mask[i + (i % Side > 8 + row ? Area : 0)] = 1;
            return Task.FromResult((pixels, new Tensor<double>(mask, new[] { 2, Side, Side })));
        }, 2);
        return await builder
            .ConfigureDataLoader(batches, new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
            {
                MaxSteps = 1, Seed = 23
            })
            .BuildAsync();
    }
}

[Collection("EngineCurrentGlobalState")]
[Trait("Category", "GPU")]
public sealed class MedSegDiffV2DeviceTests
{
    [Theory]
    [InlineData(DiffusionPredictionType.Epsilon)]
    [InlineData(DiffusionPredictionType.Sample)]
    public async Task SeededPredictionKeepsTheSelectedCudaDeviceAndRestoresTheCaller(DiffusionPredictionType predictionType)
    {
        var previous = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            var caller = new CpuEngine();
            using var context = AiDotNetEngine.UseInCurrentContext(caller);
            var device = new GpuAccelerationConfig
            {
                DeviceIndex = 0, DeviceType = GpuDeviceType.CUDA, UsageLevel = GpuUsageLevel.AlwaysGpu
            };
            var builder = MedSegDiffV2FacadeTests.Builder(true, predictionType);
            builder.ConfigureGpuAcceleration(device);
            using var trained = await MedSegDiffV2FacadeTests.Train(builder);
            var input = MedSegDiffV2FacadeTests.Images(3);
            var expected = trained.Predict(input).ToArray();
            Assert.All(expected, value => Assert.InRange(value, 0.0, 1.0));
            using var copy = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(trained.Clone());
            var loader = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
            loader.ConfigureGpuAcceleration(device);
            using var restored = loader.DeserializeModel(trained.Serialize());
            foreach (var result in new[] { trained, copy, restored })
            {
                Assert.Same(caller, AiDotNetEngine.Current);
                using (result.EnterModelEngine()) Assert.Equal(0, GpuDeviceSelection.CurrentCudaDeviceOrdinal());
                Assert.Equal(expected, result.Predict(input).ToArray());
                Assert.Same(caller, AiDotNetEngine.Current);
            }
        }
        finally
        {
            AiDotNetEngine.CancelDeferredGpuAutoDetection();
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", previous);
        }
    }
}

[Collection("InferenceArena")]
public sealed class MedSegDiffV2ArenaTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CompiledDenoiserMatchesEagerAcrossStepsAndEnsembleMembers(bool medical)
    {
        NeuralNetworkBase<double> Network()
        {
            var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                NetworkComplexity.Deep, inputSize: 0, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1);
            return medical
                ? new MedSegDiffV2<double>(arch, options: new MedSegDiffV2Options
                {
                    Seed = 23, NumClasses = 1, ModelChannels = 32, ChannelMultipliers = [1, 2],
                    ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 2
                })
                : new MedSegDiffV2Segmentation<double>(arch, options: new MedSegDiffV2SegmentationOptions
                {
                    Seed = 23, NumClasses = 1, ModelChannels = 32, ChannelMultipliers = [1, 2],
                    ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 2
                });
        }

        var image = new Tensor<double>(Enumerable.Range(0, 3 * 32 * 32).Select(i => Math.Sin(i * 0.13)).ToArray(),
            new[] { 1, 3, 32, 32 });
        var model = Network();
        using var eager = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureJitCompilation(new AiDotNet.Configuration.JitCompilationConfig { Enabled = false })
            .BuildForInference();
        var expected = eager.Predict(image).ToArray();
        using var compiled = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Network())
            .ConfigureJitCompilation(new AiDotNet.Configuration.JitCompilationConfig { Enabled = true, ThrowOnFailure = true })
            .BuildForInference();
        Assert.Equal(expected, compiled.Predict(image).ToArray());
    }

    [Fact]
    public void TwoReverseChainsMatchWithoutScratchReuseAndDoNotAlias()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Deep, inputSize: 0, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1);
        var options = new MedSegDiffV2SegmentationOptions
        {
            Seed = 23, NumClasses = 1, ModelChannels = 32, ChannelMultipliers = [1, 2],
            ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 2
        };
        var image = new Tensor<double>(Enumerable.Range(0, 3 * 32 * 32).Select(i => Math.Sin(i * 0.13)).ToArray(),
            new[] { 1, 3, 32, 32 });
        var input = image.ToArray();
        using var fit = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new MedSegDiffV2Segmentation<double>(arch, options: options))
            .BuildForInference();
        bool enabled = InferenceArenaSettings.Enabled;
        bool recycle = InferenceArenaSettings.RecycleLayerScratch;
        bool diffusion = InferenceArenaSettings.DiffusionDenoiseEnabled;
        try
        {
            InferenceArenaSettings.Enabled = true;
            InferenceArenaSettings.RecycleLayerScratch = true;
            InferenceArenaSettings.DiffusionDenoiseEnabled = true;
            var recycled = fit.Predict(image);
            var snapshot = recycled.ToArray();
            Assert.All(snapshot, v => Assert.InRange(v, 0.0, 1.0));
            Assert.Equal(snapshot, fit.Predict(image).ToArray());
            InferenceArenaSettings.Enabled = false;
            Assert.Equal(snapshot, fit.Predict(image).ToArray());
            Assert.Equal(snapshot, recycled.ToArray());
            Assert.Equal(input, image.ToArray());
        }
        finally
        {
            InferenceArenaSettings.DiffusionDenoiseEnabled = diffusion;
            InferenceArenaSettings.RecycleLayerScratch = recycle;
            InferenceArenaSettings.Enabled = enabled;
        }
    }
}
