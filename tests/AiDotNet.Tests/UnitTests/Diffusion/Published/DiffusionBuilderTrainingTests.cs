using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Published;

/// <summary>
/// Diffusion models trained through AiModelBuilder, in memory and from a stream: the configured optimizer and batch size are the
/// ones that train.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class DiffusionBuilderTrainingTests
{
    private const int Samples = 4;

    private static StableDiffusion15Model<double> Model(AdamOptimizer<double, Tensor<double>, Tensor<double>>? own = null) => new(
        options: new DiffusionModelOptions<double> { Seed = 5, OptimizerFactory = own is null ? null : () => own },
        unet: new UNetNoisePredictor<double>(
            inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: [1, 2], numResBlocks: 1,
            attentionResolutions: [1], contextDim: 0, numHeads: 2, inputHeight: 8, seed: 42),
        vae: new StandardVAE<double>(
            inputChannels: 3, latentChannels: 4, baseChannels: 32, channelMultipliers: [1, 2], numResBlocksPerLevel: 1, seed: 42),
        seed: 42)
    {
        TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent,
    };

    private static Tensor<double> Latents(params int[] rows)
    {
        var all = StableDiffusionReference.Tensor("latents", Samples, 4, 8, 8).ToArray();
        int width = all.Length / Samples;
        return new Tensor<double>(rows.SelectMany(row => all.Skip(row * width).Take(width)).ToArray(), new[] { rows.Length, 4, 8, 8 });
    }

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam(
        double learningRate = 1e-3, int batchSize = Samples, int epochs = 1, double beta1 = 0.9, ILearningRateScheduler? scheduler = null) =>
        new(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = learningRate, BatchSize = batchSize, MaxIterations = epochs, Beta1 = beta1, UseEarlyStopping = false,
            LearningRateScheduler = scheduler,
        });

    private static IStreamingDataLoader<double, Tensor<double>, Tensor<double>> Stream(int batchSize) =>
        DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(
            Samples,
            (index, _) =>
            {
                var latent = Latents(index);
                var sample = new Tensor<double>(latent.ToArray(), new[] { 4, 8, 8 });
                return Task.FromResult((sample, sample));
            },
            batchSize);

    private static async Task<StableDiffusion15Model<double>> Build(
        AdamOptimizer<double, Tensor<double>, Tensor<double>> optimizer, bool streaming, int streamBatch = Samples)
    {
        var model = Model();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).ConfigureOptimizer(optimizer);
        if (streaming) builder.ConfigureDataLoader(Stream(streamBatch));
        else builder.ConfigureDataLoader(DataLoaders.FromTensors(Latents(0, 1, 2, 3), Latents(0, 1, 2, 3)));
        await builder.BuildAsync();
        return model;
    }

    private static double[] Weights(StableDiffusion15Model<double> model) => model.NoisePredictor.GetParameters().ToArray();

    private static double Distance(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
    }

    private static int Steps(StableDiffusion15Model<double> model) => model.FusedTrainingStepCount + model.EagerTrainingStepCount;

    [Theory(Timeout = 600000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task OneBuilderStep_IsOneDirectStep(bool compile)
    {
        await Task.Yield();
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            var built = await Build(Adam(), streaming: false);

            // The builder shuffles with this seed; the timesteps and noise go to the rows in their order.
            var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
            var batch = Latents(Enumerable.Range(0, Samples).OrderBy(_ => random.Next()).ToArray());
            var direct = Model();
            direct.UseTrainingOptimizer(Adam());
            direct.Train(batch, batch);

            Assert.Equal((direct.FusedTrainingStepCount, direct.EagerTrainingStepCount), (built.FusedTrainingStepCount, built.EagerTrainingStepCount));
            Assert.Equal(1, Steps(built));
            Assert.Equal(Weights(direct), Weights(built));
            Assert.True(Distance(Weights(Model()), Weights(built)) > 1e-6, "the step changed nothing");
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    [Fact(Timeout = 600000)]
    public async Task OneStreamedStep_IsOneDirectStep()
    {
        await Task.Yield();
        // One sample, so the stream's own shuffle cannot change the order.
        var sample = Latents(2);
        var model = Model();
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(Adam())
            .ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(
                1,
                (_, _) =>
                {
                    var row = new Tensor<double>(sample.ToArray(), new[] { 4, 8, 8 });
                    return Task.FromResult((row, row));
                },
                batchSize: 1))
            .BuildAsync();

        var direct = Model();
        direct.UseTrainingOptimizer(Adam());
        direct.Train(sample, sample);
        Assert.Equal(1, Steps(model));
        Assert.Equal(Weights(direct), Weights(model));
    }

    [Theory(Timeout = 600000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task BatchSize_SetsTheNumberOfUpdates(bool streaming)
    {
        await Task.Yield();
        var whole = await Build(Adam(batchSize: Samples), streaming, streamBatch: Samples);
        var halves = await Build(Adam(batchSize: 2), streaming, streamBatch: 2);
        var uneven = await Build(Adam(batchSize: 3), streaming, streamBatch: 3);
        Assert.Equal((1, 2, 2), (Steps(whole), Steps(halves), Steps(uneven)));
        Assert.True(Distance(Weights(whole), Weights(halves)) > 1e-6);
    }

    [Fact(Timeout = 600000)]
    public async Task TheModelsOwnOptimizer_SetsBatchesAndEpochsWithoutAConfiguredOne()
    {
        await Task.Yield();
        var model = Model(own: Adam(batchSize: 2, epochs: 3));
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(DataLoaders.FromTensors(Latents(0, 1, 2, 3), Latents(0, 1, 2, 3)))
            .BuildAsync();
        var configured = await Build(Adam(batchSize: 2, epochs: 3), streaming: false);
        Assert.Equal(6, Steps(model));
        Assert.Equal(Weights(configured), Weights(model));
    }

    [Theory(Timeout = 600000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task LearningRateAndBetas_ReachTheUpdate(bool streaming)
    {
        await Task.Yield();
        var start = Weights(Model());
        double small = Distance(start, Weights(await Build(Adam(learningRate: 1e-4), streaming)));
        double large = Distance(start, Weights(await Build(Adam(learningRate: 1e-2), streaming)));
        // Adam's first update has the size of the learning rate.
        Assert.InRange(small, 0.9e-4, 1.1e-4);
        Assert.InRange(large, 0.9e-2, 1.1e-2);

        var usual = Weights(await Build(Adam(epochs: 3), streaming));
        var other = Weights(await Build(Adam(epochs: 3, beta1: 0.5), streaming));
        Assert.True(Distance(usual, other) > 1e-6, "beta1 made no difference");
    }

    [Theory(Timeout = 600000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AnEpochSchedule_Advances(bool streaming)
    {
        await Task.Yield();
        var optimizer = Adam(epochs: 2, scheduler: new StepLRScheduler(1e-3, stepSize: 1, gamma: 0.1));
        await Build(optimizer, streaming);
        Assert.Equal(1e-5, optimizer.GetCurrentLearningRate(), 12);
    }

    [Theory(Timeout = 600000)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task EarlyStopping_AppliesOnlyWhenChosen(bool streaming, bool validation)
    {
        await Task.Yield();
        async Task<(int Steps, bool Stopped)> Train(bool? stop)
        {
            var model = Model();
            // No loss improves by this much, so the first epoch stays the best.
            var options = new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1e-3, BatchSize = Samples, MaxIterations = 6, EarlyStoppingPatience = 2, EarlyStoppingMinDelta = 1e6,
            };
            if (stop is { } chosen) options.UseEarlyStopping = chosen;
            var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, options));
            if (!streaming) builder.ConfigureDataLoader(DataLoaders.FromTensors(Latents(0, 1, 2, 3), Latents(0, 1, 2, 3)));
            else if (!validation) builder.ConfigureDataLoader(Stream(Samples));
            else
                builder.ConfigureDataLoader(Stream(Samples), new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
                {
                    ValidationLoader = Stream(2), ValidateEveryNSteps = 1,
                });
            var result = await builder.BuildAsync();
            return (Steps(model), result.EarlyStopTriggered);
        }
        Assert.Equal((6, false), await Train(stop: null));
        Assert.Equal((3, true), await Train(stop: true));
        Assert.Equal((6, false), await Train(stop: false));
    }

    [Fact(Timeout = 600000)]
    public async Task Evaluation_RepeatsItsNoiseAndLeavesTrainingAlone()
    {
        await Task.Yield();
        var data = Latents(0, 1, 2, 3);
        var plain = Model();
        plain.Train(data, data);
        plain.Train(data, data);

        var evaluated = Model();
        evaluated.Train(data, data);
        double first = evaluated.EvaluateDenoisingLoss(data, data, seed: 7);
        Assert.Equal(first, evaluated.EvaluateDenoisingLoss(data, data, seed: 7));
        Assert.NotEqual(first, evaluated.EvaluateDenoisingLoss(data, data, seed: 8));
        evaluated.Train(data, data);
        Assert.NotEqual(first, evaluated.EvaluateDenoisingLoss(data, data, seed: 7));
        Assert.Equal(Weights(plain), Weights(evaluated));
    }

    private sealed class MetricRecorder : AiDotNet.TrainingMonitoring.TrainingMonitor<double>
    {
        public List<double> Validation { get; } = new();

        public override void LogMetric(string sessionId, string metricName, double value, int step, DateTime? timestamp = null)
        {
            if (metricName == "validation_loss") Validation.Add(value);
            base.LogMetric(sessionId, metricName, value, step, timestamp);
        }

        public override List<string> CheckForIssues(string sessionId) => new();
    }

    [Fact(Timeout = 600000)]
    public async Task ValidationWhileTraining_AsksForTheSamePredictionsEveryTime()
    {
        await Task.Yield();
        var monitor = new MetricRecorder();
        // A step this small changes no weight, so only other noise could change the validation loss.
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Model())
            .ConfigureOptimizer(Adam(learningRate: 1e-300, epochs: 3))
            .ConfigureTrainingMonitor(monitor)
            .ConfigureDataLoader(Stream(Samples), new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
            {
                ValidationLoader = Stream(2), ValidateEveryNSteps = 1,
            })
            .BuildAsync();
        Assert.True(monitor.Validation.Count >= 3);
        Assert.All(monitor.Validation, loss => Assert.Equal(monitor.Validation[0], loss));
        Assert.True(monitor.Validation[0] > 0);
    }

    private sealed class StopAfter : ITrainingCallback<double>
    {
        private readonly int _epochs;

        public StopAfter(int epochs) => _epochs = epochs;

        public List<double> Losses { get; } = new();

        public bool Ended { get; private set; }

        public void OnTrainBegin(TrainingProgress<double> progress) { }

        public bool OnEpochEnd(TrainingProgress<double> progress)
        {
            Losses.Add(progress.Loss);
            return Losses.Count < _epochs;
        }

        public void OnTrainEnd(TrainingProgress<double> progress) => Ended = true;
    }

    [Fact(Timeout = 600000)]
    public async Task ACallback_SeesEveryEpochAndCanStop()
    {
        await Task.Yield();
        var model = Model();
        var callback = new StopAfter(2);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(Adam(epochs: 5))
            .ConfigureTrainingCallback(callback)
            .ConfigureDataLoader(DataLoaders.FromTensors(Latents(0, 1, 2, 3), Latents(0, 1, 2, 3)))
            .BuildAsync();
        Assert.Equal(2, Steps(model));
        Assert.True(callback.Ended);
        Assert.True(result.EarlyStopTriggered);
        Assert.Equal(model.GetLastLoss(), callback.Losses[1]);
    }

    [Fact(Timeout = 600000)]
    public async Task Captions_ReachTheModelFromAStream()
    {
        await Task.Yield();
        using var reference = new StableDiffusionReference();
        var source = reference.Checkpoint();
        async Task<double[]> Train(string caption)
        {
            var model = new StableDiffusion15Model<double>(options: new StableDiffusion15Options<double>
            {
                Pretrained = source, UnconditionalProbability = 0, Seed = 5,
            });
            var ids = (model.Conditioner ?? throw new InvalidOperationException()).Tokenize(caption);
            var image = StableDiffusionReference.Tensor("image", 3, 16, 16);
            await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(Adam())
                .ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(
                    2, (_, _) => Task.FromResult((new Tensor<double>(ids.ToArray(), new[] { ids.Length }), image)), batchSize: 2))
                .BuildAsync();
            Assert.Equal(1, Steps(model));
            return Weights(model);
        }
        Assert.True(Distance(await Train("a cat"), await Train("a dog")) > 1e-9, "the caption made no difference");
    }

    [Fact]
    public async Task AnOptimizerWithoutGradients_IsRefused()
    {
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Model())
            .ConfigureOptimizer(new NormalOptimizer<double, Tensor<double>, Tensor<double>>(null))
            .ConfigureDataLoader(DataLoaders.FromTensors(Latents(0, 1), Latents(0, 1)));
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => builder.BuildAsync());
        Assert.Contains("NormalOptimizer", error.Message);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SeveralRanks_AreRefused(bool streaming)
    {
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Model())
            .ConfigureOptimizer(Adam())
            .ConfigureDistributedTraining(new AiDotNet.DistributedTraining.InMemoryCommunicationBackend<double>(
                rank: 0, worldSize: 2, environmentId: Guid.NewGuid().ToString()));
        if (streaming) builder.ConfigureDataLoader(Stream(2));
        else builder.ConfigureDataLoader(DataLoaders.FromTensors(Latents(0, 1), Latents(0, 1)));
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => builder.BuildAsync());
        Assert.Contains("several ranks", error.Message);
    }

    [Fact]
    public async Task AccumulationOverAStream_IsRefused()
    {
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Model())
            .ConfigureOptimizer(Adam())
            .ConfigureDataLoader(Stream(2), new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>> { GradientAccumulationSteps = 2 });
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => builder.BuildAsync());
        Assert.Contains(nameof(StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>.GradientAccumulationSteps), error.Message);
    }
}
