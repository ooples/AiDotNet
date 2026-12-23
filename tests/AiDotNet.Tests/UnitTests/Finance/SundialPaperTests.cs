using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.Finance.DecoderReference;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Sundial (Liu et al. 2025) against the authors' released code (tools/reference-data/sundial_reference.py): the decoder, the
/// sampled paths, the continuation past the trained length and the flow loss with one training step. Then its distribution,
/// training through the model and the builder, and persistence.
/// </summary>
public class SundialPaperTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int context, int horizon) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: context, outputSize: horizon);

    private static Sundial<double> Reference() => new(Architecture(64, 12), new SundialOptions<double>
    {
        ContextLength = 64, ForecastHorizon = 12, PatchLength = 4, PredictionLength = 8, HiddenDimension = 8,
        IntermediateSize = 12, NumLayers = 2, NumHeads = 2, FlowLossDepth = 2, NumSamples = 3, NumSamplingSteps = 4,
        FlowBatchMultiplier = 2, DropoutRate = 0.0, Seed = 1,
    });

    private static SundialOptions<double> Small(int context = 32, int horizon = 4) => new()
    {
        ContextLength = context, ForecastHorizon = horizon, PatchLength = 4, PredictionLength = 4, HiddenDimension = 16,
        IntermediateSize = 32, NumLayers = 1, NumHeads = 2, FlowLossDepth = 1, NumSamples = 5, NumSamplingSteps = 4,
        DropoutRate = 0.0, Seed = 7,
    };

    private static AdamWOptimizer<double, Tensor<double>, Tensor<double>> Adam(double rate, int epochs = 1, int batch = 16) =>
        new(null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = rate, MaxIterations = epochs, BatchSize = batch,
        });

    private static Tensor<double> Waves(int rows, int length, int start = 0)
    {
        var values = Enumerable.Range(0, rows * length)
            .Select(i => 10.0 * (i / length + 1) + Math.Sin(0.5 * (start + i % length) + i / length)).ToArray();
        return DecoderReference.Tensor(values, rows, length);
    }

    [Fact(Timeout = 120000)]
    public async Task StatesAndPaths_MatchTheReleasedCode()
    {
        await Task.Yield();
        var f = Fixture("sundial_reference.json");
        var model = Reference();
        Load(model.Layers, f.GetProperty("parameters"));

        // Two series of 14 values: the first patch holds two fillers, whose mask is 0.
        var context = Values(f.GetProperty("context"));
        var patches = new Tensor<double>(new[] { 2, 4, 8 });
        for (int row = 0; row < 2; row++)
        for (int i = 0; i < 14; i++)
        {
            int slot = i + 2;
            patches[row, slot / 4, slot % 4] = context[row * 14 + i];
            patches[row, slot / 4, 4 + slot % 4] = 1.0;
        }

        Close(f.GetProperty("hidden"), model.Encode(patches), "states");
        Close(f.GetProperty("paths"), model.SamplePaths(
            DecoderReference.Tensor(context, 2, 14), DecoderReference.Tensor(f.GetProperty("noise")[0], 3, 8)), "paths");
    }

    [Fact(Timeout = 120000)]
    public async Task ForecastPastTheTrainedLength_MatchesTheReleasedGenerate()
    {
        await Task.Yield();
        var f = Fixture("sundial_reference.json");
        var model = Reference();
        Load(model.Layers, f.GetProperty("parameters"));
        int round = 0;
        var forecast = model.Sample(DecoderReference.Tensor(f.GetProperty("history"), 2, 12), 12, null,
            () => DecoderReference.Tensor(f.GetProperty("noise")[round++], 3, 8));
        Assert.Equal(2, round);
        Assert.Equal(new[] { 2, 12 }, forecast.Shape.ToArray());
        Close(f.GetProperty("forecast"), forecast, "forecast");
    }

    [Fact(Timeout = 120000)]
    public async Task FlowLoss_AndOneSgdStep_MatchTheReleasedCode()
    {
        await Task.Yield();
        var f = Fixture("sundial_reference.json");
        var model = Reference();
        Load(model.Layers, f.GetProperty("parameters"));
        // 2 draws of 2 series of 4 tokens.
        var data = model.FlowBatch(
            DecoderReference.Tensor(f.GetProperty("history"), 2, 12), DecoderReference.Tensor(f.GetProperty("target"), 2, 8),
            DecoderReference.Tensor(f.GetProperty("flow_noise"), 16, 8), DecoderReference.Tensor(f.GetProperty("flow_time"), 16, 1));
        var (before, after) = SgdStep(model.Layers, () => model.FlowLoss(data), 0.1);
        Close(f.GetProperty("loss"), before, "loss");
        Close(f.GetProperty("loss_after_sgd"), after, "loss after one step");
    }

    [Fact]
    public void ReleasedCheckpointNames_LoadEveryWeight()
    {
        var model = Reference();
        using var file = TorchCheckpointFile.Open(PathOf("sundial_reference.safetensors"), strictAxes: true);
        model.LoadPublishedWeights(file);
        file.RequireAllUsed("Sundial", PublishedDecoderWeights.IsBuffer);
        AssertLoaded(model.Layers, Fixture("sundial_reference.json").GetProperty("parameters"));
    }

    [Fact]
    public void Defaults_AreThePublishedBaseModel()
    {
        var options = new SundialOptions<double>();
        Assert.Equal((16, 720, 768, 12, 12, 3072, 3), (options.PatchLength, options.PredictionLength, options.HiddenDimension,
            options.NumLayers, options.NumHeads, options.IntermediateSize, options.FlowLossDepth));
        options.ModelSize = FoundationModelSize.Large;
        Assert.Equal((1024, 24, 16, 4096, 6), (options.HiddenDimension, options.NumLayers, options.NumHeads,
            options.IntermediateSize, options.FlowLossDepth));
    }

    // With every weight zero, a velocity network returns its output bias, so each path is its noise plus that bias: the
    // forecast distribution is exactly normal on the normalized scale.
    [Fact(Timeout = 120000)]
    public async Task Quantiles_MatchAKnownNormalDistribution()
    {
        await Task.Yield();
        const double shift = 0.5;
        var options = Small();
        options.FlowPrediction = FlowPredictionTarget.Velocity;
        options.NumSamples = 4000;
        var model = new Sundial<double>(Architecture(32, 4), options);
        var network = Parameters(model.Layers[model.Layers.Count - 1]).ToArray();
        foreach (var parameter in network) Set(parameter, new double[parameter.Length]);
        // Weight and bias pairs: two of time, condition, input, three per block, then the output.
        int outputBias = 2 * (4 + 3 * options.FlowLossDepth) + 1;
        Set(network[outputBias], Enumerable.Repeat(shift, 4).ToArray());

        var history = Waves(1, 32).ToArray();
        double mean = history.Average();
        double deviation = Math.Sqrt(history.Average(value => (value - mean) * (value - mean))) + 1e-5;
        const double z = 1.2815515655446004; // the normal distribution's 90 percent point
        var quantiles = model.Forecast(DecoderReference.Tensor(history, 32), new[] { 0.1, 0.5, 0.9 });
        Assert.Equal(new[] { 4, 3 }, quantiles.Shape.ToArray());
        var random = new Random(5);
        int covered = 0;
        for (int step = 0; step < 4; step++)
        {
            for (int level = 0; level < 3; level++)
            {
                // The standard error of an estimated 10 percent point over 4000 draws is 0.027.
                double standardized = (quantiles[step, level] - mean) / deviation - shift;
                Assert.True(Math.Abs(standardized - (level - 1) * z) < 0.12, $"step {step}, level {level}: {standardized}");
            }

            for (int draw = 0; draw < 2500; draw++)
            {
                double value = mean + deviation * (shift + Normal(random));
                if (value >= quantiles[step, 0] && value <= quantiles[step, 2]) covered++;
            }
        }

        Assert.InRange(covered / 10000.0, 0.76, 0.84);
    }

    // The published training on independent normal values, whose best network is known: E[value | x, t] = t x / (t^2 + (1-t)^2)
    // on the normalized scale. A network that predicts velocities then covers new values about as often as its 80 percent
    // interval says. The released sampler for a network that predicts values moves along (prediction - starting noise), which
    // is not the flow's velocity; with the best network its paths end at 0.464 times their noise after 20 steps, so its
    // interval covers 45 percent; UseExactFlowVelocity repairs that without other training. An untrained one predicts
    // nearly one value and covers almost nothing.
    [Theory(Timeout = 600000)]
    [InlineData(FlowPredictionTarget.Velocity, false, 0.65, 0.92)]
    [InlineData(FlowPredictionTarget.Sample, true, 0.65, 0.92)]
    [InlineData(FlowPredictionTarget.Sample, false, 0.35, 0.55)]
    public async Task TrainedIntervals_CoverNewValues(FlowPredictionTarget target, bool exactVelocity, double low, double high)
    {
        await Task.Yield();
        var options = Small();
        options.FlowPrediction = target;
        options.UseExactFlowVelocity = exactVelocity;
        options.NumSamples = 100;
        options.NumSamplingSteps = 20;
        var model = new Sundial<double>(Architecture(32, 4), options, Adam(3e-3));
        var random = new Random(11);
        Tensor<double> Draw(int rows, int length) =>
            DecoderReference.Tensor(Enumerable.Range(0, rows * length).Select(_ => 10.0 + 2.0 * Normal(random)).ToArray(), rows, length);

        double Coverage()
        {
            var test = new Random(23);
            var history = DecoderReference.Tensor(Enumerable.Range(0, 100 * 32).Select(_ => 10.0 + 2.0 * Normal(test)).ToArray(), 100, 32);
            var interval = model.Forecast(history, new[] { 0.1, 0.9 });
            int covered = 0;
            for (int row = 0; row < 100; row++)
            for (int step = 0; step < 4; step++)
            {
                double value = 10.0 + 2.0 * Normal(test);
                if (value >= interval[row, step, 0] && value <= interval[row, step, 1]) covered++;
            }

            return covered / 400.0;
        }

        double untrained = Coverage();
        for (int step = 0; step < 500; step++) model.Train(Draw(16, 32), Draw(16, 4));
        double trained = Coverage();
        // Untrained velocities are nearly zero, so those paths are the noise itself, which this data happens to match.
        if (target == FlowPredictionTarget.Sample) Assert.True(untrained < 0.2, $"untrained coverage {untrained}");
        Assert.InRange(trained, low, high);
    }

    [Theory(Timeout = 120000)]
    [InlineData(FlowPredictionTarget.Sample)]
    [InlineData(FlowPredictionTarget.Velocity)]
    public async Task Training_LowersTheFlowLoss(FlowPredictionTarget target)
    {
        await Task.Yield();
        var options = Small();
        options.FlowPrediction = target;
        var model = new Sundial<double>(Architecture(32, 4), options, Adam(3e-3));
        var objective = (ITrainingObjectiveProvider<double>)model;
        var history = Waves(4, 32);
        var future = Waves(4, 4, start: 32);
        double before = objective.EvaluateTrainingObjective(history, future);
        for (int step = 0; step < 60; step++) model.Train(history, future);
        double after = objective.EvaluateTrainingObjective(history, future);
        Assert.True(after < 0.8 * before, $"{before} -> {after}");
    }

    [Fact(Timeout = 120000)]
    public async Task Forecast_IsRepeatable_AndDoesNotDependOnTheBatch()
    {
        await Task.Yield();
        var model = new Sundial<double>(Architecture(32, 6), Small(horizon: 6));
        var rows = Waves(2, 30);
        var both = model.Forecast(rows, new[] { 0.25, 0.75 });
        Assert.Equal(new[] { 2, 6, 2 }, both.Shape.ToArray());
        Assert.Equal(both.ToArray(), model.Forecast(rows, new[] { 0.25, 0.75 }).ToArray());
        var alone = Enumerable.Range(0, 2).SelectMany(row =>
            model.Forecast(DecoderReference.Tensor(rows.ToArray().Skip(row * 30).Take(30).ToArray(), 30), new[] { 0.25, 0.75 }).ToArray());
        Close(alone.ToArray(), both.ToArray(), "batched forecast");
    }

    [Fact(Timeout = 120000)]
    public async Task SaveLoadAndClone_KeepTheForecast_AndOlderSavesAreRefused()
    {
        await Task.Yield();
        var model = new Sundial<double>(Architecture(32, 4), Small(), Adam(3e-3));
        var history = Waves(2, 32);
        model.Train(history, Waves(2, 4, start: 32));
        var expected = model.Forecast(history, new[] { 0.1, 0.9 }).ToArray();
        var payload = model.Serialize();

        var loaded = new Sundial<double>(Architecture(32, 4), Small());
        loaded.Deserialize(payload);
        Assert.Equal(expected, loaded.Forecast(history, new[] { 0.1, 0.9 }).ToArray());
        var clone = Assert.IsType<Sundial<double>>(model.Clone());
        Assert.Equal(expected, clone.Forecast(history, new[] { 0.1, 0.9 }).ToArray());

        var refused = Assert.Throws<InvalidDataException>(
            () => new Sundial<double>(Architecture(32, 4), Small()).Deserialize(WithoutState(payload, "_flowLayoutVersion")));
        Assert.Contains("Refit the model", refused.Message);
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Builder_TrainsAndForecasts(bool streaming)
    {
        var history = Waves(20, 32);
        var future = Waves(20, 4, start: 32);
        var optimizer = Adam(3e-3, epochs: 3, batch: 5);
        var model = new Sundial<double>(Architecture(32, 4), Small(), optimizer);
        var untrained = model.Predict(history).ToArray();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).ConfigureOptimizer(optimizer);
        Tensor<double> Row(Tensor<double> rows, int index, int length) =>
            DecoderReference.Tensor(rows.ToArray().Skip(index * length).Take(length).ToArray(), length);
        builder = streaming
            ? builder.ConfigureDataLoader(new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
                20, (index, _) => Task.FromResult((Row(history, index, 32), Row(future, index, 4))), batchSize: 5, prefetchCount: 1, numWorkers: 1))
            : builder.ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(history, future));
        var result = await builder.BuildAsync();
        // In memory the optimizer drives the training; it must take the published loss, not that of the forecast.
        if (!streaming) Assert.True(optimizer.ModelOwnStepCount > 0, optimizer.LastModelStepDeclineReason);
        var forecast = result.Predict(history);
        Assert.Equal(new[] { 20, 4 }, forecast.Shape.ToArray());
        Assert.All(forecast.ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.NotEqual(untrained, forecast.ToArray());
    }
}
