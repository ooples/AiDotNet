using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.Finance.DecoderReference;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Timer (Liu et al. 2024) against the authors' released code (tools/reference-data/timer_reference.py): the decoder, both
/// ways of generating and the loss with one training step. Then the dropped context, training through the model and the
/// builder, and persistence.
/// </summary>
public class TimerPaperTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int context, int horizon, int features = 1) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: context * features, outputSize: horizon * features);

    private static TimerOptions<double> Small(int context = 16, int horizon = 4) => new()
    {
        ContextLength = context, ForecastHorizon = horizon, PatchLength = 4, OutputPatchLengths = new[] { 4 }, HiddenDimension = 8,
        IntermediateSize = 12, NumLayers = 2, NumHeads = 2, Seed = 7,
    };

    /// <summary>The generator's configuration with its weights, read under the released tensor names.</summary>
    private static Timer<double> Reference(bool wholeContext = false)
    {
        var options = Small(horizon: 10);
        options.RenormalizeWholeContext = wholeContext;
        var model = new Timer<double>(Architecture(16, 10), options);
        using var file = TorchCheckpointFile.Open(PathOf("timer_reference.safetensors"), strictAxes: true);
        model.LoadPublishedWeights(file);
        file.RequireAllUsed("Timer", PublishedDecoderWeights.IsBuffer);
        return model;
    }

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
    public async Task StatesAndPredictions_MatchTheReleasedCode()
    {
        await Task.Yield();
        var f = Fixture("timer_reference.json");
        var model = Reference();
        var series = Values(f.GetProperty("series"));
        var patches = DecoderReference.Tensor(series.Take(16).Concat(series.Skip(20).Take(16)).ToArray(), 2, 4, 4);
        var hidden = model.Encode(patches);
        Close(f.GetProperty("hidden"), hidden, "states");
        Close(f.GetProperty("predictions"), model.Layers[model.Layers.Count - 1].Forward(hidden), "predictions");
    }

    // The history has 12 values and the forecast 10, so three steps; the last is cut.
    [Theory(Timeout = 120000)]
    [InlineData(false, "forecast")]
    [InlineData(true, "forecast_without_cache")]
    public async Task Forecast_MatchesTheReleasedGenerate(bool wholeContext, string expected)
    {
        await Task.Yield();
        var f = Fixture("timer_reference.json");
        var model = Reference(wholeContext);
        var history = DecoderReference.Tensor(f.GetProperty("history"), 2, 12);
        var forecast = model.Forecast(history);
        Assert.Equal(new[] { 2, 10 }, forecast.Shape.ToArray());
        Close(f.GetProperty(expected), forecast, expected);
        Close(f.GetProperty(expected), model.AutoregressiveForecast(history, 10), expected);
    }

    [Fact(Timeout = 120000)]
    public async Task PatchLoss_AndOneSgdStep_MatchTheReleasedCode()
    {
        await Task.Yield();
        var f = Fixture("timer_reference.json");
        var model = Reference();
        var data = model.PatchBatch(DecoderReference.Tensor(f.GetProperty("series"), 2, 20));
        var (before, after) = SgdStep(model.Layers, () => model.PatchLoss(data), 0.1);
        Close(f.GetProperty("loss"), before, "loss");
        Close(f.GetProperty("loss_after_sgd"), after, "loss after one step");
    }

    [Fact(Timeout = 300000)]
    public async Task Defaults_AreTheReleasedModel()
    {
        await Task.Yield();
        var options = new TimerOptions<float>();
        Assert.Equal((2880, 96, 1024, 2048, 8, 8, 0.0), (options.ContextLength, options.PatchLength, options.HiddenDimension,
            options.IntermediateSize, options.NumLayers, options.NumHeads, options.DropoutRate));
        Assert.Equal(new[] { 96 }, options.OutputPatchLengths);
        var model = new Timer<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2880, outputSize: 96),
            options);
        // The number of parameters in the released checkpoint.
        Assert.Equal(84_142_080, model.ParameterCount);
        Assert.Equal(new[] { 96 }, model.Forecast(new Tensor<float>(new[] { 192 })).Shape.ToArray());
    }

    // A full context of 4 patches. Each step reads what is left after whole strides are dropped, normalized together.
    [Theory(Timeout = 120000)]
    [InlineData(4)]
    [InlineData(8)]
    public async Task ContextStride_DropsTheOldestPatches(int stride)
    {
        await Task.Yield();
        var options = Small(horizon: 20);
        options.ContextStride = stride;
        options.RenormalizeWholeContext = true;
        var model = new Timer<double>(Architecture(16, 20), options);
        var history = Waves(1, 16).ToArray();

        var known = history.ToList();
        int start = 0;
        while (known.Count < 36)
        {
            while (known.Count - start > 16) start += stride;
            var window = known.Skip(start).ToArray();
            known.AddRange(model.AutoregressiveForecast(DecoderReference.Tensor(window, window.Length), 4).ToArray());
        }

        Close(known.Skip(16).ToArray(), model.Forecast(DecoderReference.Tensor(history, 16)).ToArray(), "forecast");
    }

    [Fact(Timeout = 120000)]
    public async Task SeveralOutputLengths_UseTheLongestThatFits()
    {
        await Task.Yield();
        var options = Small(horizon: 12);
        options.OutputPatchLengths = new[] { 4, 8 };
        var model = new Timer<double>(Architecture(16, 12), options);
        var history = Waves(2, 16);
        var forecast = model.Forecast(history);
        // Eight values from the second output layer, then four from the first.
        Close(model.AutoregressiveForecast(history, 8).ToArray(),
            forecast.ToArray().Where((_, i) => i % 12 < 8).ToArray(), "first eight");
        double before = Loss(model, history, Waves(2, 12, start: 16));
        for (int step = 0; step < 40; step++) model.Train(history, Waves(2, 12, start: 16));
        Assert.True(Loss(model, history, Waves(2, 12, start: 16)) < before);
    }

    [Fact(Timeout = 120000)]
    public async Task SeveralSeries_AreForecastIndependently()
    {
        await Task.Yield();
        var options = Small();
        options.NumFeatures = 2;
        var model = new Timer<double>(Architecture(16, 4, features: 2), options);
        var rows = Waves(4, 16).ToArray();
        // [batch, time, series]: rows 0 and 1 are the series of the first sample.
        var history = new Tensor<double>(new[] { 2, 16, 2 });
        for (int row = 0; row < 4; row++)
        for (int t = 0; t < 16; t++)
            history[row / 2, t, row % 2] = rows[row * 16 + t];
        var forecast = model.Forecast(history);
        Assert.Equal(new[] { 2, 4, 2 }, forecast.Shape.ToArray());

        var single = new Timer<double>(Architecture(16, 4), Small());
        for (int i = 0; i < model.Layers.Count; i++)
            foreach (var (from, to) in Parameters(model.Layers[i]).Zip(Parameters(single.Layers[i]), (a, b) => (a, b)))
                Set(to, from.ToArray());
        var alone = single.Forecast(DecoderReference.Tensor(rows, 4, 16));
        for (int row = 0; row < 4; row++)
        for (int t = 0; t < 4; t++)
            Assert.Equal(alone[row, t], forecast[row / 2, t, row % 2], 12);
    }

    // Layers given by the caller replace the embedding and the decoder; the output layers are added to them.
    [Fact(Timeout = 120000)]
    public async Task LayersGivenThroughTheArchitecture_AreUsedAndTrained()
    {
        await Task.Yield();
        var embedding = new DecoderProjectionLayer<double>(4, 8);
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 8,
            layers: new List<ILayer<double>> { embedding, new DecoderNormLayer<double>(8) });
        var model = new Timer<double>(architecture, Small(horizon: 8), Adam(3e-3));
        Assert.Equal(3, model.Layers.Count);
        Assert.Same(embedding, model.Layers[0]);
        var history = Waves(2, 16);
        var future = Waves(2, 8, start: 16);
        var before = Parameters(embedding).Single().ToArray();
        double loss = Loss(model, history, future);
        for (int step = 0; step < 40; step++) model.Train(history, future);
        Assert.NotEqual(before, Parameters(embedding).Single().ToArray());
        Assert.True(Loss(model, history, future) < loss);
        Assert.Equal(new[] { 2, 8 }, model.Forecast(history).Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ConstantHistory_GivesAFiniteForecast()
    {
        await Task.Yield();
        var forecast = new Timer<double>(Architecture(16, 12), Small(horizon: 12))
            .Forecast(DecoderReference.Tensor(Enumerable.Repeat(3.0, 16).ToArray(), 16));
        Assert.All(forecast.ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    private static double Loss(Timer<double> model, Tensor<double> history, Tensor<double> future)
        => ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(history, future);

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Training_LowersTheLoss(bool ownLoss)
    {
        await Task.Yield();
        var model = new Timer<double>(Architecture(16, 8), Small(horizon: 8), Adam(3e-3), ownLoss ? new MeanAbsoluteErrorLoss<double>() : null);
        var history = Waves(4, 16);
        var future = Waves(4, 8, start: 16);
        double before = Loss(model, history, future);
        for (int step = 0; step < 100; step++) model.Train(history, future);
        double after = Loss(model, history, future);
        Assert.True(after < 0.8 * before, $"{before} -> {after}");
    }

    [Fact]
    public void OptionsThatCannotWork_AreRefused()
    {
        Timer<double> Build(Action<TimerOptions<double>> change)
        {
            var options = Small();
            change(options);
            return new Timer<double>(Architecture(16, 4), options);
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => Build(o => o.ContextStride = 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => Build(o => o.ContextStride = 16));
        Assert.Throws<ArgumentException>(() => Build(o => o.OutputPatchLengths = new[] { 6 }));
        Assert.Throws<ArgumentException>(() => Build(o => o.OutputPatchLengths = new[] { 8, 4 }));
        Assert.Throws<ArgumentException>(() => Build(_ => { }).Forecast(new Tensor<double>(new[] { 3 })));
        Assert.Throws<NotSupportedException>(() => Build(_ => { }).Forecast(Waves(1, 16), new[] { 0.5 }));
        // Not ignored: until released weights can be loaded through the options, asking for them fails.
        var refused = Assert.Throws<NotSupportedException>(
            () => Build(o => o.Pretrained = PretrainedSource.HuggingFace("thuml/timer-base-84m")));
        Assert.Contains("Pretrained", refused.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task SaveLoadAndClone_KeepTheForecast_AndOlderSavesAreRefused()
    {
        await Task.Yield();
        var model = new Timer<double>(Architecture(16, 8), Small(horizon: 8), Adam(3e-3));
        var history = Waves(2, 16);
        model.Train(history, Waves(2, 8, start: 16));
        var expected = model.Forecast(history).ToArray();
        var payload = model.Serialize();

        var loaded = new Timer<double>(Architecture(16, 8), Small(horizon: 8));
        loaded.Deserialize(payload);
        Assert.Equal(expected, loaded.Forecast(history).ToArray());
        var clone = Assert.IsType<Timer<double>>(model.Clone());
        Assert.Equal(expected, clone.Forecast(history).ToArray());

        var refused = Assert.Throws<InvalidDataException>(
            () => new Timer<double>(Architecture(16, 8), Small(horizon: 8)).Deserialize(WithoutState(payload, "_decoderLayoutVersion")));
        Assert.Contains("Refit the model", refused.Message);
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Builder_TrainsAndForecasts(bool streaming)
    {
        var history = Waves(20, 16);
        var future = Waves(20, 4, start: 16);
        var optimizer = Adam(3e-3, epochs: 3, batch: 5);
        var model = new Timer<double>(Architecture(16, 4), Small(), optimizer);
        var untrained = model.Predict(history).ToArray();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).ConfigureOptimizer(optimizer);
        Tensor<double> Row(Tensor<double> rows, int index, int length) =>
            DecoderReference.Tensor(rows.ToArray().Skip(index * length).Take(length).ToArray(), length);
        builder = streaming
            ? builder.ConfigureDataLoader(new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
                20, (index, _) => Task.FromResult((Row(history, index, 16), Row(future, index, 4))), batchSize: 5, prefetchCount: 1, numWorkers: 1))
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
