using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>N-BEATS against the authors' network and training step (tools/reference-data/nbeats_reference.py).</summary>
public class NBeatsReferenceTests
{
    private const int Lookback = 8, Horizon = 6, Batch = 4;

    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        const string name = "nbeats_reference.json";
        string relative = Path.Combine("UnitTests", "Finance", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static double[] Values(JsonElement element) => element.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static Tensor<double> Window() => new(new[] { Batch, Lookback }, new Vector<double>(Values(Fixture.Value.GetProperty("input"))));

    private static Tensor<double> Target() => new(new[] { Batch, Horizon }, new Vector<double>(Values(Fixture.Value.GetProperty("target"))));

    private static NBEATSModelOptions<double> Options(string kind) => new()
    {
        LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenLayerSize = 5, NumHiddenLayers = 3, LearningRate = 0.01, Seed = 1,
        UseInterpretableBasis = kind == "interpretable",
        NumStacks = kind == "interpretable" ? 2 : 3,
        NumBlocksPerStack = kind == "interpretable" ? 2 : 1,
        ShareWeightsInStack = kind == "interpretable",
    };

    private static NeuralNetworkArchitecture<double> Architecture(int horizon = Horizon) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: 1, outputSize: horizon);

    private static LossFunctionBase<double> Loss(string name)
        => name == "mae" ? new MeanAbsoluteErrorLoss<double>() : new MeanSquaredErrorLoss<double>();

    private static NBEATSFinance<double> Model(string kind, string loss, JsonElement reference)
    {
        var model = new NBEATSFinance<double>(Architecture(), Options(kind), lossFunction: Loss(loss));
        model.Forecast(Window());
        double[] weights = Values(reference.GetProperty("parameters"));
        Assert.Equal(weights.Length, model.GetParameters().Length);
        model.SetParameters(new Vector<double>(weights));
        return model;
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])), $"{i}: {expected[i]:R} vs {actual[i]:R}");
    }

    [Theory]
    [InlineData("generic", "mse")]
    [InlineData("generic", "mae")]
    [InlineData("interpretable", "mse")]
    [InlineData("interpretable", "mae")]
    [Trait("category", "unit")]
    public void ForecastGradientsAndTrainingStepsMatchTheAuthorsCode(string kind, string loss)
    {
        var reference = Fixture.Value.GetProperty($"{kind}_{loss}");
        using var model = Model(kind, loss, reference);

        var forecast = model.Forecast(Window());
        Assert.Equal(new[] { Batch, Horizon }, forecast.Shape.ToArray());
        AssertClose(Values(reference.GetProperty("forecast")), forecast.ToArray(), 1e-10);
        AssertClose(Values(reference.GetProperty("gradients")),
            model.ComputeGradients(Window(), Target(), Loss(loss)).ToArray(), 1e-10);

        foreach (double expected in Values(reference.GetProperty("losses")))
        {
            model.Train(Window(), Target());
            Assert.Equal(expected, model.GetLastLoss(), 9);
        }

        AssertClose(Values(reference.GetProperty("trained")), model.GetParameters().ToArray(), 1e-8);
    }

    [Theory]
    [InlineData("generic")]
    [InlineData("interpretable")]
    [Trait("category", "unit")]
    public void SavedAndCopiedModelsAnswerAndTrainOnTheSame(string kind)
    {
        using var model = Model(kind, "mse", Fixture.Value.GetProperty($"{kind}_mse"));
        model.Train(Window(), Target());
        using var loaded = new NBEATSFinance<double>(Architecture(), Options(kind), lossFunction: Loss("mse"));
        loaded.Deserialize(model.Serialize());
        using var copy = (NBEATSFinance<double>)model.Clone();
        double[] expected = model.Forecast(Window()).ToArray();
        Assert.Equal(expected, loaded.Forecast(Window()).ToArray());
        Assert.Equal(expected, copy.Forecast(Window()).ToArray());

        foreach (var each in new[] { model, loaded, copy }) each.Train(Window(), Target());
        AssertClose(model.GetParameters().ToArray(), loaded.GetParameters().ToArray(), 1e-12);
        AssertClose(model.GetParameters().ToArray(), copy.GetParameters().ToArray(), 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void SharingKeepsTheWeightsOfOneBlockPerStack()
    {
        int Count(bool share)
        {
            var options = Options("interpretable");
            options.ShareWeightsInStack = share;
            using var model = new NBEATSFinance<double>(Architecture(), options);
            model.Forecast(Window());
            return model.GetParameters().Length;
        }

        Assert.Equal(2 * Count(share: true), Count(share: false));
    }

    [Fact]
    [Trait("category", "unit")]
    public void TheRecipeTakesEverySettingFromTheOptions()
    {
        var options = Options("generic");
        options.Epochs = 9;
        options.BatchSize = 7;
        options.OptimizerBeta1 = 0.8;
        options.OptimizerBeta2 = 0.99;
        options.OptimizerEpsilon = 1e-7;
        options.GradientClipNorm = 0.5;
        using var model = new NBEATSFinance<double>(Architecture(), options);
        var optimizer = Assert.IsType<AdamOptimizer<double, Tensor<double>, Tensor<double>>>(
            ((IOwnTrainingSetup<double>)model).ResolveTrainingOptimizer());
        var adam = Assert.IsType<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
        Assert.Equal((0.01, 9, 7, 0.8, 0.99, 1e-7), (adam.InitialLearningRate, adam.MaxIterations, adam.BatchSize, adam.Beta1, adam.Beta2, adam.Epsilon));
        Assert.True(adam.EnableGradientClipping);
        Assert.Equal(0.5, adam.MaxGradientNorm);

        // experiments/trainer.py halves the rate after every third of the iterations.
        ((IOwnTrainingSetup<double>)model).BeginTrainingRun(9, 9);
        var schedule = Assert.IsAssignableFrom<LearningRateSchedulerBase>(optimizer.LearningRateScheduler);
        double[] rates = Enumerable.Range(0, 9).Select(_ => { double rate = schedule.CurrentLearningRate; schedule.Step(); return rate; }).ToArray();
        AssertClose(new[] { 0.01, 0.01, 0.01, 0.005, 0.005, 0.005, 0.0025, 0.0025, 0.0025 }, rates, 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void AForecastLongerThanTheWindowContinuesFromItsOwnLastSteps()
    {
        var options = Options("generic");
        options.LookbackWindow = 3;
        using var model = new NBEATSFinance<double>(Architecture(), options);
        var window = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { 1.0, 2.0, 3.0, 6.0, 5.0, 4.0 }));
        double[] first = model.Forecast(window).ToArray();
        var next = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { first[3], first[4], first[5], first[9], first[10], first[11] }));
        double[] second = model.Forecast(next).ToArray();
        double[] all = model.AutoregressiveForecast(window, 2 * Horizon).ToArray();
        AssertClose(first.Take(6).Concat(second.Take(6)).Concat(first.Skip(6)).Concat(second.Skip(6)).ToArray(), all, 1e-12);
    }

    [Theory]
    [InlineData(0, 8)]
    [InlineData(2, 0)]
    [Trait("category", "unit")]
    public void AnEmptyTrainingScheduleIsRefused(int epochs, int batchSize)
    {
        var options = Options("generic");
        options.Epochs = epochs;
        options.BatchSize = batchSize;
        Assert.Throws<ArgumentException>(() => new NBEATSFinance<double>(Architecture(), options));
    }

    [Theory(Timeout = 300000)]
    [InlineData(1)]
    [InlineData(6)]
    public async Task ThroughTheBuilder_ItBeatsRepeatingTheLastSeason(int horizon)
    {
        const int length = 240, held = 24;
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        double[] values = Enumerable.Range(0, length)
            .Select(t => 50 + 0.1 * t + 10 * Math.Sin(2 * Math.PI * t / 12) + 2 * (random.NextDouble() - 0.5)).ToArray();
        var times = new Matrix<double>(length - held, 1);
        for (int t = 0; t < times.Rows; t++) times[t, 0] = t;
        var network = new NBEATSFinance<double>(Architecture(horizon), new NBEATSModelOptions<double>
        {
            LookbackWindow = 24, ForecastHorizon = horizon, HiddenLayerSize = 32, NumStacks = 4, BatchSize = 32, Epochs = 60,
            UseInterpretableBasis = false, Seed = 401,
        });
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(network.AsTimeSeriesModel())
            .BuildAsync(times, new Vector<double>(values.Take(length - held).ToArray()));

        var ahead = new Matrix<double>(held, 1);
        for (int t = 0; t < held; t++) ahead[t, 0] = length - held + t;
        double[] forecast = result.Predict(ahead).ToArray();
        double Error(Func<int, double> of) => Enumerable.Range(0, held).Average(i => Math.Abs(of(i) - values[length - held + i]));
        double model = Error(i => forecast[i]), season = Error(i => values[length - held - 12 + i % 12]), last = Error(_ => values[length - held - 1]);
        Assert.True(model < season && model < last, $"mean absolute error {model:F3}; last season {season:F3}, last value {last:F3}");
    }
}
