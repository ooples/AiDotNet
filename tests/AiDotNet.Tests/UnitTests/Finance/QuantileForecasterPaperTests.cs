using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>The published probabilistic forecasts of YingLong, Kairos, FlowState and TOTO: losses against hand-computed
/// values, coverage of a known distribution, saving, cloning and training through the facade.</summary>
public class QuantileForecasterPaperTests
{
    private const int Context = 16;
    private const int Horizon = 4;
    private const double Mean = 5;
    private const double Deviation = 2;

    private static NeuralNetworkArchitecture<double> Arch() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: Horizon) { RandomSeed = 11 };

    private static FinancialModelBase<double> Create(string name, ILossFunction<double>? loss = null, double rate = 0.003)
    {
        AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam() => new(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = rate });
        return name switch
        {
            "YingLong" => new YingLong<double>(Arch(), new YingLongOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, PatchLength = 4, HiddenDimension = 16, NumLayers = 1,
                NumHeads = 2, IntermediateSize = 32, DropoutRate = 0.0, Seed = 11,
            }, Adam(), loss),
            "Kairos" => new Kairos<double>(Arch(), new KairosOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, PatchSizes = new[] { 4, 8 }, HiddenDimension = 16, NumLayers = 1,
                NumHeads = 2, IntermediateSize = 32, DropoutRate = 0.0, Seed = 11,
            }, Adam(), loss),
            "FlowState" => new FlowState<double>(Arch(), new FlowStateOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, StateDimension = 8, HiddenDimension = 16, NumLayers = 1,
                DropoutRate = 0.0, Seed = 11,
            }, Adam(), loss),
            "TOTO" => new TOTO<double>(Arch(), new TOTOOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, PatchLength = 4, HiddenDimension = 16, NumLayers = 1, NumHeads = 2,
                IntermediateSize = 32, NumMixtureComponents = 4, NumSamples = 200, DropoutRate = 0.0, Seed = 11,
            }, Adam(), loss),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };
    }

    private static Tensor<double> Noise(int rows, int columns, Random random)
    {
        var values = new double[rows * columns];
        for (int i = 0; i < values.Length; i++)
            values[i] = Mean + Deviation * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        return new Tensor<double>(values, new[] { rows, columns });
    }

    internal static IEnumerable<string> Messages(Exception? error)
    {
        for (; error is not null; error = error.InnerException) yield return error.Message;
    }

    public static IEnumerable<object[]> Models() => new[] { "YingLong", "Kairos", "FlowState", "TOTO" }.Select(name => new object[] { name });

    [Fact]
    public void KairosLoss_MatchesTheOfficialFormula()
    {
        // Horizon 2: i runs from 1 + 1e-5 to 2 - 1e-3, so the weights are (ln 2 - ln i) / 2.
        double[] weights = { (Math.Log(2) - Math.Log(1.00001)) / 2, (Math.Log(2) - Math.Log(1.999)) / 2 };
        var actual = Kairos<double>.HorizonWeights(2);
        Assert.Equal(weights[0], actual[0], 12);
        Assert.Equal(weights[1], actual[1], 12);

        var predictions = new Tensor<double>(new double[] { 0, 1, 2, 0 }, new[] { 1, 2, 2 });
        var target = new Tensor<double>(new double[] { 1, 1 }, new[] { 1, 2 });
        double[] levels = { 0.2, 0.7 };
        // Errors 1 and 0, then -1 and 1: pinball 0.2, 0, 0.8 and 0.7.
        double first = 2 * (0.2 + 0) / 2, second = 2 * (0.8 + 0.7) / 2;
        Assert.Equal(weights[0] * first + weights[1] * second,
            Kairos<double>.HorizonWeightedQuantileLoss(predictions, target, levels).ToArray()[0], 12);
        Assert.Equal(first + second,
            Kairos<double>.HorizonWeightedQuantileLoss(predictions, target, levels, useHorizonWeights: false).ToArray()[0], 12);
    }

    [Fact]
    public void FlowStateLoss_IsTheMeanPinballLoss()
    {
        var predictions = new Tensor<double>(new double[] { 0, 1, 2, 0 }, new[] { 1, 2, 2 });
        var target = new Tensor<double>(new double[] { 1, 1 }, new[] { 1, 2 });
        Assert.Equal((0.2 + 0 + 0.8 + 0.7) / 4,
            FlowState<double>.QuantileLoss(predictions, target, new[] { 0.2, 0.7 }).ToArray()[0], 12);
    }

    [Fact]
    public void YingLongLoss_WeighsEveryLevelAndSeries()
    {
        // One step per series, every level predicts 0; the targets are 1 and -2 and the series weights 1 and 3.
        var predictions = new Tensor<double>(new[] { 2, 1, 99 });
        var target = new Tensor<double>(new double[] { 1, -2 }, new[] { 2, 1 });
        var weights = new Tensor<double>(new double[] { 1, 3 }, new[] { 2, 1 });
        double expected = 0;
        for (int k = 1; k <= 99; k++)
        {
            double q = k / 100.0;
            expected += (q * 1 * 1 + (1 - q) * 2 * 3) / Math.Sqrt(q * (1 - q));
        }

        Assert.Equal(expected / 198, YingLong<double>.WeightedQuantileLoss(predictions, target, weights).ToArray()[0], 10);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Training_LearnsTheQuantilesOfAKnownDistribution(string name)
    {
        // Independent normal values: the future does not depend on the history, so each quantile must have its coverage.
        var random = new Random(3);
        var model = Create(name);
        for (int step = 0; step < 400; step++) model.Train(Noise(32, Context, random), Noise(32, Horizon, random));

        const int rows = 200;
        double[] levels = { 0.1, 0.5, 0.9 };
        var quantiles = model.Forecast(Noise(rows, Context, random), levels);
        Assert.Equal(new[] { rows, Horizon, 3 }, quantiles.Shape.ToArray());
        var actual = Noise(rows, Horizon, random);
        for (int k = 0; k < 3; k++)
        {
            int below = 0;
            for (int r = 0; r < rows; r++)
                for (int t = 0; t < Horizon; t++)
                    if (actual[r, t] < quantiles[r, t, k]) below++;
            Assert.InRange(below / (double)(rows * Horizon), levels[k] - 0.1, levels[k] + 0.1);
        }
    }

    [Theory]
    [InlineData("FlowState")]
    [InlineData("TOTO")]
    public void Quantiles_IncreaseWithTheLevel(string name)
    {
        var levels = Enumerable.Range(1, 9).Select(k => k / 10.0).ToArray();
        var values = Create(name).Forecast(Noise(3, Context, new Random(5)), levels).ToArray();
        for (int i = 0; i < values.Length; i++)
            if (i % 9 != 0) Assert.True(values[i] >= values[i - 1]);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void PointForecast_IsTheMedian_AndASavedOrClonedModelRepeatsIt(string name)
    {
        var random = new Random(7);
        var model = Create(name);
        for (int step = 0; step < 3; step++) model.Train(Noise(4, Context, random), Noise(4, Horizon, random));
        var history = Noise(2, Context, random);
        double[] levels = { 0.1, 0.5, 0.9 };
        var expected = model.Forecast(history, levels).ToArray();
        Assert.Equal(expected.Where((_, i) => i % 3 == 1).ToArray(), model.Forecast(history).ToArray());

        var restored = Create(name);
        restored.Deserialize(model.Serialize());
        Assert.Equal(expected, restored.Forecast(history, levels).ToArray());
        var clone = Assert.IsAssignableFrom<FinancialModelBase<double>>(model.Clone());
        Assert.Equal(expected, clone.Forecast(history, levels).ToArray());

        // The clone still trains the published loss.
        var (x, y) = (Noise(4, Context, random), Noise(4, Horizon, random));
        model.Train(x, y);
        clone.Train(x, y);
        Assert.Equal(model.GetLastLoss(), clone.GetLastLoss(), 9);
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void ACallersLoss_TrainsThePointForecast(string name)
    {
        var random = new Random(9);
        var (x, y) = (Noise(8, Context, random), Noise(8, Horizon, random));
        var model = Create(name, new MeanSquaredErrorLoss<double>());
        model.Train(x, y);
        double first = model.GetLastLoss();
        for (int step = 0; step < 100; step++) model.Train(x, y);
        Assert.True(model.GetLastLoss() < 0.8 * first, $"{first} -> {model.GetLastLoss()}");
    }

    [Theory]
    [InlineData("YingLong")]
    [InlineData("Kairos")]
    [InlineData("FlowState")]
    public void AModelWithTheOldPointHead_FailsToLoadWithAClearMessage(string name)
    {
        var old = Create(name);
        var history = Noise(1, Context, new Random(1));
        old.Forecast(history);
        int inputs = old.Layers[old.Layers.Count - 1].GetInputShape().Last();
        var dense = new DenseLayer<double>(Horizon, new IdentityActivation<double>());
        dense.ResolveShapesOnly(new[] { inputs });
        old.Layers.RemoveAt(old.Layers.Count - 1);
        old.Layers.Add(dense);
        var saved = old.Serialize();
        var error = Assert.ThrowsAny<Exception>(() => Create(name).Deserialize(saved));
        Assert.Contains("train it again", string.Join(" ", Messages(error)), StringComparison.Ordinal);
    }

    [Fact]
    public void QuantileLevels_CanBeChosen()
    {
        var kairos = new KairosOptions<double> { QuantileLevels = new[] { 0.05, 0.45, 0.95 }, UseHorizonLossWeights = false };
        var copy = new KairosOptions<double>(kairos);
        Assert.Equal(kairos.QuantileLevels, copy.QuantileLevels);
        Assert.NotSame(kairos.QuantileLevels, copy.QuantileLevels);
        Assert.False(copy.UseHorizonLossWeights);

        var options = new FlowStateOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, StateDimension = 8, HiddenDimension = 16, NumLayers = 1,
            QuantileLevels = new[] { 0.05, 0.45, 0.95 },
        };
        var model = new FlowState<double>(Arch(), options);
        var history = Noise(2, Context, new Random(1));
        var chosen = model.Forecast(history, new[] { 0.45 });
        Assert.Equal(chosen.ToArray(), model.Forecast(history).ToArray());
        Assert.Throws<ArgumentException>(() => model.Forecast(history, new[] { 0.5 }));

        options.QuantileLevels = new[] { 0.5, 0.1 };
        Assert.Throws<ArgumentException>(() => new FlowState<double>(Arch(), options));
        options.QuantileLevels = Array.Empty<double>();
        Assert.Throws<ArgumentException>(() => new FlowState<double>(Arch(), options));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public async Task TheFacade_TrainsThePublishedModel(string name)
    {
        var random = new Random(13);
        var model = Create(name);
        var (x, y) = (Noise(32, Context, random), Noise(32, Horizon, random));
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        var forecast = result.Predict(Noise(2, Context, random));
        Assert.Equal(2 * Horizon, forecast.Length);
        Assert.All(forecast.ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }
}
