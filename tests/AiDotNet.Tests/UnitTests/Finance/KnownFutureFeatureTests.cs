using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// NumKnownFutureFeatures: covariates known over the horizon reach the forecast, and target values standing in the horizon's
/// rows never do.
/// </summary>
public class KnownFutureFeatureTests
{
    private const int Window = 6, Horizon = 3;

    private static ForecastingModelBase<double> Model(string name)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 0);
        return name switch
        {
            "WaveNet" => new WaveNet<double>(architecture, new WaveNetOptions<double>
            {
                LookbackWindow = Window, ForecastHorizon = Horizon, ResidualChannels = 8, SkipChannels = 8, DilationDepth = 2,
                MuLawLevels = 32, NumSamples = 50, Seed = 4, NumKnownFutureFeatures = 1,
            }),
            "DeepState" => new DeepState<double>(architecture, new DeepStateOptions<double>
            {
                LookbackWindow = Window, ForecastHorizon = Horizon, HiddenDimension = 8, NumRnnLayers = 1, DropoutRate = 0,
                UseSeasonality = false, UseTrend = false, LearningRate = 0.01, Seed = 4, NumKnownFutureFeatures = 1,
            }),
            "TFT" => new TFT<double>(architecture, new TemporalFusionTransformerOptions<double>
            {
                LookbackWindow = Window, ForecastHorizon = Horizon, HiddenSize = 8, NumAttentionHeads = 2, NumLayers = 1,
                DropoutRate = 0, LearningRate = 0.01, Seed = 4, NumKnownFutureFeatures = 1,
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model."),
        };
    }

    /// <summary>
    /// A coin flip per step, known in advance, decides whether the series is near 10 or near 14, so only the covariate can
    /// tell a forecast apart. The target cells of the horizon hold <paramref name="hidden"/>.
    /// </summary>
    private static (Tensor<double> X, Tensor<double> Y) Data(Random random, int batch, double hidden)
    {
        const int rows = Window + Horizon;
        double[] x = new double[batch * rows * 2], y = new double[batch * Horizon];
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < rows; t++)
            {
                double flag = random.Next(2), value = 10 + 4 * flag + 0.2 * random.NextDouble();
                x[(b * rows + t) * 2] = t < Window ? value : hidden;
                x[(b * rows + t) * 2 + 1] = flag;
                if (t >= Window) y[b * Horizon + t - Window] = value;
            }

        return (new Tensor<double>(x, new[] { batch, rows, 2 }), new Tensor<double>(y, new[] { batch, Horizon, 1 }));
    }

    [Theory]
    [InlineData("WaveNet")]
    [InlineData("DeepState")]
    [InlineData("TFT")]
    public void Training_LearnsFromTheKnownFuture(string name)
    {
        var model = Model(name);
        var random = new Random(1);
        for (int step = 0; step < 300; step++)
        {
            var (x, y) = Data(random, 32, hidden: 0);
            model.Train(x, y);
        }

        var (testX, testY) = Data(random, 100, hidden: 0);
        double[] forecast = model.Predict(testX).ToArray(), actual = testY.ToArray();
        Assert.Equal(actual.Length, forecast.Length);

        // Without the covariate no forecast can have a mean absolute error below about 2, half the gap.
        Assert.InRange(forecast.Zip(actual, (a, b) => Math.Abs(a - b)).Average(), 0, 1);
    }

    [Theory]
    [InlineData("WaveNet")]
    [InlineData("DeepState")]
    [InlineData("TFT")]
    public void Forecast_IgnoresTargetsInTheHorizon(string name)
    {
        var model = Model(name);
        var clean = Data(new Random(2), 4, hidden: 0).X;
        var leaking = Data(new Random(2), 4, hidden: 1e6).X;

        Assert.Equal(model.Predict(clean).ToArray(), model.Predict(leaking).ToArray());
    }

    [Theory]
    [InlineData("WaveNet")]
    [InlineData("DeepState")]
    [InlineData("TFT")]
    public void Input_WithoutTheHorizonsRowsIsRefused(string name)
        => Assert.ThrowsAny<ArgumentException>(() => Model(name).Predict(new Tensor<double>(new[] { 1, Window, 2 })));

    [Theory(Timeout = 120000)]
    [InlineData("WaveNet")]
    [InlineData("DeepState")]
    [InlineData("TFT")]
    public async Task Builder_TrainsAndPredicts(string name)
    {
        var (x, y) = Data(new Random(3), 40, hidden: 0);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Model(name))
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();

        Assert.Equal(new[] { 40, Horizon, 1 }, result.Predict(x).Shape.ToArray());
    }
}
