#if NET5_0_OR_GREATER
using System;
using System.Linq;
using AiDotNet;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using AiDotNet.TimeSeries.AnomalyDetection;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Finance;

/// <summary>
/// Forecasters scale their series in double and round it to T afterwards. Half ends at 65,504 and has a step of 32 above
/// 32,768, so a series that Half can hold still loses its changes, or overflows, when it is rounded after its trend was
/// taken out but before its level was. Both models of a comparison get the same values: those Half can represent.
/// </summary>
public sealed class ForecasterHalfPrecisionTests
{
    private const int Lookback = 8;
    private const int Horizon = 2;
    private const int Length = 100;

    public static TheoryData<string> Models => new()
    {
        "DeepANT", "Autoformer", "Informer", "TemporalFusionTransformer", "NBEATS", "DLinear", "NLinear", "TiDE", "TCN",
    };

    public static TheoryData<string> ModelsAndDeepAR
    {
        get
        {
            var models = Models;
            models.Add("DeepAR");
            return models;
        }
    }

    private static TimeSeriesModelBase<T> Create<T>(string model)
    {
        TimeSeriesRegressionOptions<T> options = model switch
        {
            "DeepANT" => new DeepANTOptions<T> { WindowSize = Lookback, Filters = 4, HiddenUnits = 4, DropoutRate = 0, Epochs = 1 },
            "Autoformer" => new AutoformerOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, LabelLength = 4, EmbeddingDim = 8, FeedForwardDim = 8, NumEncoderLayers = 1,
                NumAttentionHeads = 2, MovingAverageKernel = 3, DropoutRate = 0, Epochs = 1,
            },
            "Informer" => new InformerOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, LabelLength = 4, EmbeddingDim = 8, FeedForwardDim = 8, NumEncoderLayers = 1,
                NumAttentionHeads = 2, Attention = InformerAttention.Full, DropoutRate = 0, Epochs = 1,
            },
            "TemporalFusionTransformer" => new TemporalFusionTransformerOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenSize = 8, NumAttentionHeads = 2, NumLayers = 1, DropoutRate = 0, Epochs = 1,
            },
            "DeepAR" => new DeepAROptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenSize = 8, NumLayers = 1, DropoutRate = 0, NumSamples = 20, Epochs = 1,
            },
            "NBEATS" => new NBEATSModelOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, NumStacks = 2, HiddenLayerSize = 8, Epochs = 1, BatchSize = 32,
            },
            "DLinear" => new DLinearOptions<T> { LookbackWindow = Lookback, MovingAverageKernel = 3, Epochs = 1 },
            "NLinear" => new NLinearOptions<T> { LookbackWindow = Lookback, Epochs = 1 },
            "TiDE" => new TiDEOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenSize = 8, DecoderOutputDim = 4, TemporalDecoderHiddenSize = 4,
                DropoutRate = 0, Epochs = 1,
            },
            "TCN" => new TimeSeriesRegressionOptions<T>(),
            _ => throw new ArgumentOutOfRangeException(nameof(model), model, "Unknown model."),
        };
        options.Seed = 3;
        options.Trend = AutoRegressiveTrend.ConstantAndLinear;
        return options switch
        {
            DeepANTOptions<T> o => new DeepANT<T>(o),
            AutoformerOptions<T> o => new AutoformerModel<T>(o),
            InformerOptions<T> o => new InformerModel<T>(o),
            TemporalFusionTransformerOptions<T> o => new TemporalFusionTransformer<T>(o),
            DeepAROptions<T> o => new DeepARModel<T>(o),
            NBEATSModelOptions<T> o => new NBEATSModel<T>(o),
            DLinearOptions<T> o => new DLinearModel<T>(o),
            NLinearOptions<T> o => new NLinearModel<T>(o),
            TiDEOptions<T> o => new TiDEModel<T>(o),
            _ => View<T>(),
        };
    }

    private static TimeSeriesModelBase<T> View<T>()
    {
        var network = new TCN<T>(
            new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: Horizon),
            new TCNOptions<T> { LookbackWindow = Lookback, ForecastHorizon = Horizon, NumChannels = 4, KernelSize = 2, NumLayers = 2, DropoutRate = 0, Seed = 3 },
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 0.001, MaxIterations = 1, BatchSize = 16, UseAdaptiveLearningRate = false,
            }));
        return Assert.IsAssignableFrom<TimeSeriesModelBase<T>>(network.AsTimeSeriesModel());
    }

    private static Matrix<T> Times<T>(int count, Func<int, T> convert)
    {
        var times = new Matrix<T>(count, 1);
        for (int i = 0; i < count; i++) times[i, 0] = convert(i);
        return times;
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void ARisingSeries_KeepsItsSmallChangesInHalf(string name)
    {
        // Half has a step of 2 to 8 where the series starts, and of 32 at the level it ends on, which is the level the
        // detrended series has everywhere.
        Half[] series = Enumerable.Range(0, Length).Select(t => (Half)(1000 + 600.0 * t + 12 * Math.Sin(t))).ToArray();
        var exact = Create<double>(name);
        exact.Train(Times<double>(Length, i => i), new Vector<double>(Array.ConvertAll(series, value => (double)value)));
        var half = Create<Half>(name);
        half.Train(Times(Length, i => (Half)i), new Vector<Half>(series));
        // The same weights, so that only the arithmetic around the network differs.
        half.SetParameters(new Vector<Half>(Array.ConvertAll(exact.GetParameters().ToArray(), value => (Half)value)));

        double[] expected = exact.Predict(Times<double>(Length, i => i)).ToArray();
        Half[] actual = half.Predict(Times(Length, i => (Half)i)).ToArray();

        int[] early = Enumerable.Range(1, Length - 1).Where(t => expected[t] < 16000).ToArray();
        Assert.True(early.Length > 15, "The fixture has too few early values.");
        double worst = early.Max(t => Math.Abs(expected[t] - (double)actual[t]));
        Assert.True(worst <= 6, $"Half is {worst} away from double where its step is at most 8.");
    }

    [Theory]
    [MemberData(nameof(ModelsAndDeepAR))]
    public void ASeriesThatLeavesHalfWithoutItsTrend_StillTrains(string name)
    {
        // About 71,700 is left of the first value once the slope of about 693 is taken out.
        var series = new Vector<Half>(Enumerable.Range(0, 90).Select(t => (Half)(t == 0 ? 10000 : 500 + 700 * t)).ToArray());
        var model = Create<Half>(name);
        model.Train(Times(90, i => (Half)i), series);

        // The series ends at 62,800.
        Assert.All(model.Forecast(series, 2).ToArray(), value => Assert.InRange((double)value, 55000, 65504));
    }

    [Theory]
    [MemberData(nameof(ModelsAndDeepAR))]
    public void ALevelNearTheEndOfHalf_IsForecastAsInDouble(string name)
    {
        // Steps of 32, the smallest Half has at this level.
        Half[] series = Enumerable.Range(0, Length).Select(t => (Half)(60000 + 32 * (t % 7 - 3))).ToArray();
        var exact = Create<double>(name);
        exact.Train(Times<double>(Length, i => i), new Vector<double>(Array.ConvertAll(series, value => (double)value)));
        var half = Create<Half>(name);
        half.Train(Times(Length, i => (Half)i), new Vector<Half>(series));
        half.SetParameters(new Vector<Half>(Array.ConvertAll(exact.GetParameters().ToArray(), value => (Half)value)));

        double[] expected = exact.Forecast(new Vector<double>(Array.ConvertAll(series, value => (double)value)), 2).ToArray();
        Half[] actual = half.Forecast(new Vector<Half>(series), 2).ToArray();

        // Half of Half's step, and what the network's own arithmetic adds. DeepAR divides by the level instead of taking
        // it out, so its network works with steps of about a thousandth of the level.
        double tolerance = name == "DeepAR" ? 200 : 20;
        for (int h = 0; h < 2; h++) Assert.InRange((double)actual[h], expected[h] - tolerance, expected[h] + tolerance);
    }
}
#endif
