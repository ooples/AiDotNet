using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Issue #2915 items 1 and 2. (1) N-BEATS / N-HiTS <c>Forecast(history, steps)</c> handed <c>PredictSingle</c> lag
/// features, which it replaced with the training-series tail, so the forecast was one value repeated whatever the
/// history. (2) DLinear / NLinear / TiDE / TFT train on the series with its fitted trend removed; <c>Forecast</c>
/// took it out and put it back, but <c>PredictSingle(window)</c> and <c>Predict(lookback, horizon)</c> fed the raw
/// window (DLinear, NLinear, TiDE) or held the trend at the training end (TFT). On the trend 0.05 t + 3 (240 points,
/// lookback 24, horizon 6) <c>Predict(last 24, 6)</c> must equal <c>Forecast(history, 6)</c>, which is the truth
/// 15.00 .. 15.25 (before: DLinear 14.40 .. 14.50, NLinear diverging to 202, TiDE 14.72 .. 14.83, TFT flat 15.00).
/// </summary>
public class WindowForecastConsistencyIssue2915Tests
{
    private const int N = 240;
    private const int Lookback = 24;
    private const int Horizon = 6;

    private static (Matrix<double> X, Vector<double> Y) Series(Func<int, double> f)
    {
        var x = new Matrix<double>(N, 1);
        var y = new Vector<double>(N);
        for (int t = 0; t < N; t++)
        {
            x[t, 0] = t;
            y[t] = f(t);
        }

        return (x, y);
    }

    private static double Trend(int t) => 0.05 * t + 3.0;

    private static double Sine(int t) => Math.Sin(2 * Math.PI * t / 12.0) + 2.0;

    public static TheoryData<string> TrendModels => new() { "DLinear", "NLinear", "TiDE", "TFT" };

    private static TimeSeriesModelBase<double> CreateTrendModel(string name) => name switch
    {
        "DLinear" => new DLinearModel<double>(new DLinearOptions<double> { LookbackWindow = Lookback, ForecastHorizon = Horizon, Epochs = 20, Seed = 42 }),
        "NLinear" => new NLinearModel<double>(new NLinearOptions<double> { LookbackWindow = Lookback, ForecastHorizon = Horizon, Epochs = 20, Seed = 42 }),
        "TiDE" => new TiDEModel<double>(new TiDEOptions<double> { LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenSize = 16, DecoderOutputDim = 16, TemporalDecoderHiddenSize = 32, DropoutRate = 0.1, LearningRate = 1e-3, BatchSize = 32, Epochs = 10, Seed = 42 }),
        "TFT" => new TemporalFusionTransformer<double>(new TemporalFusionTransformerOptions<double>
        {
            LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenSize = 16, NumAttentionHeads = 2, NumLayers = 1, Epochs = 5, Seed = 42,
        }),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    [Theory]
    [MemberData(nameof(TrendModels))]
    [Trait("category", "integration")]
    public void WindowPredict_OnTrend_EqualsForecastAndTracksTruth(string name)
    {
        var (x, y) = Series(Trend);
        var model = CreateTrendModel(name);
        model.Train(x, y);

        Vector<double> lastWindow = y.GetSubVector(N - Lookback, Lookback);
        Vector<double> viaForecast = model.Forecast(y, Horizon);
        Vector<double> viaWindow = model.Predict(lastWindow, Horizon);
        double single = model.PredictSingle(lastWindow);

        Assert.Equal(Horizon, viaWindow.Length);
        for (int h = 0; h < Horizon; h++)
        {
            Assert.Equal(viaForecast[h], viaWindow[h], 9);
            // Truth 15.00, 15.05, ..., 15.25; the detrended series is a constant the network learns.
            Assert.InRange(viaWindow[h], Trend(N + h) - 0.25, Trend(N + h) + 0.25);
        }

        Assert.Equal(viaForecast[0], single, 9);
        // The trend advances with the step: the window path is not flat.
        Assert.True(viaWindow[Horizon - 1] - viaWindow[0] > 0.1,
            $"{name}: Predict(window, {Horizon}) went from {viaWindow[0]} to {viaWindow[Horizon - 1]}; the trend adds 0.25.");
    }

    public static TheoryData<string> DirectModels => new() { "NBEATS", "NHiTS" };

    private static TimeSeriesModelBase<double> CreateDirectModel(string name) => name switch
    {
        "NBEATS" => new NBEATSModel<double>(new NBEATSModelOptions<double>
        {
            LookbackWindow = Lookback, ForecastHorizon = Horizon, Epochs = 5, Seed = 42, NumStacks = 2, HiddenLayerSize = 32, NumHiddenLayers = 2,
        }),
        "NHiTS" => new NHiTSModel<double>(new NHiTSOptions<double>
        {
            LookbackWindow = Lookback, ForecastHorizon = Horizon, Epochs = 5, Seed = 42, HiddenLayerSize = 32,
        }),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    [Theory]
    [MemberData(nameof(DirectModels))]
    [Trait("category", "integration")]
    public void Forecast_ReadsTheHistory_NotTheTrainingTail(string name)
    {
        var (x, y) = Series(Sine);
        var model = CreateDirectModel(name);
        model.Train(x, y);

        Vector<double> lastWindow = y.GetSubVector(N - Lookback, Lookback);
        Vector<double> viaForecast = model.Forecast(y, Horizon);
        Vector<double> direct = model.Predict(lastWindow, Horizon);
        for (int h = 0; h < Horizon; h++) Assert.Equal(direct[h], viaForecast[h], 9);

        // Before the fix every step was the same value (1.975 six times for N-BEATS in the issue).
        double spread = viaForecast.Max() - viaForecast.Min();
        Assert.True(spread > 1e-3, $"{name}: Forecast(history, {Horizon}) is flat ({viaForecast[0]} every step).");

        // A different history gives a different forecast (it was the training tail's, whatever was passed).
        var shifted = new Vector<double>(N);
        for (int t = 0; t < N; t++) shifted[t] = Sine(t + 3);
        Vector<double> other = model.Forecast(shifted, Horizon);
        Assert.Equal(model.Predict(shifted.GetSubVector(N - Lookback, Lookback), Horizon)[0], other[0], 9);
        Assert.NotEqual(viaForecast[0], other[0], 6);

        // Past the horizon the forecast continues from its own forecasts: the first block is unchanged.
        Vector<double> longer = model.Forecast(y, Horizon + 4);
        Assert.Equal(Horizon + 4, longer.Length);
        for (int h = 0; h < Horizon; h++) Assert.Equal(viaForecast[h], longer[h], 9);
    }

    [Theory]
    [MemberData(nameof(DirectModels))]
    [Trait("category", "integration")]
    public void PredictSingle_ShortInput_IsRejected_NotReplacedByTrainingTail(string name)
    {
        var (x, y) = Series(Sine);
        var model = CreateDirectModel(name);
        model.Train(x, y);

        Assert.Throws<ArgumentException>(() => model.PredictSingle(new Vector<double>(new[] { 1.0, 2.0 })));
        Assert.Throws<ArgumentException>(() => model.Forecast(y.GetSubVector(0, Lookback - 1), Horizon));
        if (name == "NHiTS")
        {
            // Rows of windows shorter than the lookback were all forecast from the training tail too.
            Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(3, Lookback - 5)));
        }
    }
}
