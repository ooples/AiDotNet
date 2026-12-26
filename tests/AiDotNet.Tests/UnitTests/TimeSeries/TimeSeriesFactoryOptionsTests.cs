using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Factories;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>Base options reach every time series model, and a setting a model would not read is refused.</summary>
public class TimeSeriesFactoryOptionsTests
{
    private static ITimeSeriesModel<double> Create(TimeSeriesModelType type, int lags = 2, int period = 12)
        => TimeSeriesModelFactory<double, Matrix<double>, Vector<double>>.CreateModel(
            type, new TimeSeriesRegressionOptions<double> { LagOrder = lags, SeasonalPeriod = period, IncludeTrend = true });

    private static double[] Monthly(int n)
    {
        var random = new Random(11);
        return Enumerable.Range(0, n)
            .Select(t => 100.0 + 0.5 * t + 10.0 * Math.Sin(2.0 * Math.PI * t / 12.0) + random.NextDouble()).ToArray();
    }

    private static Matrix<double> Times(int n)
    {
        var x = new Matrix<double>(n, 1);
        for (int t = 0; t < n; t++) x[t, 0] = t;
        return x;
    }

    [Theory]
    [InlineData(TimeSeriesModelType.MA)]
    [InlineData(TimeSeriesModelType.ARMA)]
    [InlineData(TimeSeriesModelType.AutoRegressive)]
    [InlineData(TimeSeriesModelType.VAR)]
    [InlineData(TimeSeriesModelType.VARMA)]
    [InlineData(TimeSeriesModelType.ARIMAX)]
    [InlineData(TimeSeriesModelType.DynamicRegressionWithARIMAErrors)]
    [InlineData(TimeSeriesModelType.TransferFunctionModel)]
    [InlineData(TimeSeriesModelType.InterventionAnalysis)]
    [InlineData(TimeSeriesModelType.GARCH)]
    [InlineData(TimeSeriesModelType.NeuralNetworkARIMA)]
    [InlineData(TimeSeriesModelType.UnobservedComponentsModel)]
    [InlineData(TimeSeriesModelType.BayesianStructuralTimeSeriesModel)]
    [InlineData(TimeSeriesModelType.TBATS)]
    [InlineData(TimeSeriesModelType.STLDecomposition)]
    [InlineData(TimeSeriesModelType.SpectralAnalysis)]
    public void Base_options_build_a_model_that_trains_and_keeps_its_predictions_when_restored(TimeSeriesModelType type)
    {
        const int n = 96;
        ITimeSeriesModel<double> model = Create(type);
        model.Train(Times(n), new Vector<double>(Monthly(n)));
        double[] expected = model.Predict(Times(n)).ToArray();
        Assert.All(expected, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));

        ITimeSeriesModel<double> restored = Create(type);
        restored.Deserialize(model.Serialize());
        double[] actual = restored.Predict(Times(n)).ToArray();
        for (int t = 0; t < n; t++) Assert.Equal(expected[t], actual[t], 8);
    }

    [Fact]
    public void Lag_order_and_period_reach_the_setting_each_model_reads()
    {
        TOptions Options<TOptions>(TimeSeriesModelType type) => Assert.IsType<TOptions>(
            Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(Create(type, 3)).GetOptions());

        Assert.Equal(3, Options<ARIMAOptions<double>>(TimeSeriesModelType.ARIMA).P);
        Assert.Equal(3, Options<SARIMAOptions<double>>(TimeSeriesModelType.SARIMA).P);
        Assert.Equal(3, Options<ARMAOptions<double>>(TimeSeriesModelType.ARMA).AROrder);
        Assert.Equal(3, Options<MAModelOptions<double>>(TimeSeriesModelType.MA).MAOrder);
        Assert.Equal(3, Options<VARModelOptions<double>>(TimeSeriesModelType.VAR).Lag);
        Assert.Equal(3, Options<VARMAModelOptions<double>>(TimeSeriesModelType.VARMA).Lag);
        Assert.Equal(3, Options<ARIMAXModelOptions<double>>(TimeSeriesModelType.ARIMAX).AROrder);
        Assert.Equal(3, Options<NeuralNetworkARIMAOptions<double>>(TimeSeriesModelType.NeuralNetworkARIMA).AROrder);
        Assert.Equal(new[] { 12 }, Options<TBATSModelOptions<double>>(TimeSeriesModelType.TBATS).SeasonalPeriods);
        Assert.True(Options<ARModelOptions<double>>(TimeSeriesModelType.AutoRegressive).AutoDetectSeasonality);
    }

    [Fact]
    public void A_setting_the_model_would_not_read_is_refused()
    {
        var y = new Vector<double>(Monthly(60));
        var smoothing = Assert.Throws<ArgumentException>(() => new ExponentialSmoothingModel<double>(
            new ExponentialSmoothingOptions<double> { SeasonalPeriod = 12 }).Train(Times(60), y));
        Assert.Contains("Seasonality", smoothing.Message);

        var arima = Assert.Throws<ArgumentException>(() => new ARIMAModel<double>(
            new ARIMAOptions<double> { P = 1, LagOrder = 5 }).Train(Times(60), y));
        Assert.Contains("Set P", arima.Message);
        Assert.Throws<ArgumentException>(() => new SARIMAModel<double>(
            new SARIMAOptions<double> { P = 1, LagOrder = 5 }).Train(Times(60), y));
    }
}
