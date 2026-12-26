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

        Assert.Equal(3, Options<VARModelOptions<double>>(TimeSeriesModelType.VAR).Lag);
        Assert.Equal(3, Options<VARMAModelOptions<double>>(TimeSeriesModelType.VARMA).Lag);
        Assert.Equal(3, Options<ARIMAXModelOptions<double>>(TimeSeriesModelType.ARIMAX).AROrder);
        Assert.Equal(3, Options<NeuralNetworkARIMAOptions<double>>(TimeSeriesModelType.NeuralNetworkARIMA).AROrder);
        Assert.Equal(new[] { 12 }, Options<TBATSModelOptions<double>>(TimeSeriesModelType.TBATS).SeasonalPeriods);
        Assert.True(Options<ARModelOptions<double>>(TimeSeriesModelType.AutoRegressive).AutoDetectSeasonality);
    }

    [Theory]
    [InlineData(TimeSeriesModelType.ARIMA)]
    [InlineData(TimeSeriesModelType.SARIMA)]
    public void Base_options_keep_the_automatic_orders_whatever_the_lag_order(TimeSeriesModelType type)
    {
        const int n = 96;
        double[] Forecast(int lags)
        {
            ITimeSeriesModel<double> model = Create(type, lags);
            model.Train(Times(n), new Vector<double>(Monthly(n)));
            return Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(model).Forecast(new Vector<double>(Monthly(n)), 12).ToArray();
        }

        Assert.Equal(Forecast(1), Forecast(12));
    }

    [Fact]
    public void A_saved_model_with_a_setting_that_training_now_refuses_still_loads_and_predicts()
    {
        const int n = 60;
        void Check(TimeSeriesModelBase<double> model, TimeSeriesModelBase<double> restored, Action<TimeSeriesRegressionOptions<double>> set)
        {
            model.Train(Times(n), new Vector<double>(Monthly(n)));
            double[] expected = model.Forecast(new Vector<double>(Monthly(n)), 6).ToArray();
            set(Assert.IsAssignableFrom<TimeSeriesRegressionOptions<double>>(model.GetOptions()));
            restored.Deserialize(model.Serialize());
            double[] actual = restored.Forecast(new Vector<double>(Monthly(n)), 6).ToArray();
            for (int h = 0; h < 6; h++) Assert.Equal(expected[h], actual[h], 8);
        }

        Check(new ARIMAModel<double>(new ARIMAOptions<double> { P = 1 }), new ARIMAModel<double>(), o => o.LagOrder = 5);
        Check(new SARIMAModel<double>(new SARIMAOptions<double> { P = 1 }), new SARIMAModel<double>(), o => o.LagOrder = 5);
        Check(new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>()),
            new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>()), o => o.SeasonalPeriod = 12);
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
