using System;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Regression tests for issue #2766: forecasts on the Box-Jenkins airline passengers series
/// (series G, 144 monthly totals, 1949-1960). Train on the first 120 months, call
/// Forecast(history, 24) and score the 24 held-out months by MAPE against the reference score
/// measured with statsmodels 0.15 / Prophet 1.5 on the same split (tolerance 0.05 absolute).
/// </summary>
public class AirlinePassengersForecastTests
{
    private const int TrainSize = 120;
    private const int Horizon = 24;
    private const double Tolerance = 0.05;

    private readonly ITestOutputHelper _output;

    public AirlinePassengersForecastTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static readonly double[] AirlinePassengers =
    {
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
        115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
        145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
        171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
        196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
        204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
        242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
        284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
        315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
        340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
        360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
        417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
    };

    private static (Matrix<double> x, Vector<double> y) TrainingData()
    {
        var x = new Matrix<double>(TrainSize, 1);
        var y = new Vector<double>(TrainSize);
        for (int i = 0; i < TrainSize; i++)
        {
            x[i, 0] = i;
            y[i] = AirlinePassengers[i];
        }

        return (x, y);
    }

    private static double HeldOutMape(Vector<double> forecast)
    {
        Assert.Equal(Horizon, forecast.Length);
        double sum = 0;
        for (int i = 0; i < Horizon; i++)
        {
            double actual = AirlinePassengers[TrainSize + i];
            Assert.True(!double.IsNaN(forecast[i]) && !double.IsInfinity(forecast[i]), $"forecast for month {TrainSize + i} is {forecast[i]}");
            sum += Math.Abs((actual - forecast[i]) / actual);
        }

        return sum / Horizon;
    }

    [Fact]
    public void ExponentialSmoothing_HoltTrend_ForecastMatchesStatsmodels()
    {
        // statsmodels ExponentialSmoothing(train, trend="add", seasonal=None).fit().forecast(24)
        const double statsmodelsMape = 0.1841;
        var (x, y) = TrainingData();
        var model = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>
        {
            TrendComponent = AiDotNet.Enums.TrendComponent.Additive,
        });
        model.Train(x, y);

        var forecast = model.Forecast(y, Horizon);
        double mape = HeldOutMape(forecast);

        // The series trends up; a Holt forecast must not drift down across the horizon.
        Assert.True(forecast[Horizon - 1] > forecast[0], $"forecast drifts down: {forecast[0]:F1} -> {forecast[Horizon - 1]:F1}");
        _output.WriteLine($"ExponentialSmoothing MAPE {mape:F4} (statsmodels {statsmodelsMape:F4})");
        Assert.True(mape <= statsmodelsMape + Tolerance, $"MAPE {mape:F4} vs statsmodels {statsmodelsMape:F4}");
    }

    [Fact]
    public void ExponentialSmoothing_ForecastFromTrainingHistory_MatchesPredictHorizon()
    {
        var (x, y) = TrainingData();
        var model = new ExponentialSmoothingModel<double>();
        model.Train(x, y);

        var forecast = model.Forecast(y, Horizon);
        // Trained on a time index, so Predict answers for the times its rows name: the months after training.
        var future = new Matrix<double>(Horizon, 1);
        for (int i = 0; i < Horizon; i++)
        {
            future[i, 0] = TrainSize + i;
        }

        var predicted = model.Predict(future);
        for (int i = 0; i < Horizon; i++)
        {
            Assert.Equal(predicted[i], forecast[i], 6);
        }
    }

    [Fact]
    public void Prophet_ForecastFromHistory_UsesTimeIndexAndMatchesProphet()
    {
        // prophet.Prophet() fit on the dates of the 120 training months, predicted on the 24 test months
        const double prophetMape = 0.0654;
        var (x, y) = TrainingData();
        var model = ProphetWithYear(12.0);
        model.Train(x, y);

        var forecast = model.Forecast(y, Horizon);

        // Forecast(history, steps) continues the training time axis, so it equals Predict on the
        // next time indices.
        var future = new Matrix<double>(Horizon, 1);
        for (int i = 0; i < Horizon; i++)
        {
            future[i, 0] = TrainSize + i;
        }

        var predicted = model.Predict(future);
        for (int i = 0; i < Horizon; i++)
        {
            Assert.Equal(predicted[i], forecast[i], 6);
        }

        double mape = HeldOutMape(forecast);
        _output.WriteLine($"Prophet MAPE {mape:F4} (Prophet {prophetMape:F4})");
        Assert.True(mape <= prophetMape + Tolerance, $"MAPE {mape:F4} vs Prophet {prophetMape:F4}");
    }

    // Prophet's seasonalities count in units of the time column, so a year of month numbers needs its period.
    private static ProphetModel<double, Matrix<double>, Vector<double>> ProphetWithYear(double period)
        => new(new ProphetOptions<double, Matrix<double>, Vector<double>>
        {
            WeeklySeasonality = false,
            Seasonalities = new System.Collections.Generic.List<ProphetSeasonality> { new() { Name = "year", Period = period, FourierOrder = 5 } },
        });

    [Fact]
    public void Prophet_Forecast_ContinuesNonUnitTimeAxis_AfterSerialization()
    {
        // Times 1000, 1002, ... : the forecast continues at 1000 + 2 * (120 + i), also after a round trip.
        var (x, y) = TrainingData();
        for (int i = 0; i < TrainSize; i++)
        {
            x[i, 0] = 1000 + 2 * i;
        }

        var model = ProphetWithYear(24.0);
        model.Train(x, y);
        var future = new Matrix<double>(Horizon, 1);
        for (int i = 0; i < Horizon; i++)
        {
            future[i, 0] = 1000 + 2 * (TrainSize + i);
        }

        var predicted = model.Predict(future);
        var restored = new ProphetModel<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(model.Serialize());
        var forecast = model.Forecast(y, Horizon);
        var restoredForecast = restored.Forecast(y, Horizon);
        for (int i = 0; i < Horizon; i++)
        {
            Assert.Equal(predicted[i], forecast[i], 6);
            Assert.Equal(predicted[i], restoredForecast[i], 6);
        }
    }
}
