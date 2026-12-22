using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Exponential smoothing on the monthly airline passengers series (1949-1960): fitted on the first 120 months
/// and scored on the last 24, against statsmodels 0.14 with estimated initialization on the same months.
/// </summary>
/// <remarks>
/// The trend forecast fell from 333 to 240 on a series that rises (#2766). The search for the smoothing factors
/// scored each forecast against the observation before the one it predicted, the starting trend was the first
/// difference of the series, and the forecast fed its own values back through the smoothing updates.
/// </remarks>
public class ExponentialSmoothingForecastTests
{
    private const int TrainLength = 120;

    private static readonly double[] Airline =
    {
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
        145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
        196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
        242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
        315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
        360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405, 417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
    };

    [Fact]
    public void Trend_forecast_follows_the_trend_as_holts_method_does()
    {
        // statsmodels Holt: alpha 1, beta 0, trend 1.89 a month; forecasts 338.9, 359.7 and 382.4 at steps 1, 12
        // and 24; MAPE 0.184.
        var model = Fit(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive }, TrainLength);

        var forecast = model.Forecast(Series(TrainLength), 24).ToArray();

        Assert.True(Mape(forecast, TrainLength) <= 0.19, $"MAPE {Mape(forecast, TrainLength):F3} exceeds 0.19.");
        for (int h = 1; h < forecast.Length; h++) Assert.True(forecast[h] > forecast[h - 1], "The forecast of a rising series falls.");
        AssertWithin(338.891, forecast[0], 0.02);
        AssertWithin(359.689, forecast[11], 0.02);
        AssertWithin(382.378, forecast[23], 0.02);
    }

    [Fact]
    public void Predict_past_the_training_series_is_the_same_forecast()
    {
        var model = Fit(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive }, TrainLength);

        var forecast = model.Forecast(Series(TrainLength), 24).ToArray();
        var predicted = model.Predict(new Matrix<double>(24, 1)).ToArray();

        for (int h = 0; h < 24; h++) AssertWithin(forecast[h], predicted[h], 1e-3);
    }

    [Fact]
    public void Seasonal_forecast_matches_holt_winters()
    {
        // statsmodels additive trend, multiplicative season of 12: MAPE 0.064.
        var model = Fit(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive, SeasonalPeriod = 12, Seasonality = SeasonalComponent.Auto, FitHorizon = 12 }, TrainLength);

        var forecast = model.Forecast(Series(TrainLength), 24).ToArray();

        Assert.True(Mape(forecast, TrainLength) <= 0.07, $"MAPE {Mape(forecast, TrainLength):F3} exceeds 0.07.");
    }

    [Fact]
    public void Seasonal_forecast_starts_in_the_season_the_series_stopped_in()
    {
        // 126 months: the series stops half way through a year, so the first forecast is a July.
        const int length = 126;
        var model = Fit(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive, SeasonalPeriod = 12, Seasonality = SeasonalComponent.Auto, FitHorizon = 12 }, length);

        var forecast = model.Forecast(Series(length), 18).ToArray();
        var predicted = model.Predict(new Matrix<double>(18, 1)).ToArray();

        Assert.True(Mape(forecast, length) <= 0.08, $"MAPE {Mape(forecast, length):F3} exceeds 0.08.");
        Assert.True(Mape(predicted, length) <= 0.08, $"Predict MAPE {Mape(predicted, length):F3} exceeds 0.08.");
    }

    [Fact]
    public void Level_only_forecast_is_flat_at_the_last_level()
    {
        // statsmodels simple exponential smoothing: 337.0 at every step.
        var model = Fit(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.None }, TrainLength);

        var forecast = model.Forecast(Series(TrainLength), 24).ToArray();

        Assert.All(forecast, value => AssertWithin(forecast[0], value, 1e-9));
        AssertWithin(337.0, forecast[0], 0.02);
    }

    [Fact]
    public void A_straight_line_is_continued_exactly()
    {
        var y = new Vector<double>(60);
        for (int t = 0; t < 60; t++) y[t] = 50.0 + 2.5 * t;
        var model = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive });
        model.Train(new Matrix<double>(60, 1), y);

        var forecast = model.Forecast(y, 12).ToArray();

        for (int h = 0; h < 12; h++) Assert.Equal(50.0 + 2.5 * (60 + h), forecast[h], 6);
    }

    [Fact]
    public void Forecast_continues_the_history_it_is_given()
    {
        // The same model asked about a history a thousand higher forecasts a thousand higher: the state is the
        // history's, the smoothing factors the fit's.
        var model = Fit(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive }, TrainLength);
        var history = Series(TrainLength);
        var raised = new Vector<double>(TrainLength);
        for (int t = 0; t < TrainLength; t++) raised[t] = history[t] + 1000.0;

        var forecast = model.Forecast(history, 12).ToArray();
        var raisedForecast = model.Forecast(raised, 12).ToArray();

        for (int h = 0; h < 12; h++) AssertWithin(forecast[h] + 1000.0, raisedForecast[h], 0.005);
    }

    [Fact]
    public void A_saved_model_forecasts_the_same()
    {
        var options = new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive, SeasonalPeriod = 12, Seasonality = SeasonalComponent.Auto, FitHorizon = 12 };
        var model = Fit(options, TrainLength);
        var expected = model.Forecast(Series(TrainLength), 12).ToArray();

        var restored = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive, SeasonalPeriod = 12, Seasonality = SeasonalComponent.Auto, FitHorizon = 12 });
        restored.Deserialize(model.Serialize());

        var actual = restored.Forecast(Series(TrainLength), 12).ToArray();
        for (int h = 0; h < 12; h++) Assert.Equal(expected[h], actual[h], 8);
        var predicted = restored.Predict(new Matrix<double>(12, 1)).ToArray();
        for (int h = 0; h < 12; h++) AssertWithin(expected[h], predicted[h], 1e-3);
    }

    [Fact]
    public void Fit_horizon_chooses_between_the_one_step_fit_and_the_season_fit()
    {
        var oneStep = Fit(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive, SeasonalPeriod = 12, Seasonality = SeasonalComponent.Auto, FitHorizon = 1 }, TrainLength);
        var season = Fit(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive, SeasonalPeriod = 12, Seasonality = SeasonalComponent.Auto, FitHorizon = 12 }, TrainLength);

        double InSample(ExponentialSmoothingModel<double> model)
        {
            var fitted = model.Predict(new Matrix<double>(TrainLength, 1)).ToArray();
            return fitted.Select((value, t) => (value - Airline[t]) * (value - Airline[t])).Sum();
        }

        // The one-step fit is the better fit one step ahead; the season fit is the better forecast two years out.
        Assert.True(InSample(oneStep) < InSample(season));
        Assert.True(
            Mape(season.Forecast(Series(TrainLength), 24).ToArray(), TrainLength)
            < Mape(oneStep.Forecast(Series(TrainLength), 24).ToArray(), TrainLength));
    }

    [Fact]
    public void A_fit_horizon_below_one_is_refused()
    {
        var model = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive, FitHorizon = 0 });

        Assert.ThrowsAny<ArgumentException>(() => model.Train(new Matrix<double>(TrainLength, 1), Series(TrainLength)));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-0.1)]
    [InlineData(1.5)]
    public void A_grid_step_outside_its_range_is_refused(double step)
    {
        var model = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double> { TrendComponent = TrendComponent.Additive, GridSearchStep = step });

        Assert.ThrowsAny<ArgumentException>(() => model.Train(new Matrix<double>(TrainLength, 1), Series(TrainLength)));
    }

    private static ExponentialSmoothingModel<double> Fit(ExponentialSmoothingOptions<double> options, int length)
    {
        var model = new ExponentialSmoothingModel<double>(options);
        model.Train(new Matrix<double>(length, 1), Series(length));
        return model;
    }

    private static Vector<double> Series(int length)
    {
        var y = new Vector<double>(length);
        for (int t = 0; t < length; t++) y[t] = Airline[t];
        return y;
    }

    private static double Mape(double[] forecast, int start)
    {
        double total = 0.0;
        for (int h = 0; h < forecast.Length; h++) total += Math.Abs(forecast[h] - Airline[start + h]) / Airline[start + h];
        return total / forecast.Length;
    }

    private static void AssertWithin(double expected, double actual, double relative)
    {
        Assert.True(
            Math.Abs(expected - actual) <= relative * Math.Max(1.0, Math.Abs(expected)),
            $"Expected {expected}, got {actual} (allowed relative difference {relative}).");
    }
}
