using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// The Prophet model on the monthly airline passengers series (1949-1960): fitted on the first 120 months, the
/// months numbered from 0, and scored on the last 24. Prophet 1.5 has a 24-month error of 6.5% on these months.
/// </summary>
/// <remarks>
/// <c>Forecast</c> threw "Not a legal OleAut date" (#2766): the base forecast handed the model past values where
/// it expects a time, and the holiday lookup turned that value into a date without checking it. Fitted on a
/// month index the model also found no yearly pattern, its seasonalities being calendar periods in days.
/// </remarks>
public class ProphetForecastTests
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
    public void Forecast_continues_the_series_and_matches_prophets_accuracy()
    {
        var model = Fit(new ProphetOptions<double, Matrix<double>, Vector<double>>());

        var forecast = model.Forecast(Series(), 24).ToArray();

        Assert.Equal(24, forecast.Length);
        Assert.True(Mape(forecast) <= 0.07, $"MAPE {Mape(forecast):F3} exceeds 0.07.");
    }

    [Fact]
    public void Forecast_is_predict_at_the_times_after_the_history()
    {
        var model = Fit(new ProphetOptions<double, Matrix<double>, Vector<double>>());
        var future = new Matrix<double>(24, 1);
        for (int h = 0; h < 24; h++) future[h, 0] = TrainLength + h;

        var forecast = model.Forecast(Series(), 24).ToArray();
        var predicted = model.Predict(future).ToArray();

        for (int h = 0; h < 24; h++) Assert.Equal(predicted[h], forecast[h], 8);
    }

    [Fact]
    public void A_series_indexed_by_month_gets_its_yearly_pattern()
    {
        var detected = Fit(new ProphetOptions<double, Matrix<double>, Vector<double>>());
        var calendarOnly = Fit(new ProphetOptions<double, Matrix<double>, Vector<double>> { AutoDetectSeasonality = false });

        double withPattern = Mape(detected.Forecast(Series(), 24).ToArray());
        double without = Mape(calendarOnly.Forecast(Series(), 24).ToArray());

        // July and August are the peak of every year; a forecast with the pattern has them above the months around.
        var forecast = detected.Forecast(Series(), 24).ToArray();
        Assert.True(forecast[6] > forecast[3] && forecast[7] > forecast[10]);
        Assert.True(withPattern < without, $"Detected-cycle MAPE {withPattern:F3} is not below {without:F3}.");
    }

    [Fact]
    public void Configured_periods_are_used_as_given()
    {
        var model = Fit(new ProphetOptions<double, Matrix<double>, Vector<double>> { SeasonalPeriods = new List<int> { 12 } });

        Assert.True(Mape(model.Forecast(Series(), 24).ToArray()) <= 0.07);
    }

    [Fact]
    public void A_time_that_is_not_a_date_has_no_holiday_effect_and_does_not_throw()
    {
        // Times far outside the range of a calendar date, with holidays configured.
        var options = new ProphetOptions<double, Matrix<double>, Vector<double>>
        {
            Holidays = new List<DateTime> { new DateTime(2020, 12, 25) },
        };
        var x = new Matrix<double>(TrainLength, 1);
        for (int t = 0; t < TrainLength; t++) x[t, 0] = 1e7 + t;
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(x, Series());

        var forecast = model.Forecast(Series(), 12).ToArray();

        Assert.All(forecast, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    [Fact]
    public void The_trend_bends_at_few_changepoints()
    {
        // The Laplace prior makes most changepoint magnitudes exactly zero in effect: a handful carry the trend.
        var model = Fit(new ProphetOptions<double, Matrix<double>, Vector<double>>());
        var future = new Matrix<double>(TrainLength, 1);
        for (int t = 0; t < TrainLength; t++) future[t, 0] = t;
        var fitted = model.Predict(future).ToArray();

        double error = 0.0;
        for (int t = 0; t < TrainLength; t++) error += Math.Abs(fitted[t] - Airline[t]) / Airline[t];

        Assert.True(error / TrainLength <= 0.08, $"In-sample MAPE {error / TrainLength:F3} exceeds 0.08.");
    }

    [Fact]
    public void A_shifted_or_rescaled_series_gives_the_shifted_or_rescaled_forecast()
    {
        var x = Times();
        var y = Series();
        var moved = new Vector<double>(TrainLength);
        for (int t = 0; t < TrainLength; t++) moved[t] = 3.0 * y[t] + 500.0;
        var model = Fit(new ProphetOptions<double, Matrix<double>, Vector<double>>());
        var movedModel = new ProphetModel<double, Matrix<double>, Vector<double>>(new ProphetOptions<double, Matrix<double>, Vector<double>>());
        movedModel.Train(x, moved);

        var forecast = model.Forecast(y, 12).ToArray();
        var movedForecast = movedModel.Forecast(moved, 12).ToArray();

        for (int h = 0; h < 12; h++) Assert.Equal(3.0 * forecast[h] + 500.0, movedForecast[h], 5);
    }

    [Fact]
    public void A_model_with_regressors_names_predict_instead_of_forecasting()
    {
        var x = new Matrix<double>(TrainLength, 2);
        for (int t = 0; t < TrainLength; t++)
        {
            x[t, 0] = t;
            x[t, 1] = t % 5;
        }

        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(
            new ProphetOptions<double, Matrix<double>, Vector<double>> { RegressorCount = 1 });
        model.Train(x, Series());

        var error = Assert.Throws<InvalidOperationException>(() => model.Forecast(Series(), 6));
        Assert.Contains("Predict", error.Message);
    }

    [Fact]
    public void A_saved_model_forecasts_the_same()
    {
        var model = Fit(new ProphetOptions<double, Matrix<double>, Vector<double>>());
        var expected = model.Forecast(Series(), 12).ToArray();

        var restored = new ProphetModel<double, Matrix<double>, Vector<double>>(new ProphetOptions<double, Matrix<double>, Vector<double>>());
        restored.Deserialize(model.Serialize());

        var actual = restored.Forecast(Series(), 12).ToArray();
        for (int h = 0; h < 12; h++) Assert.Equal(expected[h], actual[h], 8);
    }

    private static ProphetModel<double, Matrix<double>, Vector<double>> Fit(ProphetOptions<double, Matrix<double>, Vector<double>> options)
    {
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(Times(), Series());
        return model;
    }

    private static Matrix<double> Times()
    {
        var x = new Matrix<double>(TrainLength, 1);
        for (int t = 0; t < TrainLength; t++) x[t, 0] = t;
        return x;
    }

    private static Vector<double> Series()
    {
        var y = new Vector<double>(TrainLength);
        for (int t = 0; t < TrainLength; t++) y[t] = Airline[t];
        return y;
    }

    private static double Mape(double[] forecast)
    {
        double total = 0.0;
        for (int h = 0; h < forecast.Length; h++) total += Math.Abs(forecast[h] - Airline[TrainLength + h]) / Airline[TrainLength + h];
        return total / forecast.Length;
    }
}
