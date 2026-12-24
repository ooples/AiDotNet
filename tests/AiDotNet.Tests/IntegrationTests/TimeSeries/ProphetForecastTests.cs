using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// The Prophet model on the monthly airline passengers series (1949-1960), fitted on the first 120 months and scored on the
/// last 24. prophet has a 24-month error of 6.54% on these months, and of 5.8% with multiplicative seasonality.
/// </summary>
/// <remarks>
/// Prophet's seasonalities count days. Months numbered 0, 1, 2, ... therefore need a seasonality with a period of 12; the
/// model used to guess such a cycle from the data, which prophet does not.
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

    [Theory]
    [InlineData(ProphetComponentMode.Additive, 0.066)]
    [InlineData(ProphetComponentMode.Multiplicative, 0.059)]
    public void Forecast_of_the_coming_months_is_as_accurate_as_prophets(ProphetComponentMode mode, double limit)
    {
        Func<int, double> month = t => new DateTime(1949, 1, 1).AddMonths(t).ToOADate();
        var model = Fit(new ProphetOptions<double, Matrix<double>, Vector<double>> { SeasonalityMode = mode }, month);

        double error = Mape(model.Predict(Times(month, TrainLength, 24)).ToArray());
        Assert.True(error <= limit, $"MAPE {error:F4} exceeds {limit}.");
    }

    [Fact]
    public void Months_numbered_by_an_index_take_a_seasonality_of_twelve()
    {
        var model = Fit(ByIndex(), t => t);

        double[] forecast = model.Forecast(Series(), 24).ToArray();

        Assert.Equal(24, forecast.Length);
        Assert.True(Mape(forecast) <= 0.066, $"MAPE {Mape(forecast):F4} exceeds 0.066.");
        // July and August are the peak of every year.
        Assert.True(forecast[6] > forecast[3] && forecast[7] > forecast[10]);
    }

    [Fact]
    public void Forecast_is_predict_at_the_times_after_the_history()
    {
        var model = Fit(ByIndex(), t => t);

        Assert.Equal(model.Predict(Times(t => t, TrainLength, 24)).ToArray(), model.Forecast(Series(), 24).ToArray());
    }

    [Fact]
    public void A_holiday_far_from_every_time_has_no_effect()
    {
        // Times far outside the range of a calendar date, with a holiday configured.
        var options = ByIndex();
        options.Holidays = new List<ProphetHoliday> { new() { Name = "Christmas", Date = new DateTime(2020, 12, 25) } };
        var model = Fit(options, t => 1e7 + t);

        var without = Fit(ByIndex(), t => 1e7 + t);
        double[] expected = without.Forecast(Series(), 12).ToArray(), actual = model.Forecast(Series(), 12).ToArray();
        for (int h = 0; h < 12; h++) Assert.Equal(expected[h], actual[h], 6);
    }

    [Fact]
    public void A_shifted_and_rescaled_series_gives_the_shifted_and_rescaled_forecast_under_minmax_scaling()
    {
        // Dividing by the largest value, prophet's default, does not have this property: the level enters the priors.
        var options = ByIndex();
        options.Scaling = ProphetScaling.MinMax;
        var moved = new Vector<double>(TrainLength);
        for (int t = 0; t < TrainLength; t++) moved[t] = 3.0 * Airline[t] + 500.0;
        var movedModel = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        movedModel.Train(Times(t => t, 0, TrainLength), moved);

        var forecast = Fit(options, t => t).Forecast(Series(), 12).ToArray();
        var movedForecast = movedModel.Forecast(moved, 12).ToArray();

        for (int h = 0; h < 12; h++) Assert.Equal(3.0 * forecast[h] + 500.0, movedForecast[h], 5);
    }

    private static ProphetOptions<double, Matrix<double>, Vector<double>> ByIndex() => new()
    {
        WeeklySeasonality = false,
        Seasonalities = new List<ProphetSeasonality> { new() { Name = "year", Period = 12, FourierOrder = 5 } },
    };

    private static ProphetModel<double, Matrix<double>, Vector<double>> Fit(
        ProphetOptions<double, Matrix<double>, Vector<double>> options, Func<int, double> time)
    {
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(Times(time, 0, TrainLength), Series());
        return model;
    }

    private static Matrix<double> Times(Func<int, double> time, int first, int count)
    {
        var x = new Matrix<double>(count, 1);
        for (int t = 0; t < count; t++) x[t, 0] = time(first + t);
        return x;
    }

    private static Vector<double> Series() => new(Airline.Take(TrainLength).ToArray());

    private static double Mape(double[] forecast)
        => forecast.Select((value, h) => Math.Abs(value - Airline[TrainLength + h]) / Airline[TrainLength + h]).Average();
}
