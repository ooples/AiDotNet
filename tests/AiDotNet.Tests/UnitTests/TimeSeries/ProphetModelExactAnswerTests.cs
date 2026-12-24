using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Exact answers for the Prophet model (Taylor and Letham 2018): the curve
/// S·(m + k·u + Σ_j δ_j·max(0, u - s_j) + Σ_n a_n·sin(2πnt/P) + b_n·cos(2πnt/P)) evaluated by hand at chosen parameters, where
/// u is the time scaled to [0, 1] over the training data, t the days since 1970-01-01 and S the largest absolute value of
/// the series; and the fit of an exactly linear series, which must continue the line.
/// </summary>
/// <remarks>
/// Every parameter is read and written at the offset the model's ParameterLayout gives for its field. As in prophet, they
/// are on the scale of the fit.
/// </remarks>
public class ProphetModelExactAnswerTests
{
    private const int N = 12;

    // The offset of a named component in the parameter vector, read from the model's own layout.
    private static int Offset(AiDotNet.TimeSeries.TimeSeriesModelBase<double> model, string field) =>
        checked((int)(model.ParameterLayout.Slots.First(s => s.StableId.EndsWith("::" + field, StringComparison.Ordinal)).Offset ?? -1));

    private static ProphetModel<double, Matrix<double>, Vector<double>> Train(
        ProphetOptions<double, Matrix<double>, Vector<double>> options, double start, double step, Func<double, double> f)
    {
        var x = new Matrix<double>(N, 1);
        var y = new Vector<double>(N);
        for (int i = 0; i < N; i++)
        {
            x[i, 0] = start + step * i;
            y[i] = f(x[i, 0]);
        }

        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(x, y);
        return model;
    }

    [Fact]
    public void Set_parameters_give_the_hand_computed_trend_and_seasonality()
    {
        // Times 0 to 11, changepoints at 3 and 6, one season of 5 days with two harmonics: 8 parameters. The series ends at
        // its largest value, 22.
        var model = Train(
            new ProphetOptions<double, Matrix<double>, Vector<double>>
            {
                Changepoints = new List<double> { 3.0, 6.0 },
                DailySeasonality = false,
                WeeklySeasonality = false,
                Seasonalities = new List<ProphetSeasonality> { new() { Name = "five days", Period = 5.0, FourierOrder = 2 } },
            },
            0.0, 1.0, t => t * t * 2.0 / 11.0);

        double m = 0.15, k = 0.75, d1 = -0.5, d2 = 1.25, a1 = 0.2, b1 = -0.1, a2 = 0.05, b2 = 0.03;
        var parameters = model.GetParameters();
        Assert.Equal(8, parameters.Length);
        int delta = Offset(model, "_delta"), season = Offset(model, "_seasonalComponents");
        parameters[delta] = d1;
        parameters[delta + 1] = d2;
        parameters[Offset(model, "_k")] = k;
        parameters[Offset(model, "_m")] = m;
        parameters[season] = a1;
        parameters[season + 1] = b1;
        parameters[season + 2] = a2;
        parameters[season + 3] = b2;
        model.SetParameters(parameters);

        double Expected(double t)
        {
            double trend = m + k * t / 11.0 + d1 * Math.Max(0.0, t - 3.0) / 11.0 + d2 * Math.Max(0.0, t - 6.0) / 11.0;
            double angle = 2.0 * Math.PI * (t - 25569.0) / 5.0; // day 25569 is 1970-01-01
            return 22.0 * (trend + a1 * Math.Sin(angle) + b1 * Math.Cos(angle) + a2 * Math.Sin(2.0 * angle) + b2 * Math.Cos(2.0 * angle));
        }

        // Before, between and after the changepoints. The angles are near 32,000, whose last digit is 4e-12.
        double[] times = { 2.0, 4.5, 7.25, 13.0 };
        var input = new Matrix<double>(times.Length, 1);
        for (int i = 0; i < times.Length; i++) input[i, 0] = times[i];
        var predicted = model.Predict(input);
        for (int i = 0; i < times.Length; i++) Assert.Equal(Expected(times[i]), predicted[i], 1e-9);

        // Forecast after a 12-step history reads the curve at t = 12, 13.
        var forecast = model.Forecast(new Vector<double>(N), 2);
        Assert.Equal(Expected(12.0), forecast[0], 1e-9);
        Assert.Equal(Expected(13.0), forecast[1], 1e-9);
    }

    [Fact]
    public void Exactly_linear_series_is_fitted_and_continued_exactly()
    {
        // y = 3 + 2t at t = 10, 10.5, ..., 15.5. The first 80% of 12 rows are 9, which leaves room for 8 changepoints; the
        // line needs none of them. On the scale of the fit (largest value 34, span 5.5) it starts at 23/34 and rises by 11/34.
        var model = Train(
            new ProphetOptions<double, Matrix<double>, Vector<double>> { DailySeasonality = false }, 10.0, 0.5, t => 3.0 + 2.0 * t);

        var parameters = model.GetParameters();
        int delta = Offset(model, "_delta");
        // k, m, 8 changes and the coefficient of prophet's empty feature column.
        Assert.Equal(11, parameters.Length);
        for (int j = 0; j < 8; j++) Assert.Equal(0.0, parameters[delta + j], 1e-8);
        Assert.Equal(11.0 / 34.0, parameters[Offset(model, "_k")], 1e-8);
        Assert.Equal(23.0 / 34.0, parameters[Offset(model, "_m")], 1e-8);

        // The steps after the 12-observation history are t = 16, 16.5, 17: y = 35, 36, 37.
        var forecast = model.Forecast(new Vector<double>(N), 3);
        Assert.Equal(35.0, forecast[0], 1e-8);
        Assert.Equal(36.0, forecast[1], 1e-8);
        Assert.Equal(37.0, forecast[2], 1e-8);
    }
}
