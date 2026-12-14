using System;
using System.Collections.Generic;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Exact answers for the Prophet model (Taylor and Letham 2018): y(t) = g(t) + s(t) with the piecewise-linear
/// trend g(t) = m + k·t + Σ_j δ_j·max(0, t - s_j) and the Fourier seasonality
/// s(t) = Σ_n a_n·cos(2πnt/P) + b_n·sin(2πnt/P), evaluated by hand at chosen parameters; and the MAP fit on an
/// exactly linear series, which with Prophet's target scaling (divide by the range) and time scaling
/// (to [0, 1]) undone must give back the line and continue it.
/// </summary>
/// <remarks>
/// Each component (the changepoint times s_j, δ_j, k, m, the seasonal (a_1, b_1, a_2, b_2, ...) coefficients) is
/// read and written at the offset the model's ParameterLayout gives for its field; m and k are in the data's
/// units (k per unit of the time column).
/// </remarks>
public class ProphetModelExactAnswerTests
{
    private const int N = 12;

    // The offset of a named component in the parameter vector, read from the model's own layout.
    private static int Offset(AiDotNet.TimeSeries.TimeSeriesModelBase<double> model, string field) =>
        checked((int)model.ParameterLayout.Slots.First(s => s.StableId.EndsWith("::" + field, StringComparison.Ordinal)).Offset!.Value);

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
        // Changepoints at t = 3 and 6, one period P = 5 (2·5 <= the span 11) with FourierOrder 2, so
        // min(2, floor(5/2)) = 2 harmonics and 10 parameters: s1, s2, δ1, δ2, k, m, a1, b1, a2, b2.
        var model = Train(
            new ProphetOptions<double, Matrix<double>, Vector<double>>
            {
                Changepoints = new List<double> { 3.0, 6.0 },
                SeasonalPeriods = new List<int> { 5 },
                FourierOrder = 2,
                OptimizeParameters = false,
            },
            0.0, 1.0, t => Math.Sin(t) + 0.1 * t * t);

        double m = 1.5, k = 0.75, d1 = -0.5, d2 = 1.25, a1 = 2.0, b1 = -1.0, a2 = 0.5, b2 = 0.3;
        var parameters = model.GetParameters();
        Assert.Equal(10, parameters.Length);
        int cpTimes = Offset(model, "_changepointTimes"), delta = Offset(model, "_delta"),
            season = Offset(model, "_seasonalComponents");
        Assert.Equal(3.0, parameters[cpTimes]);
        Assert.Equal(6.0, parameters[cpTimes + 1]);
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
            double trend = m + k * t + d1 * Math.Max(0.0, t - 3.0) + d2 * Math.Max(0.0, t - 6.0);
            double season = 0.0;
            double[] a = { a1, a2 }, b = { b1, b2 };
            for (int n = 1; n <= 2; n++)
            {
                season += a[n - 1] * Math.Cos(2.0 * Math.PI * n * t / 5.0) + b[n - 1] * Math.Sin(2.0 * Math.PI * n * t / 5.0);
            }

            return trend + season;
        }

        // Before, between and after the changepoints. Tolerance 1e-12: a handful of double operations on O(10) values.
        double[] times = { 2.0, 4.5, 7.25, 13.0 };
        var input = new Matrix<double>(times.Length, 1);
        for (int i = 0; i < times.Length; i++) input[i, 0] = times[i];
        var predicted = model.Predict(input);
        for (int i = 0; i < times.Length; i++)
        {
            Assert.Equal(Expected(times[i]), predicted[i], 1e-12);
        }

        // Spot value by hand: t = 7.25 -> trend 1.5 + 5.4375 - 2.125 + 1.5625 = 6.375.
        Assert.Equal(6.375, m + k * 7.25 + d1 * 4.25 + d2 * 1.25, 1e-12);

        // Forecast after a 12-step history reads the curve at t = 12, 13.
        var forecast = model.Forecast(new Vector<double>(N), 2);
        Assert.Equal(Expected(12.0), forecast[0], 1e-12);
        Assert.Equal(Expected(13.0), forecast[1], 1e-12);
    }

    [Fact]
    public void Exactly_linear_series_is_fitted_and_continued_exactly()
    {
        // y = 3 + 2t at t = 10, 10.5, ..., 15.5. The target scale is the range 11 and time is scaled by the span
        // 5.5 from tMin = 10; undoing both must give m = 3, k = 2. The default 10 changepoints carry a Laplace
        // prior and the line is fitted with zero residual at δ = 0, so every δ is 0. No calendar period fits a
        // span of 5.5 and detection is off, so there is no seasonality.
        var model = Train(
            new ProphetOptions<double, Matrix<double>, Vector<double>> { AutoDetectSeasonality = false },
            10.0, 0.5, t => 3.0 + 2.0 * t);

        // Tolerance 1e-8: the MAP solve is a least-squares fit with penalty rows, exact up to its round-off.
        var parameters = model.GetParameters();
        // [10 changepoint times, 10 δ, k, m]: the times are evenly spread over the first 80% of the span.
        Assert.Equal(10 + 10 + 2, parameters.Length);
        int cpTimes = Offset(model, "_changepointTimes"), delta = Offset(model, "_delta");
        for (int j = 0; j < 10; j++) Assert.Equal(10.0 + 0.44 * (j + 1), parameters[cpTimes + j], 1e-12);
        for (int j = 0; j < 10; j++) Assert.Equal(0.0, parameters[delta + j], 1e-8);
        Assert.Equal(2.0, parameters[Offset(model, "_k")], 1e-8);
        Assert.Equal(3.0, parameters[Offset(model, "_m")], 1e-8);

        // The steps after the 12-observation history are t = 16, 16.5, 17: y = 35, 36, 37.
        var forecast = model.Forecast(new Vector<double>(N), 3);
        Assert.Equal(35.0, forecast[0], 1e-8);
        Assert.Equal(36.0, forecast[1], 1e-8);
        Assert.Equal(37.0, forecast[2], 1e-8);
    }
}
