using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// N-BEATS trains on the series less its fitted trend (<see cref="TimeSeriesRegressionOptions{T}.Trend"/>) and puts the
/// trend back in every forecast.
/// </summary>
public class NBEATSTrendTests
{
    [Fact]
    public void Trend_IsTakenOutBeforeTraining_AndPutBackInEveryForecast()
    {
        // Adding a straight line to the series must add exactly that line to the forecasts, however little is trained.
        const double slope = 2.5;
        const int n = 90;
        var plain = Fitted(0.0, n);
        var rising = Fitted(slope, n);
        var a = plain.Forecast(Series(0.0, n), 7);
        var b = rising.Forecast(Series(slope, n), 7);
        for (int h = 0; h < 7; h++) Assert.Equal(a[h] + slope * (n + h), b[h], 6);

        // A history that runs on past the training series.
        a = plain.Forecast(Series(0.0, n + 25), 7);
        b = rising.Forecast(Series(slope, n + 25), 7);
        for (int h = 0; h < 7; h++) Assert.Equal(a[h] + slope * (n + 25 + h), b[h], 6);

        // The time-index table: training rows, and rows past the training series.
        var times = new Matrix<double>(n, 1);
        for (int i = 0; i < n; i++) times[i, 0] = i + 10;
        var c = plain.Predict(times);
        var d = rising.Predict(times);
        for (int i = 0; i < n; i++) Assert.Equal(c[i] + slope * (i + 10), d[i], 6);
    }

    private static NBEATSModelOptions<double> Options() => new()
    {
        NumStacks = 2, HiddenLayerSize = 8, LookbackWindow = 6, ForecastHorizon = 3, Epochs = 40, BatchSize = 16, Seed = 3
    };

    private static Vector<double> Series(double slope, int n)
        => new(Enumerable.Range(0, n).Select(i => slope * i + Math.Sin(i * 0.7) + 0.3 * Math.Cos(i * 1.9)).ToArray());

    private static NBEATSModel<double> Fitted(double slope, int n)
    {
        var options = Options();
        options.Trend = AutoRegressiveTrend.ConstantAndLinear;
        options.Epochs = 5;
        var x = new Matrix<double>(n, 1);
        for (int i = 0; i < n; i++) x[i, 0] = i;
        var model = new NBEATSModel<double>(options);
        model.Train(x, Series(slope, n));
        return model;
    }
}
