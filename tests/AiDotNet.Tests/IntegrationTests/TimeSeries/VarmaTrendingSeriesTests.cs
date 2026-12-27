using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// On a trending series the least-squares starting values are not stationary, so the likelihood does not exist there.
/// The search used to end without an estimate, and the explosive least-squares fit made the forecasts.
/// </summary>
public class VarmaTrendingSeriesTests
{
    // US real GDP, the first 40 quarters of statsmodels' macrodata.
    private static readonly double[] Series =
    {
        2710.349, 2778.801, 2775.488, 2785.204, 2847.699, 2834.39, 2839.022, 2802.616,
        2819.264, 2872.005, 2918.419, 2977.83, 3031.241, 3064.709, 3093.047, 3100.563,
        3141.087, 3180.447, 3240.332, 3264.967, 3338.246, 3376.587, 3422.469, 3431.957,
        3516.251, 3563.96, 3636.285, 3724.014, 3815.423, 3828.124, 3853.301, 3884.52,
        3918.74, 3919.556, 3950.826, 3980.97, 4063.013, 4131.998, 4160.267, 4178.293,
    };

    // statsmodels 0.15.0, SARIMAX(y, order=(p, 0, 1), trend="c").fit().forecast(12). Before: 4219.45 and 4764.81 for
    // p = 1, 4216.38 and 4716.33 for p = 2.
    [Theory(Timeout = 120000)]
    [InlineData(1, 4182.116, 4156.211)]
    [InlineData(2, 4207.500, 4371.561)]
    public async System.Threading.Tasks.Task Forecast_of_a_trending_series_matches_statsmodels(int lag, double first, double last)
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new VARMAModel<double>(new VARMAModelOptions<double> { Lag = lag, MaLag = 1, OutputDimension = 1 });
        var time = new Matrix<double>(Series.Length, 1);
        for (int t = 0; t < Series.Length; t++) time[t, 0] = t;
        model.Train(time, new Vector<double>(Series));

        Vector<double> forecast = model.Forecast(new Vector<double>(Series), 12);

        Assert.InRange(forecast[0], first - 0.1, first + 0.1);
        Assert.InRange(forecast[11], last - 1.0, last + 1.0);
    }

    // The autoregression's own least-squares fit grows without bound here (5.8e18 after one step before the repair).
    [Theory(Timeout = 120000)]
    [InlineData(2)]
    [InlineData(7)]
    public async System.Threading.Tasks.Task Forecast_of_a_short_trending_series_stays_near_the_series(int lag)
    {
        await System.Threading.Tasks.Task.Yield();
        double[] series = Series.Take(30).ToArray();
        var model = new VARMAModel<double>(new VARMAModelOptions<double> { Lag = lag, MaLag = 1, OutputDimension = 1 });
        var time = new Matrix<double>(series.Length, 1);
        for (int t = 0; t < series.Length; t++) time[t, 0] = t;
        model.Train(time, new Vector<double>(series));

        Vector<double> forecast = model.Forecast(new Vector<double>(series), 12);

        // The range of the series on either side of its last value.
        double range = series.Max() - series.Min();
        Assert.All(forecast.ToArray(), value => Assert.InRange(value, series[29] - range, series[29] + range));
    }
    // 22 series are over the budget of the exact search, so the least-squares estimate is the fit. On this data it lies
    // outside the invertible region: before the repair the first forecast was 7.5e4 and the last 9.4e19.
    [Theory(Timeout = 120000)]
    [InlineData(1.03)]
    [InlineData(1.0)]
    public async System.Threading.Tasks.Task Forecast_of_many_series_without_the_exact_search_stays_near_the_series(double growth)
    {
        await System.Threading.Tasks.Task.Yield();
        const int columns = 22, count = 100;
        var random = new Random(1);
        var history = new Matrix<double>(count, columns);
        var first = new Vector<double>(count);
        double low = double.MaxValue, high = double.MinValue;
        for (int t = 0; t < count; t++)
        {
            for (int j = 0; j < columns; j++)
            {
                double value = 10.0 + j + (growth > 1.0 ? Math.Pow(growth, t) : 0.0) + random.NextDouble();
                history[t, j] = value;
                low = Math.Min(low, value);
                high = Math.Max(high, value);
            }

            first[t] = history[t, 0];
        }

        Assert.False(VarmaMaximumLikelihood.WithinExactBudget(columns, 1, 1, count));
        var model = new VARMAModel<double>(new VARMAModelOptions<double> { Lag = 1, MaLag = 1, OutputDimension = columns });
        model.Train(history, first);

        Matrix<double> forecast = model.ForecastMultivariate(history, 400);

        double range = high - low;
        for (int h = 0; h < forecast.Rows; h++)
        {
            Assert.All(forecast.GetRow(h).ToArray(), value => Assert.InRange(value, low - range, high + range));
        }
    }
    // A trend with a yearly cycle and no noise: the autoregression continues it, and there is no error to average.
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Forecast_of_a_series_without_noise_continues_it()
    {
        await System.Threading.Tasks.Task.Yield();
        static double Value(int t) => 100.0 + (0.3 * t) + (10.0 * Math.Sin(t * Math.PI / 6.0));
        double[] series = Enumerable.Range(0, 121).Select(Value).ToArray();
        var model = new VARMAModel<double>(new VARMAModelOptions<double> { Lag = 12, MaLag = 1, OutputDimension = 1 });
        var time = new Matrix<double>(series.Length, 1);
        for (int t = 0; t < series.Length; t++) time[t, 0] = t;
        model.Train(time, new Vector<double>(series));

        Vector<double> forecast = model.Forecast(new Vector<double>(series), 12);

        for (int h = 0; h < 12; h++) Assert.InRange(forecast[h], Value(121 + h) - 0.01, Value(121 + h) + 0.01);
    }
}
