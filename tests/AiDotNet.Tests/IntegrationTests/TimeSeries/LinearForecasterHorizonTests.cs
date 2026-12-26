using System;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// DLinear and NLinear (Zeng et al. 2023) map one window to all steps of the horizon. ForecastHorizon used to be
/// ignored: one step was learned and repeated.
/// </summary>
public class LinearForecasterHorizonTests
{
    private const int Window = 4, Steps = 3, Epochs = 2;
    private const double Rate = 0.05;
    private static readonly double[] Series = Enumerable.Range(0, 40)
        .Select(t => 10.0 + (3.0 * Math.Sin(t * 0.7)) + (((t * 7) % 5) * 0.3)).ToArray();

    // The equations written out, one step at a time: windows and targets scaled by their own mean and deviation, the
    // decomposition with replicated ends (kernel 3), and gradient descent on half the squared error of the batch.
    private static double[] DLinearByHand()
    {
        var (windows, next, mean, deviation, nextMean, nextDeviation) = ScaledPairs();
        int rows = windows.Length - Steps + 1;
        double[] Trend(double[] x) => Enumerable.Range(0, Window)
            .Select(i => (x[Math.Max(i - 1, 0)] + x[i] + x[Math.Min(i + 1, Window - 1)]) / 3.0).ToArray();
        double[] last = Series.Skip(Series.Length - Window).Select(value => (value - mean) / deviation).ToArray();
        return Enumerable.Range(0, Steps).Select(step =>
        {
            double[] seasonal = Enumerable.Repeat(1.0 / Window, Window).ToArray(), trend = (double[])seasonal.Clone();
            double bias = 0.0;
            double Value(double[] x)
            {
                double[] smooth = Trend(x);
                return bias + Enumerable.Range(0, Window).Sum(i => (seasonal[i] * (x[i] - smooth[i])) + (trend[i] * smooth[i]));
            }

            for (int epoch = 0; epoch < Epochs; epoch++)
            {
                double[] errors = Enumerable.Range(0, rows).Select(r => Value(windows[r]) - next[r + step]).ToArray();
                for (int i = 0; i < Window; i++)
                {
                    seasonal[i] -= Rate / rows * Enumerable.Range(0, rows).Sum(r => errors[r] * (windows[r][i] - Trend(windows[r])[i]));
                    trend[i] -= Rate / rows * Enumerable.Range(0, rows).Sum(r => errors[r] * Trend(windows[r])[i]);
                }

                // Both maps have a bias, and both biases take the same step.
                bias -= 2.0 * Rate / rows * errors.Sum();
            }

            return (Value(last) * nextDeviation) + nextMean;
        }).ToArray();
    }

    // The last value taken out of the window and put back, and Adam (Kingma and Ba 2015, Algorithm 1).
    private static double[] NLinearByHand()
    {
        var (windows, next, mean, deviation, nextMean, nextDeviation) = ScaledPairs();
        int rows = windows.Length - Steps + 1;
        double[] last = Series.Skip(Series.Length - Window).Select(value => (value - mean) / deviation).ToArray();
        return Enumerable.Range(0, Steps).Select(step =>
        {
            // The weights, and the bias after them.
            double[] theta = Enumerable.Repeat(1.0 / Window, Window).Concat(new[] { 0.0 }).ToArray();
            var first = new double[Window + 1];
            var second = new double[Window + 1];
            double Value(double[] x) => theta[Window] + (x[Window - 1] * deviation / nextDeviation)
                + Enumerable.Range(0, Window).Sum(i => theta[i] * (x[i] - x[Window - 1]));
            for (int epoch = 1; epoch <= Epochs; epoch++)
            {
                double[] errors = Enumerable.Range(0, rows).Select(r => Value(windows[r]) - next[r + step]).ToArray();
                for (int i = 0; i <= Window; i++)
                {
                    double gradient = Enumerable.Range(0, rows)
                        .Average(r => errors[r] * (i == Window ? 1.0 : windows[r][i] - windows[r][Window - 1]));
                    first[i] = (0.9 * first[i]) + (0.1 * gradient);
                    second[i] = (0.999 * second[i]) + (0.001 * gradient * gradient);
                    theta[i] -= Rate * first[i] / (1.0 - Math.Pow(0.9, epoch))
                        / (Math.Sqrt(second[i] / (1.0 - Math.Pow(0.999, epoch))) + 1e-8);
                }
            }

            return (Value(last) * nextDeviation) + nextMean;
        }).ToArray();
    }

    private static (double[][] Windows, double[] Next, double Mean, double Deviation, double NextMean, double NextDeviation) ScaledPairs()
    {
        double[][] windows = Enumerable.Range(0, Series.Length - Window).Select(t => Series.Skip(t).Take(Window).ToArray()).ToArray();
        double[] next = Series.Skip(Window).ToArray();
        static (double, double) Scaler(double[] values)
        {
            double mean = values.Average();
            return (mean, Math.Sqrt(values.Average(value => (value - mean) * (value - mean))));
        }

        var (m, d) = Scaler(windows.SelectMany(window => window).ToArray());
        var (nm, nd) = Scaler(next);
        return (windows.Select(window => window.Select(value => (value - m) / d).ToArray()).ToArray(),
            next.Select(value => (value - nm) / nd).ToArray(), m, d, nm, nd);
    }

    private static TimeSeriesModelBase<double> Create(string name, int horizon, int window = Window) => name == "DLinear"
        ? new DLinearModel<double>(new DLinearOptions<double>
        {
            LookbackWindow = window, ForecastHorizon = horizon, MovingAverageKernel = 3, LearningRate = Rate, Epochs = Epochs,
            BatchSize = 1000, Seed = 1, Trend = AutoRegressiveTrend.None,
        })
        : new NLinearModel<double>(new NLinearOptions<double>
        {
            LookbackWindow = window, ForecastHorizon = horizon, LearningRate = Rate, Epochs = Epochs, BatchSize = 1000, Seed = 1,
            Trend = AutoRegressiveTrend.None,
        });

    private static TimeSeriesModelBase<double> Trained(string name, int horizon)
    {
        var model = Create(name, horizon);
        var time = new Matrix<double>(Series.Length, 1);
        for (int t = 0; t < Series.Length; t++) time[t, 0] = t;
        model.Train(time, new Vector<double>(Series));
        return model;
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - tolerance, expected[i] + tolerance);
    }

    [Theory(Timeout = 60000)]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public async Task Every_step_has_its_own_map(string name)
    {
        await Task.Yield();
        double[] expected = name == "DLinear" ? DLinearByHand() : NLinearByHand();
        AssertClose(expected, Trained(name, Steps).Forecast(new Vector<double>(Series), Steps).ToArray(), 1e-6);
    }

    [Theory(Timeout = 60000)]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public async Task A_longer_forecast_continues_in_blocks(string name)
    {
        await Task.Yield();
        var model = Trained(name, Steps);
        double[] forecast = model.Forecast(new Vector<double>(Series), 5).ToArray();
        double[] first = model.Forecast(new Vector<double>(Series), Steps).ToArray();
        AssertClose(first, forecast.Take(Steps).ToArray(), 1e-12);
        AssertClose(model.Forecast(new Vector<double>(Series.Concat(first).ToArray()), 2).ToArray(), forecast.Skip(Steps).ToArray(), 1e-12);
    }

    // A matrix of windows holds one target per window, so one step is all there is to learn from it.
    [Theory(Timeout = 60000)]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public async Task Window_rows_train_one_step(string name)
    {
        await Task.Yield();
        var rows = new Matrix<double>(Series.Length - Window, Window);
        for (int r = 0; r < rows.Rows; r++)
            for (int i = 0; i < Window; i++) rows[r, i] = Series[r + i];
        var next = new Vector<double>(Series.Skip(Window).ToArray());
        TimeSeriesModelBase<double> several = Create(name, Steps), one = Create(name, 1);
        several.Train(rows, next);
        one.Train(rows, next);
        AssertClose(
            one.Forecast(new Vector<double>(Series), 5).ToArray(), several.Forecast(new Vector<double>(Series), 5).ToArray(), 1e-12);
    }

    [Theory(Timeout = 60000)]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public async Task A_saved_model_and_a_copy_keep_every_step(string name)
    {
        await Task.Yield();
        var model = Trained(name, Steps);
        double[] expected = model.Forecast(new Vector<double>(Series), 5).ToArray();
        byte[] saved = model.Serialize();
        var loaded = Create(name, 1, window: 9);
        loaded.Deserialize(saved);
        AssertClose(expected, loaded.Forecast(new Vector<double>(Series), 5).ToArray(), 1e-12);
        var copy = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(model.DeepCopy());
        AssertClose(expected, copy.Forecast(new Vector<double>(Series), 5).ToArray(), 1e-12);

        // Versions that know one step would load this file with untrained maps; its format number makes them refuse it.
        Assert.Equal(3, BitConverter.ToInt32(saved, 4));
    }

    // Earlier versions learned one step whatever ForecastHorizon said. NLinear did not save the size of its map either:
    // the entry gets a name this version does not know, which is how a file without it reads.
    [Theory(Timeout = 60000)]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public async Task A_model_of_an_earlier_version_keeps_its_forecasts(string name)
    {
        await Task.Yield();
        var model = Trained(name, 1);
        double[] expected = model.Forecast(new Vector<double>(Series), 5).ToArray();
        byte[] saved = model.Serialize();
        Assert.Equal(2, BitConverter.ToInt32(saved, 4));
        if (name == "NLinear")
        {
            byte[] entry = Encoding.UTF8.GetBytes("NLinearModel.Geometry");
            int at = Enumerable.Range(0, saved.Length - entry.Length).First(i => saved.Skip(i).Take(entry.Length).SequenceEqual(entry));
            saved[at + entry.Length - 1] = (byte)'x';
        }

        var loaded = Create(name, 12);
        loaded.Deserialize(saved);
        AssertClose(expected, loaded.Forecast(new Vector<double>(Series), 5).ToArray(), 1e-12);
    }
}
