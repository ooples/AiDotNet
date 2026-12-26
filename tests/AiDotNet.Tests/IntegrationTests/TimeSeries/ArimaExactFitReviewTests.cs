using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// The exact maximum-likelihood ARIMA and SARIMA fit: how its coefficients compose and persist, how its in-sample
/// predictions relate to its forecasts, and how the fit behaves under a deadline, a large level, a loose tolerance and
/// a long seasonal period.
/// </summary>
public class ArimaExactFitReviewTests
{
    private static Matrix<double> TimeIndex(int n)
    {
        var x = new Matrix<double>(n, 1);
        for (int i = 0; i < n; i++) x[i, 0] = i;
        return x;
    }

    /// <summary>w[t] = c + phi w[t-1] + Phi w[t-s] - phi Phi w[t-s-1] + e[t], deterministic shocks.</summary>
    private static double[] SeasonalArSeries(int n, int period, double phi, double seasonalPhi, double level, int seed)
    {
        var random = new Random(seed);
        var y = new double[n];
        for (int t = 0; t < n; t++)
        {
            double value = random.NextDouble() - 0.5;
            if (t >= 1) value += phi * (y[t - 1] - level);
            if (t >= period) value += seasonalPhi * (y[t - period] - level);
            if (t >= period + 1) value -= phi * seasonalPhi * (y[t - period - 1] - level);
            y[t] = level + value;
        }

        return y;
    }

    private static SARIMAModel<double> Sarima(int period, int seasonalP = 1, int p = 1) => new(new SARIMAOptions<double>
    {
        P = p, D = 0, Q = 0, SeasonalP = seasonalP, SeasonalD = 0, SeasonalQ = 0, SeasonalPeriod = period, Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant,
    });

    [Fact]
    public void A_saved_model_with_regular_and_seasonal_ar_terms_round_trips_and_an_earlier_format_is_refused()
    {
        double[] y = SeasonalArSeries(160, 4, 0.5, 0.4, 10.0, 11);
        var model = Sarima(4);
        model.Train(TimeIndex(y.Length), new Vector<double>(y));
        var history = new Vector<double>(y);
        var expected = model.Forecast(history, 8);
        byte[] saved = model.Serialize();

        var loaded = Sarima(4);
        loaded.Deserialize(saved);
        var actual = loaded.Forecast(history, 8);
        for (int h = 0; h < 8; h++) Assert.Equal(expected[h], actual[h], 10);

        // A payload in an earlier format (version 1 in the marker): refused, rather than composing the coefficients
        // with a different equation than they were estimated under.
        byte[] older = (byte[])saved.Clone();
        var marker = BitConverter.GetBytes(SARIMAModel<double>.StateFormatMarker)
            .Concat(BitConverter.GetBytes(SARIMAModel<double>.CurrentStateFormat)).ToArray();
        int at = IndexOf(older, marker);
        Assert.True(at >= 0, "the saved state carries the format marker");
        older[at + sizeof(int)] = 1;
        var refused = Assert.ThrowsAny<Exception>(() => Sarima(4).Deserialize(older));
        var cause = refused as InvalidDataException ?? Assert.IsType<InvalidDataException>(refused.InnerException);
        Assert.Contains("Retrain", cause.Message);
    }

    private static int IndexOf(byte[] haystack, byte[] needle)
    {
        for (int i = 0; i + needle.Length <= haystack.Length; i++)
        {
            int j = 0;
            while (j < needle.Length && haystack[i + j] == needle[j]) j++;
            if (j == needle.Length) return i;
        }

        return -1;
    }

    [Fact]
    public void An_in_sample_prediction_is_the_one_step_forecast_from_the_values_before_it()
    {
        var random = new Random(3);
        var y = new double[120];
        double previousShock = 0.0;
        for (int t = 0; t < y.Length; t++)
        {
            double shock = random.NextDouble() - 0.5;
            y[t] = shock + 0.6 * previousShock;
            previousShock = shock;
        }

        y[0] = 1.0;
        var model = new ARIMAModel<double>(new ARIMAOptions<double>
        {
            P = 0, D = 0, Q = 1, SeasonalP = 0, SeasonalD = 0, SeasonalQ = 0, AutoDetectSeasonality = false,
            Trend = AiDotNet.Enums.AutoRegressiveTrend.None,
        });
        model.Train(TimeIndex(y.Length), new Vector<double>(y));

        var inSample = model.Predict(TimeIndex(y.Length));
        foreach (int t in new[] { 1, 2, 5, 40 })
        {
            var fromPrefix = model.Forecast(new Vector<double>(y.Take(t).ToArray()), 1);
            Assert.Equal(fromPrefix[0], inSample[t], 10);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Exact_fitting_observes_the_training_deadline_and_commits_a_complete_fit()
    {
        double[] y = SeasonalArSeries(700, 100, 0.5, 0.4, 0.0, 5);
        var model = Sarima(100);
        // Unbounded, this fit takes several seconds (about 7 s on a desktop CPU).
        using var deadline = new CancellationTokenSource(TimeSpan.FromMilliseconds(300));
        var watch = Stopwatch.StartNew();

        await Task.Run(() => model.Train(TimeIndex(y.Length), new Vector<double>(y), deadline.Token));

        watch.Stop();
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(3), $"training ran {watch.Elapsed} past a 300 ms deadline");
        var forecast = model.Forecast(new Vector<double>(y), 10);
        Assert.All(forecast, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v), $"forecast {v}"));
    }

    private static double[] Smooth(int n)
        => Enumerable.Range(0, n).Select(t => 131.0 + 0.015 * t + 2.0 * Math.Sin(0.23 * t) + Math.Cos(0.037 * t)).ToArray();

    private static double[] Line(int n) => Enumerable.Range(0, n).Select(t => 101.0 + t).ToArray();

    // A series without noise is fitted with roots next to the unit circle and almost no innovation variance. Rounding in the
    // starting variance is then larger than the innovations.
    [Theory(Timeout = 60000)]
    [InlineData(40)]
    [InlineData(61)]
    [InlineData(120)]
    [InlineData(121)]
    [InlineData(181)]
    [InlineData(249)]
    [InlineData(250)]
    public async Task A_series_without_noise_goes_on_as_it_was(int n)
    {
        await Task.Yield();
        foreach (Func<int, double[]> make in new Func<int, double[]>[] { Smooth, Line })
        {
            double[] all = make(n + 3), y = all.Take(n).ToArray();
            var arima = new ARIMAModel<double>(new ARIMAOptions<double> { P = 3, D = 1, Q = 1, MaxIterations = 50 });
            arima.Train(TimeIndex(n), new Vector<double>(y));
            var forecast = arima.Forecast(new Vector<double>(y), 3);
            var sarima = new SARIMAModel<double>(new SARIMAOptions<double> { P = 3, D = 1, Q = 1, SeasonalPeriod = 7, MaxIterations = 50 });
            sarima.Train(TimeIndex(n), new Vector<double>(y));
            var seasonal = sarima.Forecast(new Vector<double>(y), 3);
            for (int h = 0; h < 3; h++)
            {
                Assert.InRange(forecast[h], all[n + h] - 0.05, all[n + h] + 0.05);
                Assert.InRange(seasonal[h], all[n + h] - 0.05, all[n + h] + 0.05);
            }
        }
    }

    /// <summary>With a root next to the unit circle, a noisy series goes on from its values as the ARMA equation says.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void A_root_next_to_the_unit_circle_goes_on_from_the_values(int differences)
    {
        var random = new Random(3);
        var model = new SarimaxParameters(new SarimaxForm(1, differences, 1, 0, 0, 0, 1))
        {
            Ar = new[] { 0.9999999 }, Ma = new[] { 0.95 }, Variance = 0.25,
        };
        double[] y = Enumerable.Range(0, 60).Select(t => 40.0 + 0.3 * t + random.NextDouble()).ToArray();
        double[] w = differences == 0 ? y : y.Skip(1).Select((value, t) => value - y[t]).ToArray();
        double innovation = 0.0;
        for (int t = 2; t < w.Length; t++) innovation = w[t] - 0.9999999 * w[t - 1] - 0.95 * innovation;
        double expected = 0.9999999 * w[w.Length - 1] + 0.95 * innovation + (differences == 0 ? 0.0 : y[y.Length - 1]);
        double actual = SarimaxFilter.Run(model, y, Array.Empty<double[]>()).Forecast(Array.Empty<double[]>(), 1).Mean[0];
        Assert.Equal(expected, actual, 6);
    }

    /// <summary>Every fitted value is the forecast from the values before it, also while the start is being settled.</summary>
    [Fact]
    public void A_fitted_value_at_the_start_is_the_forecast_from_the_values_before_it()
    {
        var model = new SarimaxParameters(new SarimaxForm(1, 1, 1, 0, 0, 0, 1))
        {
            Ar = new[] { 0.999999 }, Ma = new[] { 0.9 }, Variance = 1e-5,
        };
        double[] y = { 100.0, 101.0, 102.0, 103.0, 104.5, 105.0 };
        double[] fitted = SarimaxFilter.Run(model, y, Array.Empty<double[]>()).Fitted;
        for (int n = 1; n < y.Length; n++)
        {
            double next = SarimaxFilter.Run(model, y.Take(n).ToArray(), Array.Empty<double[]>()).Forecast(Array.Empty<double[]>(), 1).Mean[0];
            Assert.Equal(next, fitted[n], 9);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task A_season_without_noise_repeats()
    {
        await Task.Yield();
        double[] all = Enumerable.Range(0, 99).Select(t => 50.0 + 0.1 * t + 3.0 * Math.Sin(2.0 * Math.PI * t / 12.0)).ToArray();
        double[] y = all.Take(96).ToArray();
        var model = new SARIMAModel<double>(new SARIMAOptions<double>
        {
            P = 1, D = 1, Q = 0, SeasonalP = 1, SeasonalD = 1, SeasonalQ = 0, SeasonalPeriod = 12, MaxIterations = 50,
        });
        model.Train(TimeIndex(96), new Vector<double>(y));
        var forecast = model.Forecast(new Vector<double>(y), 3);
        for (int h = 0; h < 3; h++) Assert.InRange(forecast[h], all[96 + h] - 0.05, all[96 + h] + 0.05);
    }

    [Fact]
    public void A_series_with_no_more_values_than_unknowns_is_refused()
    {
        double[] y = { 1, 1, 2, 2, 2 };
        var model = new ARIMAModel<double>(new ARIMAOptions<double> { P = 1, Q = 2, SeasonalP = 1, SeasonalPeriod = 2 });

        // Four ARMA coefficients, the mean and the variance from five values: any answer would be an artefact of the search.
        var error = Assert.Throws<ArgumentException>(() => model.Train(TimeIndex(y.Length), new Vector<double>(y)));
        Assert.Contains("too short", error.Message);
    }

    [Fact]
    public void A_series_far_from_zero_fits_the_same_coefficients_as_the_same_series_near_zero()
    {
        double[] y = SeasonalArSeries(80, 1, 0.6, 0.0, 0.0, 17);
        const double shift = 1e9;
        double[] shifted = y.Select(v => v + shift).ToArray();
        ARIMAModel<double> Fit(double[] series)
        {
            var model = new ARIMAModel<double>(new ARIMAOptions<double>
            {
                P = 1, D = 0, Q = 0, SeasonalP = 0, SeasonalD = 0, SeasonalQ = 0, AutoDetectSeasonality = false,
            });
            model.Train(TimeIndex(series.Length), new Vector<double>(series));
            return model;
        }

        var near = Fit(y).Forecast(new Vector<double>(y), 5);
        var far = Fit(shifted).Forecast(new Vector<double>(shifted), 5);
        for (int h = 0; h < 5; h++) Assert.Equal(near[h], far[h] - shift, 5e-5);
    }

    [Fact]
    public void A_loose_tolerance_stops_the_exact_search_earlier_than_the_default()
    {
        // Tolerance is the log-likelihood improvement below which the search stops: 5 log-likelihood units ends it
        // after the first steps, 1e-5 runs on to the optimum. The same starts, so only the stopping rule differs.
        double[] w = SeasonalArSeries(200, 1, 0.7, 0.0, 3.0, 23);
        ArimaMaximumLikelihood.Result? Fit(double tolerance) => ArimaMaximumLikelihood.Fit(
            w, new[] { 0.1, 0.0 }, Array.Empty<double>(), new[] { 0.0 }, Array.Empty<double>(), 0, true, 1000, tolerance);

        var loose = Fit(5.0);
        var tight = Fit(1e-5);

        Assert.NotNull(loose);
        Assert.NotNull(tight);
        Assert.True(tight!.LogLikelihood > loose!.LogLikelihood + 1e-6,
            $"tolerance 5 should stop short of the optimum: loose {loose.LogLikelihood:R}, tight {tight.LogLikelihood:R}");
    }

    [Fact(Timeout = 120000)]
    public async Task A_purely_seasonal_model_with_a_long_period_fits_without_a_period_sized_state()
    {
        double[] y = SeasonalArSeries(2400, 1000, 0.0, 0.5, 2.0, 29);
        var model = Sarima(1000, seasonalP: 1, p: 0);
        var watch = Stopwatch.StartNew();

        await Task.Run(() => model.Train(TimeIndex(y.Length), new Vector<double>(y)));
        var forecast = model.Forecast(new Vector<double>(y), 3);

        watch.Stop();
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(30), $"took {watch.Elapsed}");
        Assert.All(forecast, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v), $"forecast {v}"));
    }

    [Fact]
    public void The_phase_wise_filter_gives_the_exact_seasonal_ar_forecast()
    {
        // A purely seasonal AR(1): each phase is an AR(1) in its own subseries, so once a phase has a value the exact
        // forecast of its next one is mean + Phi (last - mean).
        const int period = 4;
        const double seasonalPhi = 0.6, constant = 0.8;
        double mean = constant / (1.0 - seasonalPhi);
        double[] w = SeasonalArSeries(23, period, 0.0, seasonalPhi, mean, 31);
        ArmaFit fit = ArimaEstimation.Compose(
            Array.Empty<double>(), new[] { seasonalPhi }, Array.Empty<double>(), Array.Empty<double>(), constant, period,
            multiplicative: true);

        double[]? forecast = ArimaMaximumLikelihood.Forecast(fit, w, 6);

        Assert.NotNull(forecast);
        var extended = w.Concat(new double[6]).ToArray();
        for (int h = 0; h < 6; h++)
        {
            int t = w.Length + h;
            extended[t] = mean + seasonalPhi * (extended[t - period] - mean);
            Assert.Equal(extended[t], forecast![h], 10);
        }

        double[]? oneStep = ArimaMaximumLikelihood.OneStepPredictions(fit, w);
        Assert.NotNull(oneStep);
        for (int t = period; t < w.Length; t++) Assert.Equal(mean + seasonalPhi * (w[t - period] - mean), oneStep![t], 10);
    }
}
