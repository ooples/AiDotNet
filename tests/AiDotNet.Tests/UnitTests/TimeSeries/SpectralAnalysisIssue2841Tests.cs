using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using AiDotNet.WindowFunctions;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Issue #2841: SpectralAnalysisModel predicted sqrt(periodogram peak) * (hand-rolled sine), with no phase and no
/// mean, and Forecast read lag values as the time. It now fits the harmonic at the periodogram's peak by least
/// squares (mean, amplitude, phase, refined frequency) and continues it, so a pure sinusoid is continued exactly.
/// </summary>
public class SpectralAnalysisIssue2841Tests
{
    public static TheoryData<string> Series => new() { "sin", "cos", "offset sin" };

    private static double Truth(string kind, double t) => kind switch
    {
        "sin" => 10 * Math.Sin(2 * Math.PI * t / 12),
        "cos" => 10 * Math.Cos(2 * Math.PI * t / 12),
        _ => 50 + 10 * Math.Sin(2 * Math.PI * t / 12),
    };

    // The issue's setup: train on t = 0..119 with default options, one time-index column, then predict
    // t = 120..131. The truth is the closed form; the tolerance is the frequency search's: the golden-section
    // search stops at a bracket of 1e-15 cycles per step, and 2 pi x 1e-15 x 131 x 10 is far below 1e-8.
    [Theory(Timeout = 120000)]
    [MemberData(nameof(Series))]
    public async System.Threading.Tasks.Task Continues_a_pure_sinusoid_exactly(string kind)
    {
        await System.Threading.Tasks.Task.Yield();
        var x = new Matrix<double>(120, 1);
        var y = new Vector<double>(120);
        for (int t = 0; t < 120; t++) { x[t, 0] = t; y[t] = Truth(kind, t); }
        var model = new SpectralAnalysisModel<double>(new SpectralAnalysisOptions<double>());
        model.Train(x, y);

        var future = new Matrix<double>(12, 1);
        for (int i = 0; i < 12; i++) future[i, 0] = 120 + i;
        var predicted = model.Predict(future);
        var forecast = model.Forecast(y, 12);
        for (int i = 0; i < 12; i++)
        {
            double truth = Truth(kind, 120 + i);
            Assert.Equal(truth, predicted[i], 1e-8);
            Assert.Equal(truth, model.PredictSingle(new Vector<double>(new[] { 120.0 + i })), 1e-8);
            Assert.Equal(truth, forecast[i], 1e-8);
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Scaling_and_shifting_the_series_scale_and_shift_the_forecast()
    {
        await System.Threading.Tasks.Task.Yield();
        // The airline passengers (1949-1958) forecast must be equivariant: x10 scales it and +1000 shifts it.
        double[] airline = AirlineTrain;
        Vector<double> Fit(Func<double, double> f)
        {
            var x = new Matrix<double>(airline.Length, 1);
            for (int t = 0; t < airline.Length; t++) x[t, 0] = t;
            var model = new SpectralAnalysisModel<double>(new SpectralAnalysisOptions<double>());
            model.Train(x, new Vector<double>(airline.Select(f).ToArray()));
            return model.Forecast(new Vector<double>(airline.Select(f).ToArray()), 24);
        }

        var plain = Fit(v => v);
        var scaled = Fit(v => 10 * v);
        var shifted = Fit(v => v + 1000);
        for (int h = 0; h < 24; h++)
        {
            Assert.Equal(10 * plain[h], scaled[h], 1e-6);
            Assert.Equal(plain[h] + 1000, shifted[h], 1e-6);
            Assert.InRange(plain[h], 100, 700);
        }
    }

    // Time stamps 1..120 label observations 0..119, so stamp 121 is observation 120 for Predict and PredictSingle
    // alike (PredictSingle used to evaluate observation 121).
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task PredictSingle_maps_time_stamps_like_Predict()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = TrainOnStamps(1.0, 2.0);
        for (int i = 0; i < 12; i++)
        {
            double stamp = 1.0 + 2.0 * (120 + i);
            var row = new Matrix<double>(1, 1);
            row[0, 0] = stamp;
            Assert.Equal(Truth("cos", 120 + i), model.Predict(row)[0], 1e-8);
            Assert.Equal(Truth("cos", 120 + i), model.PredictSingle(new Vector<double>(new[] { stamp })), 1e-8);
        }
    }

    // The time axis is saved with the fit: a fresh model loaded from the checkpoint maps stamp 122 (observation
    // 121 of a series stamped 1..120) as the trained model does, instead of reading the one row as observation 0.
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_loaded_model_keeps_the_time_axis()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = TrainOnStamps(1.0, 1.0);
        var loaded = new SpectralAnalysisModel<double>(new SpectralAnalysisOptions<double>());
        loaded.Deserialize(model.Serialize());

        var row = new Matrix<double>(1, 1);
        row[0, 0] = 122.0;
        Assert.Equal(Truth("cos", 121), model.Predict(row)[0], 1e-8);
        Assert.Equal(Truth("cos", 121), loaded.Predict(row)[0], 1e-8);
        Assert.Equal(Truth("cos", 121), loaded.PredictSingle(new Vector<double>(new[] { 122.0 })), 1e-8);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Reset_discards_the_fit()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = TrainOnStamps(0.0, 1.0);
        model.Reset();
        var row = new Matrix<double>(1, 1);
        row[0, 0] = 120.0;
        Assert.Throws<InvalidOperationException>(() => model.Forecast(new Vector<double>(120), 1));
        Assert.Throws<InvalidOperationException>(() => model.Predict(row));
        Assert.Throws<InvalidOperationException>(() => model.PredictSingle(new Vector<double>(new[] { 120.0 })));
    }

    // A trained checkpoint without the series the predictions are fitted to (one from an earlier version) is refused with a
    // retraining message rather than loaded as a trained model that cannot predict.
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_trained_checkpoint_without_its_series_is_refused()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = TrainOnStamps(0.0, 1.0);
        typeof(SpectralAnalysisModel<double>)
            .GetField("_series", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .SetValue(model, new Vector<double>(0));
        byte[] legacy = model.Serialize();

        var loaded = new SpectralAnalysisModel<double>(new SpectralAnalysisOptions<double>());
        var error = Assert.Throws<InvalidOperationException>(() => loaded.Deserialize(legacy));
        Assert.Contains("Retrain", error.Message);
    }

    // Eight alternating 1, -1 samples with NFFT = 4 and no taper: three half-overlapping segments of mean 0, each normalised
    // by its four unit weights, so the Nyquist bin is |4|^2 / 4 = 4 (it was 16 / 8 = 2).
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_truncated_segment_is_normalised_by_its_own_samples()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Alternating(8, new SpectralAnalysisOptions<double> { NFFT = 4, UseWindowFunction = false, SamplingRate = 1.0 });
        var power = model.GetPeriodogram();
        Assert.Equal(3, power.Length);
        Assert.Equal(0.0, power[0], 1e-12);
        Assert.Equal(0.0, power[1], 1e-12);
        Assert.Equal(4.0, power[2], 1e-12);
    }

    // The periodic two-sample Hann window is [0, 1], so one sample is left and its spectrum is flat, as in
    // scipy.signal.welch([1, -1], nperseg=2, nfft=512).
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Two_samples_with_the_default_Hann_window_give_a_finite_spectrum()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Alternating(2, new SpectralAnalysisOptions<double> { NFFT = 512 });
        var power = model.GetPeriodogram();
        Assert.Equal(257, power.Length);
        Assert.Equal(1.0, power[0], 1e-12);
        Assert.Equal(2.0, power[64], 1e-12);
        Assert.Equal(2.0, power[128], 1e-12);
        Assert.Equal(1.0, power[256], 1e-12);
    }

    // scipy 1.x: signal.welch(y, fs, window='hann', nperseg, noverlap, detrend='constant') on 700 values. The old code
    // analysed only the first 512 of them, and OverlapPercentage changed nothing.
    [Theory(Timeout = 120000)]
    [MemberData(nameof(WelchCases))]
    public async System.Threading.Tasks.Task The_spectrum_is_that_of_scipy(int nfft, int overlap, double rate, int[] bins, double[] frequencies, double[] power)
    {
        await System.Threading.Tasks.Task.Yield();
        var options = new SpectralAnalysisOptions<double> { NFFT = nfft, OverlapPercentage = overlap, SamplingRate = rate };
        var model = new SpectralAnalysisModel<double>(options);
        var (x, y) = LongSeries(700);
        model.Train(x, y);

        Assert.Equal(nfft, options.NFFT);
        Assert.Equal((nfft == 0 ? 700 : nfft) / 2 + 1, model.GetPeriodogram().Length);
        for (int i = 0; i < bins.Length; i++)
        {
            Assert.Equal(frequencies[i], model.GetFrequencies()[bins[i]], 1e-12);
            Assert.True(Math.Abs(model.GetPeriodogram()[bins[i]] / power[i] - 1.0) < 1e-8, $"bin {bins[i]}: {model.GetPeriodogram()[bins[i]]:R} vs {power[i]:R}");
        }
    }

    public static IEnumerable<object[]> WelchCases() => new[]
    {
        new object[] { 0, 50, 1.0, new[] { 1, 5, 57, 58, 59 }, new[] { 1 / 700.0, 5 / 700.0, 57 / 700.0, 58 / 700.0, 59 / 700.0 },
            new[] { 0.021671900498676597, 2.329397577070169e-05, 148.09971614162916, 1818.049378361429, 1162.9857325575824 } },
        new object[] { 256, 50, 1.0, new[] { 0, 1, 5, 64, 128 }, new[] { 0.0, 0.00390625, 0.01953125, 0.25, 0.5 },
            new[] { 0.13071415367878159, 0.0721530884415944, 0.04066007738848937, 0.33063468951189157, 0.013257523305352518 } },
        new object[] { 64, 25, 1.0, new[] { 0, 1, 5, 16, 32 }, new[] { 0.0, 0.015625, 0.078125, 0.25, 0.5 },
            new[] { 0.5778561592439739, 0.3770282133878643, 166.01272272007913, 0.15098873510408928, 0.03279959126924116 } },
        new object[] { 64, 0, 4.0, new[] { 0, 1, 5, 16, 32 }, new[] { 0.0, 0.0625, 0.3125, 1.0, 2.0 },
            new[] { 0.14190059462735585, 0.09101245265311877, 41.316583128622426, 0.03922074085063994, 0.00894922942464263 } },
        new object[] { 45, 50, 1.0, new[] { 0, 1, 5, 11, 22 }, new[] { 0.0, 1 / 45.0, 5 / 45.0, 11 / 45.0, 22 / 45.0 },
            new[] { 0.6506870440553907, 0.4482130789560177, 14.061401610159958, 0.21115446257042045, 0.06610784019000014 } },
    };

    // The scores are those of the predictions; they used to compare two periodograms.
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Evaluation_scores_the_predictions()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = LongSeries(700);
        var model = new SpectralAnalysisModel<double>();
        model.Train(x, y);
        var future = new Matrix<double>(24, 1);
        var actual = new Vector<double>(24);
        for (int i = 0; i < 24; i++) { future[i, 0] = 700 + i; actual[i] = LongValue(700 + i); }

        var predicted = model.Predict(future);
        double mse = Enumerable.Range(0, 24).Average(i => Math.Pow(predicted[i] - actual[i], 2));
        Assert.Equal(mse, model.EvaluateModel(future, actual)["MSE"], 1e-9);
        Assert.InRange(mse, 0.01, 1.0);
    }

    [Theory(Timeout = 120000)]
    [InlineData(1, 50, 1.0)]
    [InlineData(-4, 50, 1.0)]
    [InlineData(0, 100, 1.0)]
    [InlineData(0, -1, 1.0)]
    [InlineData(0, 50, 0.0)]
    public async System.Threading.Tasks.Task Unusable_settings_are_refused(int nfft, int overlap, double rate)
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = LongSeries(100);
        var model = new SpectralAnalysisModel<double>(new SpectralAnalysisOptions<double> { NFFT = nfft, OverlapPercentage = overlap, SamplingRate = rate });
        Assert.Throws<ArgumentException>(() => model.Train(x, y));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_missing_value_is_refused()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = LongSeries(100);
        y[40] = double.NaN;
        Assert.Contains("missing", Assert.Throws<ArgumentException>(() => new SpectralAnalysisModel<double>().Train(x, y)).Message);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_float_model_and_a_clone_give_the_same_spectrum()
    {
        await System.Threading.Tasks.Task.Yield();
        var (x, y) = LongSeries(300);
        var options = new SpectralAnalysisOptions<double> { NFFT = 64, OverlapPercentage = 25, WindowFunction = new BlackmanWindow<double>() };
        var model = new SpectralAnalysisModel<double>(options);
        model.Train(x, y);
        var clone = (SpectralAnalysisModel<double>)model.DeepCopy();
        Assert.Equal(model.GetPeriodogram().ToArray(), clone.GetPeriodogram().ToArray());
        clone.Train(x, y);
        Assert.Equal(model.GetPeriodogram().ToArray(), clone.GetPeriodogram().ToArray());

        var xf = new Matrix<float>(300, 1);
        var yf = new Vector<float>(300);
        for (int t = 0; t < 300; t++) { xf[t, 0] = t; yf[t] = (float)y[t]; }
        var single = new SpectralAnalysisModel<float>(new SpectralAnalysisOptions<float> { NFFT = 64, OverlapPercentage = 25, WindowFunction = new BlackmanWindow<float>() });
        single.Train(xf, yf);
        double peak = model.GetPeriodogram().ToArray().Max();
        for (int k = 0; k < 33; k++) Assert.Equal(model.GetPeriodogram()[k], single.GetPeriodogram()[k], 1e-5 * peak);
    }

    private static double LongValue(int t) => 10 + 3 * Math.Sin(2 * Math.PI * t / 12) + t * 7919 % 101 / 50.0;

    private static (Matrix<double> X, Vector<double> Y) LongSeries(int n)
    {
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int t = 0; t < n; t++) { x[t, 0] = t; y[t] = LongValue(t); }
        return (x, y);
    }

    // TotalPower integrates the density (sum times fs / NFFT): four alternating samples carry unit power whether
    // the FFT has 4 or 8 points (the plain sum was 4 and 8).
    [Theory(Timeout = 120000)]
    [InlineData(4)]
    [InlineData(8)]
    public async System.Threading.Tasks.Task TotalPower_is_the_integrated_density(int nfft)
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Alternating(4, new SpectralAnalysisOptions<double> { NFFT = nfft, UseWindowFunction = false, SamplingRate = 1.0 });
        Assert.Equal(1.0, (double)model.GetModelMetadata().AdditionalInfo["TotalPower"], 1e-12);
    }

    private static SpectralAnalysisModel<double> TrainOnStamps(double origin, double step)
    {
        var x = new Matrix<double>(120, 1);
        var y = new Vector<double>(120);
        for (int t = 0; t < 120; t++) { x[t, 0] = origin + step * t; y[t] = Truth("cos", t); }
        var model = new SpectralAnalysisModel<double>(new SpectralAnalysisOptions<double>());
        model.Train(x, y);
        return model;
    }

    private static SpectralAnalysisModel<double> Alternating(int n, SpectralAnalysisOptions<double> options)
    {
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int t = 0; t < n; t++) { x[t, 0] = t; y[t] = t % 2 == 0 ? 1.0 : -1.0; }
        var model = new SpectralAnalysisModel<double>(options);
        model.Train(x, y);
        return model;
    }

    private static readonly double[] AirlineTrain =
    {
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133,
        114, 140, 145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242,
        209, 191, 172, 194, 196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264,
        302, 293, 259, 229, 203, 229, 242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313,
        318, 374, 413, 405, 355, 306, 271, 306, 315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318,
        362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
    };
}
